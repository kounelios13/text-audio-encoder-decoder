"""FastAPI application for the Acoustic Modem local-network web UI (Protocols v3 & v4)."""

from __future__ import annotations

import base64
from dataclasses import asdict
import io
import json
import math
from pathlib import Path
import tempfile
import time
from typing import Literal
import wave

from fastapi import (
    FastAPI,
    File,
    Form,
    HTTPException,
    UploadFile,
    WebSocket,
    WebSocketDisconnect,
)
from fastapi.responses import (
    FileResponse,
    PlainTextResponse,
    Response,
    StreamingResponse,
)
from fastapi.staticfiles import StaticFiles
import numpy as np
from pydantic import BaseModel, Field
from scipy.signal import resample_poly

from ..audio_io import (
    AudioIOError,
    StreamingReceiver,
    decode_wav_stream,
    iter_modulate_v4,
    read_wav,
    write_wav_stream,
)
from ..chat import ChatSession
from ..checkpoints import CheckpointStore
from ..crypto import DecryptionError
from ..dsp import DSPError, decode_audio_buffer, modulate_transfer
from ..file_arq import FileTransferResponder
from ..framing import (
    MAX_PAYLOAD_BYTES,
    MAX_TRANSFER_BYTES,
    PAYLOAD_FILE,
    PAYLOAD_TEXT,
    FramingError,
    encode_text_transfer,
    encode_transfer,
)
from ..framing_v4 import (
    encode_v4_bytes_transfer,
    iter_encode_v4_file,
    prepare_v4_file_transfer,
)
from ..profiles import DEFAULT_PROFILE, PROFILES, get_profile
from ..storage import MessageStore

STATIC_DIR = Path(__file__).parent / "static"


class EncodeRequest(BaseModel):
    text: str
    profile: str = DEFAULT_PROFILE
    passphrase: str | None = None
    amplitude: float = Field(default=0.8, gt=0.0, le=1.0)
    repeat: int = Field(default=1, ge=1, le=5)


def _samples_to_wav_bytes(samples: np.ndarray, sample_rate: int) -> bytes:
    clipped = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")
    buf = io.BytesIO()
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())
    return buf.getvalue()


async def _stream_upload_to_tempfile(
    upload: UploadFile,
    *,
    suffix: str,
    max_bytes: int | None = None,
) -> tuple[Path, int]:
    """Stream an UploadFile to a NamedTemporaryFile in 64 KB chunks without RAM spikes."""
    total = 0
    with tempfile.NamedTemporaryFile(suffix=suffix, delete=False) as tf:
        tmp_path = Path(tf.name)
        try:
            while True:
                chunk = await upload.read(65_536)
                if not chunk:
                    break
                total += len(chunk)
                if max_bytes is not None and total > max_bytes:
                    raise ValueError(
                        f"Payload too large (> {max_bytes} bytes)"
                    )
                tf.write(chunk)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            raise
    return tmp_path, total


def _iter_file_and_cleanup(path: Path, cleanup_paths: list[Path]):
    try:
        with path.open("rb") as fh:
            while True:
                buf = fh.read(65_536)
                if not buf:
                    break
                yield buf
    finally:
        for p in cleanup_paths:
            p.unlink(missing_ok=True)


def create_app(save_dir: str | Path = "./inbox") -> FastAPI:
    """Create and configure the Acoustic Modem FastAPI application."""
    app = FastAPI(title="Acoustic Modem", version="0.3.0")
    store = MessageStore(save_dir)
    save_dir_path = Path(save_dir)

    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(STATIC_DIR / "index.html")

    @app.get("/api/profiles")
    async def api_profiles() -> dict:
        return {
            "default": DEFAULT_PROFILE,
            "max_payload_bytes": MAX_PAYLOAD_BYTES,
            "max_transfer_bytes": MAX_TRANSFER_BYTES,
            "profiles": [
                {
                    "name": p.name,
                    "phy": p.phy,
                    "protocol_version": p.protocol_version,
                    "modulation": p.modulation,
                    "sample_rate": p.sample_rate,
                    "symbol_duration_ms": int(round(p.symbol_duration_s * 1000)),
                    "guard_duration_ms": int(round(p.guard_duration_s * 1000)),
                    "throughput_bps": round(p.estimated_throughput_bps, 1),
                    "estimated_kbps": round(p.estimated_throughput_bps * 8.0 / 1000.0, 2),
                    "max_transfer_bytes": p.max_transfer_bytes,
                    "ack_timeout_s": p.ack_timeout_s,
                    "description": p.description,
                    "recommended_use": p.description,
                }
                for p in PROFILES.values()
            ],
        }

    @app.post("/api/encode")
    async def api_encode(req: EncodeRequest) -> Response:
        try:
            profile = get_profile(req.profile)
            passphrase = req.passphrase if req.passphrase else None
            if profile.phy == "ofdm":
                manifest, frames = encode_v4_bytes_transfer(
                    req.text.encode("utf-8"),
                    profile,
                    payload_type=PAYLOAD_TEXT,
                    passphrase=passphrase,
                )
                waves = [
                    w
                    for _, w in iter_modulate_v4(
                        [(i, f) for _ in range(req.repeat) for i, f in enumerate(frames)],
                        profile,
                        amplitude=req.amplitude,
                    )
                ]
                waveform = np.concatenate(waves) if waves else np.empty(0, dtype=np.float32)
                total_chunks = manifest.total_chunks
                extra_headers = {"X-Transfer-Id": f"{manifest.transfer_id:08X}"}
            else:
                chunks = encode_text_transfer(req.text, profile, passphrase=passphrase)
                waveform = modulate_transfer(
                    chunks, profile, amplitude=req.amplitude, repeat=req.repeat
                )
                total_chunks = len(chunks)
                extra_headers = {}
        except (ValueError, FramingError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        wav_bytes = _samples_to_wav_bytes(waveform, profile.sample_rate)
        duration_s = len(waveform) / profile.sample_rate
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": 'attachment; filename="acoustic_message.wav"',
                "X-Duration-Seconds": f"{duration_s:.2f}",
                "X-Total-Chunks": str(total_chunks),
                "X-Profile": profile.name,
                **extra_headers,
            },
        )

    @app.post("/api/encode-file")
    async def api_encode_file(
        file: UploadFile = File(...),
        profile: str = Form(DEFAULT_PROFILE),
        passphrase: str | None = Form(None),
        repeat: int = Form(1),
        amplitude: float = Form(0.8),
    ) -> Response:
        if repeat < 1 or repeat > 5:
            raise HTTPException(status_code=400, detail="repeat must be between 1 and 5")
        if not (0.0 < amplitude <= 1.0):
            raise HTTPException(status_code=400, detail="amplitude must be in (0.0, 1.0]")

        try:
            prof = get_profile(profile)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        pw = passphrase if passphrase else None

        if prof.phy == "ofdm":
            src_tmp: Path | None = None
            wav_tmp: Path | None = None
            try:
                orig_suffix = Path(file.filename or "upload.bin").suffix or ".bin"
                src_tmp, file_size = await _stream_upload_to_tempfile(
                    file, suffix=orig_suffix, max_bytes=prof.max_transfer_bytes
                )
                if file_size == 0:
                    src_tmp.unlink(missing_ok=True)
                    raise HTTPException(status_code=400, detail="Uploaded file is empty")

                manifest, _, cipher = prepare_v4_file_transfer(
                    src_tmp,
                    prof,
                    passphrase=pw,
                    binary=True,
                    max_bytes=prof.max_transfer_bytes,
                )
                # Preserve original client filename inside manifest
                from dataclasses import replace as _dc_replace

                manifest = _dc_replace(manifest, filename=file.filename or "upload.bin")

                with tempfile.NamedTemporaryFile(suffix=".wav", delete=False) as wtf:
                    wav_tmp = Path(wtf.name)

                def _frames():
                    for _ in range(repeat):
                        yield from iter_encode_v4_file(
                            src_tmp,
                            prof,
                            manifest=manifest,
                            cipher=cipher,
                            include_manifest=True,
                        )

                _, total_samples = write_wav_stream(
                    wav_tmp,
                    iter_modulate_v4(_frames(), prof, amplitude=amplitude),
                    prof.sample_rate,
                )
                duration_s = total_samples / prof.sample_rate
                est_s = prof.estimate_transfer_duration_s(file_size, repeat=repeat)
            except HTTPException:
                raise
            except (ValueError, FramingError) as exc:
                if src_tmp is not None:
                    src_tmp.unlink(missing_ok=True)
                if wav_tmp is not None:
                    wav_tmp.unlink(missing_ok=True)
                raise HTTPException(status_code=400, detail=str(exc)) from exc
            except Exception as exc:
                if src_tmp is not None:
                    src_tmp.unlink(missing_ok=True)
                if wav_tmp is not None:
                    wav_tmp.unlink(missing_ok=True)
                raise HTTPException(status_code=500, detail=str(exc)) from exc

            src_tmp.unlink(missing_ok=True)
            return StreamingResponse(
                _iter_file_and_cleanup(wav_tmp, [wav_tmp]),
                media_type="audio/wav",
                headers={
                    "Content-Disposition": 'attachment; filename="acoustic_file.wav"',
                    "X-Duration-Seconds": f"{duration_s:.2f}",
                    "X-Estimated-Duration-Seconds": f"{est_s:.2f}",
                    "X-Total-Chunks": str(manifest.total_chunks),
                    "X-Transfer-Id": f"{manifest.transfer_id:08X}",
                    "X-Profile": prof.name,
                },
            )

        # Protocol v3 (FSK / MFSK) — max 64 KB
        raw_bytes = await file.read()
        if not raw_bytes:
            raise HTTPException(status_code=400, detail="Uploaded file is empty")
        try:
            chunks = encode_transfer(
                raw_bytes,
                prof,
                payload_type=PAYLOAD_FILE,
                filename=file.filename or "upload.bin",
                passphrase=pw,
                max_bytes=prof.max_transfer_bytes,
            )
            waveform = modulate_transfer(
                chunks, prof, amplitude=amplitude, repeat=repeat
            )
        except (ValueError, FramingError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        wav_bytes = _samples_to_wav_bytes(waveform, prof.sample_rate)
        duration_s = len(waveform) / prof.sample_rate
        return Response(
            content=wav_bytes,
            media_type="audio/wav",
            headers={
                "Content-Disposition": 'attachment; filename="acoustic_file.wav"',
                "X-Duration-Seconds": f"{duration_s:.2f}",
                "X-Total-Chunks": str(len(chunks)),
                "X-Profile": prof.name,
            },
        )

    @app.post("/api/decode-wav")
    async def api_decode_wav(
        file: UploadFile = File(...),
        profile: str = Form(DEFAULT_PROFILE),
        passphrase: str | None = Form(None),
        save: bool = Form(True),
    ) -> dict:
        try:
            prof = get_profile(profile)
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        tmp_path: Path | None = None
        cp_store: CheckpointStore | None = None
        try:
            tmp_path, wav_size = await _stream_upload_to_tempfile(file, suffix=".wav")
            if wav_size == 0:
                raise HTTPException(status_code=400, detail="Uploaded WAV file is empty")
            pw = passphrase if passphrase else None

            if prof.phy == "ofdm":
                if save:
                    cp_store = CheckpointStore.for_save_dir(save_dir_path)
                msg, sync = decode_wav_stream(
                    tmp_path,
                    prof,
                    passphrase=pw,
                    checkpoint_store=cp_store,
                    output_files_dir=store.files_dir if save else None,
                )
            else:
                samples, _ = read_wav(tmp_path, target_sample_rate=prof.sample_rate)
                msg, sync = decode_audio_buffer(samples, prof, passphrase=pw)
        except HTTPException:
            raise
        except (AudioIOError, DSPError, FramingError, DecryptionError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        finally:
            if cp_store is not None:
                cp_store.close()
            if tmp_path is not None:
                tmp_path.unlink(missing_ok=True)

        stored = store.save(msg, sync, prof.name) if save else None
        size_bytes = (
            msg.size_bytes
            if msg.size_bytes is not None
            else (len(msg.data) if msg.data else len(msg.text.encode("utf-8")))
        )
        return {
            "text": msg.text,
            "payload_type": msg.payload_type,
            "filename": msg.filename,
            "size_bytes": size_bytes,
            "sha256": msg.sha256,
            "total_chunks": msg.total_chunks,
            "profile": prof.name,
            "encrypted": msg.encrypted,
            "compressed": msg.compressed,
            "snr_db": round(sync.snr_db, 2),
            "header_errors_corrected": msg.header_errors_corrected,
            "body_errors_corrected": msg.body_errors_corrected,
            "stored": asdict(stored) if stored else None,
        }

    @app.get("/api/transfers")
    async def api_transfers() -> dict:
        cp_store = CheckpointStore.for_save_dir(save_dir_path)
        try:
            items = []
            for t in cp_store.list_transfers():
                items.append(
                    {
                        "transfer_id": f"{t.transfer_id:08X}",
                        "profile": t.profile,
                        "filename": t.filename,
                        "file_size": t.file_size,
                        "received_chunks": t.received_chunks,
                        "total_chunks": t.total_chunks,
                        "percent_complete": round(t.percent_complete, 1),
                        "manifest_received": t.manifest_received,
                        "missing_spec": cp_store.missing_chunks_spec(t.transfer_id),
                        "updated_utc": t.updated_utc,
                    }
                )
            return {"transfers": items}
        finally:
            cp_store.close()

    @app.delete("/api/transfers/{transfer_id}")
    async def api_delete_transfer(transfer_id: str) -> dict:
        try:
            tid = int(transfer_id.strip().removeprefix("0x"), 16) & 0xFFFFFFFF
        except ValueError as exc:
            raise HTTPException(status_code=400, detail="Invalid hex transfer_id") from exc
        cp_store = CheckpointStore.for_save_dir(save_dir_path)
        try:
            deleted = cp_store.delete_transfer(tid)
        finally:
            cp_store.close()
        if not deleted:
            raise HTTPException(status_code=404, detail="Transfer checkpoint not found")
        return {"deleted": True, "transfer_id": f"{tid:08X}"}

    @app.get("/api/files/{filename}")
    async def api_download_file(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        if safe_name != filename or not safe_name:
            raise HTTPException(status_code=400, detail="Invalid filename")
        target = (store.files_dir / safe_name).resolve()
        if not target.exists() or target.parent != store.files_dir.resolve():
            raise HTTPException(status_code=404, detail="File not found")
        return FileResponse(target, filename=safe_name)

    @app.get("/api/messages")
    async def api_messages() -> dict:
        records = list(reversed(store.load_all()))
        return {"messages": [asdict(r) for r in records]}

    @app.get("/api/messages/export")
    async def api_export(format: Literal["txt", "jsonl"] = "txt") -> Response:
        if format == "jsonl":
            content = (
                store.jsonl_path.read_text(encoding="utf-8")
                if store.jsonl_path.exists()
                else ""
            )
            return PlainTextResponse(
                content,
                media_type="application/x-ndjson",
                headers={"Content-Disposition": 'attachment; filename="messages.jsonl"'},
            )
        content = (
            store.txt_path.read_text(encoding="utf-8")
            if store.txt_path.exists()
            else ""
        )
        return PlainTextResponse(
            content,
            media_type="text/plain; charset=utf-8",
            headers={"Content-Disposition": 'attachment; filename="messages.txt"'},
        )

    @app.websocket("/ws/listen")
    async def ws_listen(ws: WebSocket) -> None:
        await ws.accept()
        try:
            init_raw = await ws.receive_text()
            init = json.loads(init_raw)
            if init.get("type") != "start":
                await ws.send_json({"type": "error", "message": "Expected 'start' config frame"})
                await ws.close()
                return

            profile = get_profile(init.get("profile", DEFAULT_PROFILE))
            passphrase = init.get("passphrase") or None
            client_sr = int(init.get("sample_rate", profile.sample_rate))
            save_enabled = bool(init.get("save", True))
            threshold = float(init.get("threshold", 0.16))
            warmup_s = max(0.0, float(init.get("warmup_s", 0.0)))
            arq_enabled = bool(init.get("arq", False)) and profile.phy == "ofdm"
        except Exception as exc:
            await ws.send_json({"type": "error", "message": f"Invalid start config: {exc}"})
            await ws.close()
            return

        cp_store = (
            CheckpointStore.for_save_dir(save_dir_path)
            if (profile.phy == "ofdm" and save_enabled)
            else None
        )
        responder = (
            FileTransferResponder(
                profile=profile,
                passphrase=passphrase,
                checkpoint_store=cp_store,
                output_files_dir=store.files_dir if save_enabled else None,
                sync_threshold=threshold,
            )
            if arq_enabled
            else None
        )
        receiver = (
            responder.receiver
            if responder is not None
            else StreamingReceiver(
                profile=profile,
                passphrase=passphrase,
                sync_threshold=threshold,
                checkpoint_store=cp_store,
                output_files_dir=store.files_dir if save_enabled else None,
            )
        )
        warmup_remaining = int(round(warmup_s * profile.sample_rate))
        last_level_sent = 0.0
        tid_width = 8 if profile.phy == "ofdm" else 4

        async def _emit_receiver_events(events) -> None:
            for ev in events:
                if ev.kind == "sync" and ev.sync is not None:
                    await ws.send_json(
                        {
                            "type": "sync",
                            "snr_db": round(ev.sync.snr_db, 2),
                            "score": round(ev.sync.correlation_score, 3),
                        }
                    )
                elif ev.kind == "manifest" and ev.manifest is not None:
                    await ws.send_json(
                        {
                            "type": "manifest",
                            "transfer_id": f"{ev.manifest.transfer_id:08X}",
                            "filename": ev.manifest.filename,
                            "file_size": ev.manifest.file_size,
                            "total_chunks": ev.manifest.total_chunks,
                            "encrypted": ev.manifest.encrypted,
                        }
                    )
                elif ev.kind == "header" and ev.header is not None:
                    await ws.send_json(
                        {
                            "type": "header",
                            "body_len": ev.header.body_len,
                            "chunk_index": ev.header.chunk_index,
                            "total_chunks": ev.header.total_chunks,
                            "encrypted": ev.header.is_encrypted,
                            "compressed": ev.header.is_compressed,
                            "header_fec": ev.header.header_errors_corrected,
                        }
                    )
                elif ev.kind == "chunk" and ev.chunk is not None:
                    c = ev.chunk
                    await ws.send_json(
                        {
                            "type": "chunk",
                            "transfer_id": f"{c.transfer_id:0{tid_width}X}",
                            "chunk_index": c.chunk_index,
                            "received": c.received_count,
                            "total": c.total_chunks,
                            "duplicate": c.duplicate,
                            "body_fec": c.body_errors_corrected,
                            "bytes_received": c.bytes_received,
                            "total_bytes": c.total_bytes,
                            "kbps": round(c.throughput_bps / 1024.0, 2),
                            "eta_s": round(c.eta_seconds, 1) if c.eta_seconds is not None else None,
                            "resumed": c.resumed,
                            "filename": c.filename,
                        }
                    )
                elif ev.kind == "message" and ev.message is not None and ev.sync is not None:
                    stored = (
                        store.save(ev.message, ev.sync, profile.name)
                        if save_enabled
                        else None
                    )
                    payload = (
                        asdict(stored)
                        if stored is not None
                        else {
                            "timestamp_utc": "",
                            "text": ev.message.text,
                            "profile": profile.name,
                            "encrypted": ev.message.encrypted,
                            "compressed": ev.message.compressed,
                            "snr_db": round(ev.sync.snr_db, 2),
                            "header_errors_corrected": ev.message.header_errors_corrected,
                            "body_errors_corrected": ev.message.body_errors_corrected,
                        }
                    )
                    await ws.send_json({"type": "message", "record": payload})
                elif ev.kind == "error":
                    await ws.send_json({"type": "error", "message": ev.error or "Decode error"})

        async def _emit_arq_events(arq_events) -> None:
            for ev in arq_events:
                if ev.kind == "manifest" and ev.manifest is not None:
                    await ws.send_json(
                        {
                            "type": "manifest",
                            "transfer_id": f"{ev.manifest.transfer_id:08X}",
                            "filename": ev.manifest.filename,
                            "file_size": ev.manifest.file_size,
                            "total_chunks": ev.manifest.total_chunks,
                            "encrypted": ev.manifest.encrypted,
                        }
                    )
                elif ev.kind == "chunk" and ev.chunk is not None:
                    c = ev.chunk
                    await ws.send_json(
                        {
                            "type": "chunk",
                            "transfer_id": f"{c.transfer_id:08X}",
                            "chunk_index": c.chunk_index,
                            "received": c.received_count,
                            "total": c.total_chunks,
                            "duplicate": c.duplicate,
                            "body_fec": c.body_errors_corrected,
                            "bytes_received": c.bytes_received,
                            "total_bytes": c.total_bytes,
                            "kbps": round(c.throughput_bps / 1024.0, 2),
                            "eta_s": round(c.eta_seconds, 1) if c.eta_seconds is not None else None,
                            "resumed": c.resumed,
                            "filename": c.filename,
                        }
                    )
                elif ev.kind == "complete" and ev.message is not None and ev.sync is not None:
                    stored = (
                        store.save(ev.message, ev.sync, profile.name)
                        if save_enabled
                        else None
                    )
                    payload = (
                        asdict(stored)
                        if stored is not None
                        else {"text": ev.message.text, "profile": profile.name}
                    )
                    await ws.send_json({"type": "message", "record": payload})
                elif ev.kind == "tx_audio" and ev.waveform is not None:
                    wav_bytes = _samples_to_wav_bytes(ev.waveform, profile.sample_rate)
                    await ws.send_json(
                        {
                            "type": "tx_audio",
                            "transfer_id": f"{ev.transfer_id or 0:08X}",
                            "reason": ev.tx_reason or "arq",
                            "delay_ms": 250,
                            "duration_s": round(len(ev.waveform) / profile.sample_rate, 2),
                            "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                        }
                    )
                elif ev.kind == "error":
                    await ws.send_json({"type": "error", "message": ev.error or "ARQ error"})

        await ws.send_json(
            {
                "type": "ready",
                "profile": profile.name,
                "phy": profile.phy,
                "arq": arq_enabled,
                "target_sample_rate": profile.sample_rate,
                "client_sample_rate": client_sr,
            }
        )

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break

                if msg.get("bytes") is not None:
                    raw = msg["bytes"]
                    if not raw:
                        continue
                    chunk = np.frombuffer(raw, dtype="<f4").astype(np.float64)
                    if client_sr != profile.sample_rate and chunk.size > 0:
                        g = math.gcd(profile.sample_rate, client_sr)
                        chunk = resample_poly(
                            chunk, profile.sample_rate // g, client_sr // g
                        )
                    chunk_f32 = chunk.astype(np.float32)
                    if warmup_remaining > 0:
                        if len(chunk_f32) <= warmup_remaining:
                            warmup_remaining -= len(chunk_f32)
                            continue
                        chunk_f32 = chunk_f32[warmup_remaining:]
                        warmup_remaining = 0

                    if responder is not None:
                        arq_evs = responder.feed_audio(chunk_f32)
                        now = time.monotonic()
                        if now - last_level_sent >= 0.2:
                            last_level_sent = now
                            await ws.send_json(
                                {"type": "level", "dbfs": round(receiver.last_rms_dbfs, 1)}
                            )
                        await _emit_arq_events(arq_evs)
                    else:
                        events = receiver.feed(chunk_f32)
                        now = time.monotonic()
                        if now - last_level_sent >= 0.2:
                            last_level_sent = now
                            await ws.send_json(
                                {"type": "level", "dbfs": round(receiver.last_rms_dbfs, 1)}
                            )
                        await _emit_receiver_events(events)

                elif msg.get("text") is not None:
                    ctrl = json.loads(msg["text"])
                    ctype = ctrl.get("type")
                    if ctype == "flush":
                        if responder is not None:
                            await _emit_arq_events(responder.flush())
                        else:
                            await _emit_receiver_events(receiver.flush())
                    elif ctype == "stop":
                        if responder is not None:
                            await _emit_arq_events(responder.flush())
                        else:
                            await _emit_receiver_events(receiver.flush())
                        break
        except WebSocketDisconnect:
            return
        finally:
            if cp_store is not None:
                cp_store.close()

    @app.websocket("/ws/chat")
    async def ws_chat(ws: WebSocket) -> None:
        await ws.accept()
        try:
            init_raw = await ws.receive_text()
            init = json.loads(init_raw)
            if init.get("type") != "start":
                await ws.send_json({"type": "error", "message": "Expected 'start' frame"})
                await ws.close()
                return

            profile = get_profile(init.get("profile", DEFAULT_PROFILE))
            sender_name = init.get("sender") or None
            passphrase = init.get("passphrase") or None
            client_sr = int(init.get("sample_rate", profile.sample_rate))
            save_enabled = bool(init.get("save", True))
            warmup_s = max(0.0, float(init.get("warmup_s", 0.0)))
            max_retries = int(init.get("max_retries", 2))
        except Exception as exc:
            await ws.send_json({"type": "error", "message": f"Invalid start config: {exc}"})
            await ws.close()
            return

        session = ChatSession(
            profile=profile,
            sender_name=sender_name,
            passphrase=passphrase,
            max_retries=max_retries,
        )
        warmup_remaining = int(round(warmup_s * profile.sample_rate))
        last_level_sent = 0.0

        async def _emit_chat_events(events) -> None:
            for ev in events:
                if ev.kind == "incoming" and ev.message is not None and ev.sync is not None:
                    stored = (
                        store.save(ev.message, ev.sync, profile.name)
                        if save_enabled
                        else None
                    )
                    await ws.send_json(
                        {
                            "type": "incoming",
                            "transfer_id": f"{ev.transfer_id:04X}",
                            "sender": ev.sender or "Peer",
                            "text": ev.text or "",
                            "snr_db": round(ev.sync.snr_db, 2),
                            "stored": asdict(stored) if stored else None,
                        }
                    )
                elif ev.kind == "ack" and ev.transfer_id is not None:
                    await ws.send_json(
                        {
                            "type": "ack",
                            "transfer_id": f"{ev.transfer_id:04X}",
                            "status": "delivered",
                        }
                    )
                elif ev.kind == "nack" and ev.transfer_id is not None:
                    await ws.send_json(
                        {
                            "type": "nack",
                            "transfer_id": f"{ev.transfer_id:04X}",
                            "missing_chunks": list(ev.missing_chunks),
                        }
                    )
                elif ev.kind == "tx_audio" and ev.waveform is not None and ev.transfer_id is not None:
                    wav_bytes = _samples_to_wav_bytes(ev.waveform, profile.sample_rate)
                    await ws.send_json(
                        {
                            "type": "tx_audio",
                            "transfer_id": f"{ev.transfer_id:04X}",
                            "reason": ev.tx_reason or "ctrl",
                            "delay_ms": 350 if ev.tx_reason in ("ack", "nack") else 0,
                            "duration_s": round(len(ev.waveform) / profile.sample_rate, 2),
                            "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                        }
                    )
                elif ev.kind == "error":
                    await ws.send_json({"type": "error", "message": ev.error or "Chat error"})

        await ws.send_json(
            {
                "type": "ready",
                "sender": session.sender_name,
                "profile": profile.name,
            }
        )

        try:
            while True:
                msg = await ws.receive()
                if msg["type"] == "websocket.disconnect":
                    break

                if msg.get("bytes") is not None:
                    raw = msg["bytes"]
                    if not raw:
                        continue
                    chunk = np.frombuffer(raw, dtype="<f4").astype(np.float64)
                    if client_sr != profile.sample_rate and chunk.size > 0:
                        g = math.gcd(profile.sample_rate, client_sr)
                        chunk = resample_poly(
                            chunk, profile.sample_rate // g, client_sr // g
                        )
                    chunk_f32 = chunk.astype(np.float32)
                    if warmup_remaining > 0:
                        if len(chunk_f32) <= warmup_remaining:
                            warmup_remaining -= len(chunk_f32)
                            continue
                        chunk_f32 = chunk_f32[warmup_remaining:]
                        warmup_remaining = 0

                    events = session.feed_audio(chunk_f32)
                    now = time.monotonic()
                    if now - last_level_sent >= 0.2:
                        last_level_sent = now
                        await ws.send_json(
                            {"type": "level", "dbfs": round(session.last_rms_dbfs, 1)}
                        )
                    await _emit_chat_events(events)

                elif msg.get("text") is not None:
                    ctrl = json.loads(msg["text"])
                    ctype = ctrl.get("type")
                    if ctype == "send":
                        text = str(ctrl.get("text", "")).strip()
                        if not text:
                            continue
                        tid, chunks, waveform = session.prepare_send(text)
                        wav_bytes = _samples_to_wav_bytes(waveform, profile.sample_rate)
                        await ws.send_json(
                            {
                                "type": "tx_audio",
                                "transfer_id": f"{tid:04X}",
                                "reason": "message",
                                "text": text,
                                "chunks": len(chunks),
                                "delay_ms": 0,
                                "duration_s": round(len(waveform) / profile.sample_rate, 2),
                                "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                            }
                        )
                    elif ctype == "retry":
                        tid = int(str(ctrl.get("transfer_id", "0")), 16)
                        retry_wave = session.build_retry_waveform(tid)
                        if retry_wave is not None:
                            wav_bytes = _samples_to_wav_bytes(retry_wave, profile.sample_rate)
                            await ws.send_json(
                                {
                                    "type": "tx_audio",
                                    "transfer_id": f"{tid:04X}",
                                    "reason": "timeout_retry",
                                    "delay_ms": 0,
                                    "duration_s": round(len(retry_wave) / profile.sample_rate, 2),
                                    "wav_b64": base64.b64encode(wav_bytes).decode("ascii"),
                                }
                            )
                        else:
                            await ws.send_json(
                                {
                                    "type": "status",
                                    "transfer_id": f"{tid:04X}",
                                    "status": "unconfirmed",
                                }
                            )
                    elif ctype == "flush":
                        await _emit_chat_events(session.flush())
                    elif ctype == "stop":
                        await _emit_chat_events(session.flush())
                        break
        except WebSocketDisconnect:
            return

    return app
