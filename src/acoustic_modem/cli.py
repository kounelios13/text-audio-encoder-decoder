"""Command-line interface for Acoustic Modem (Protocols v3 & v4)."""

from __future__ import annotations

import argparse
from pathlib import Path
import queue
import random
import shutil
import sys
import threading
import time

import numpy as np

from .audio_io import (
    AudioIOError,
    ReceiverEvent,
    _import_sounddevice,
    decode_wav_stream,
    iter_modulate_v4,
    list_audio_devices,
    listen_microphone,
    play_audio,
    play_audio_stream,
    read_wav,
    write_wav,
    write_wav_stream,
)
from .chat import ChatSession
from .checkpoints import CheckpointStore
from .crypto import DecryptionError
from .dsp import DSPError, decode_audio_buffer, modulate_transfer
from .file_arq import ArqEvent, FileTransferResponder, FileTransferSession
from .framing import (
    PAYLOAD_TEXT,
    FramingError,
    encode_file_transfer,
    encode_text_transfer,
)
from .framing_v4 import (
    encode_v4_bytes_transfer,
    iter_encode_v4_file,
    parse_chunk_ranges,
    prepare_v4_file_transfer,
)
from .profiles import DEFAULT_PROFILE, PROFILES, AudioProfile, get_profile
from .storage import MessageStore


def _parse_device(raw: str | None) -> int | str | None:
    if raw is None:
        return None
    if raw.isdigit():
        return int(raw)
    return raw


def _parse_transfer_id(raw: str | None) -> int | None:
    if raw is None:
        return None
    cleaned = raw.strip().lower()
    if cleaned.startswith("0x"):
        cleaned = cleaned[2:]
    return int(cleaned, 16) & 0xFFFFFFFF


def _format_bytes(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.2f} MB"


def _format_mmss(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "--:--"
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    if hrs > 0:
        return f"{hrs:02d}:{mins:02d}:{secs:02d}"
    return f"{mins:02d}:{secs:02d}"


def _validate_amplitude(amplitude: float) -> float:
    if not (0.0 < amplitude <= 1.0):
        raise ValueError(f"Amplitude must be in (0.0, 1.0], got {amplitude}")
    return amplitude


def _warn_long_duration(est_seconds: float, assume_yes: bool) -> bool:
    """Warn if estimated transfer exceeds 30 minutes; return False if user declines."""
    if est_seconds <= 1800.0:
        return True
    print(
        f"Warning: Estimated transfer duration is {_format_mmss(est_seconds)} (> 30 min).",
        file=sys.stderr,
    )
    if assume_yes or not sys.stdin.isatty():
        return True
    ans = input("Continue? [y/N] ").strip().lower()
    return ans in ("y", "yes")


def _cmd_devices() -> int:
    devices = list_audio_devices()
    if not devices:
        print("No audio devices found.")
        return 0

    print(f"{'ID':>3}  {'In':>2}  {'Out':>3}  {'Rate':>7}  Name")
    print("-" * 68)
    for dev in devices:
        tags = []
        if dev.is_default_input:
            tags.append("default in")
        if dev.is_default_output:
            tags.append("default out")
        tag_str = f"  [{', '.join(tags)}]" if tags else ""
        print(
            f"{dev.index:>3}  {dev.max_input_channels:>2}  "
            f"{dev.max_output_channels:>3}  {int(dev.default_sample_rate):>7}  "
            f"{dev.name}{tag_str}"
        )
    return 0


def _build_transfer_chunks(args: argparse.Namespace, profile: AudioProfile) -> tuple[list[bytes], str]:
    if args.text is not None and args.file is not None:
        raise ValueError("Provide either inline text or --file, not both")
    if args.text is None and args.file is None:
        raise ValueError("Provide either inline text or --file")

    max_bytes = (
        args.max_bytes
        if getattr(args, "max_bytes", None) is not None
        else profile.max_transfer_bytes
    )

    if args.file is not None:
        path = Path(args.file)
        if not path.exists():
            raise FileNotFoundError(f"Input file not found: {path}")
        binary_flag = True if getattr(args, "binary", False) else None
        chunks = encode_file_transfer(
            path,
            profile,
            passphrase=args.passphrase,
            max_bytes=max_bytes,
            binary=binary_flag,
        )
        desc = f"{path.name} ({path.stat().st_size} bytes)"
        return chunks, desc

    assert args.text is not None
    chunks = encode_text_transfer(
        args.text, profile, passphrase=args.passphrase, max_bytes=max_bytes
    )
    desc = f"{len(args.text.encode('utf-8'))} bytes"
    return chunks, desc


def _send_ofdm_arq(args: argparse.Namespace, profile: AudioProfile, amplitude: float) -> int:
    if args.file is None:
        raise ValueError("--arq requires --file on OFDM profiles")
    max_bytes = args.max_bytes if args.max_bytes is not None else profile.max_transfer_bytes
    tid = _parse_transfer_id(args.transfer_id)
    binary_flag = True if getattr(args, "binary", False) else None

    session = FileTransferSession(
        args.file,
        profile,
        passphrase=args.passphrase,
        amplitude=amplitude,
        binary=binary_flag,
        max_bytes=max_bytes,
        transfer_id=tid,
    )
    est_s = profile.estimate_transfer_duration_s(session.manifest.file_size)
    if not _warn_long_duration(est_s, args.yes):
        print("Transfer cancelled.")
        return 0

    out_dev = _parse_device(args.device)
    in_dev = _parse_device(args.input_device)
    arq_timeout_s = args.arq_timeout or max(5.0, profile.ack_timeout_s)
    sd = _import_sounddevice()

    print(
        f"ARQ TX: {Path(args.file).name} ({_format_bytes(session.manifest.file_size)}, "
        f"{session.total_chunks} chunks, profile={profile.name}, "
        f"tid={session.transfer_id:08X}, est={_format_mmss(est_s)})"
    )

    def _tx_burst(burst_iter) -> None:
        play_audio_stream(burst_iter, profile.sample_rate, device=out_dev)
        time.sleep(0.35)  # post-TX reverb cooldown

    def _rx_feedback() -> list[ArqEvent]:
        audio_q: queue.Queue[np.ndarray] = queue.Queue()

        def _cb(indata, frames, time_info, status):  # noqa: ARG001
            audio_q.put(indata[:, 0].copy())

        deadline = time.monotonic() + arq_timeout_s
        collected: list[np.ndarray] = []
        with sd.InputStream(
            samplerate=profile.sample_rate,
            channels=1,
            dtype="float32",
            device=in_dev,
            blocksize=0,
            latency="high",
            callback=_cb,
        ):
            while time.monotonic() < deadline:
                try:
                    blk = audio_q.get(timeout=0.1)
                except queue.Empty:
                    continue
                collected.append(blk)
                evs = session.decode_feedback_events(blk)
                if evs:
                    return evs
        if collected:
            return session.decode_feedback_events(np.zeros(int(0.35 * profile.sample_rate), dtype=np.float32))
        return []

    result = session.run_arq_transfer(
        _tx_burst,
        _rx_feedback,
        on_status=lambda msg: print(f"  [ARQ] {msg}"),
    )
    if result.delivered:
        print(
            f"Transfer delivered! tid={result.transfer_id:08X} | "
            f"chunks={result.total_chunks} | retransmitted={result.retransmitted_chunks}"
        )
        return 0
    print(
        f"Transfer unconfirmed (no final ACK). tid={result.transfer_id:08X} | "
        f"retransmitted={result.retransmitted_chunks}",
        file=sys.stderr,
    )
    return 1


def _cmd_send(args: argparse.Namespace) -> int:
    profile = get_profile(args.profile)
    amplitude = _validate_amplitude(args.amplitude)

    if profile.phy == "ofdm":
        if args.text is not None and args.file is not None:
            raise ValueError("Provide either inline text or --file, not both")
        if args.text is None and args.file is None:
            raise ValueError("Provide either inline text or --file")

        if args.arq:
            return _send_ofdm_arq(args, profile, amplitude)

        max_bytes = (
            args.max_bytes if args.max_bytes is not None else profile.max_transfer_bytes
        )
        tid = _parse_transfer_id(args.transfer_id)
        out_dev = _parse_device(args.device)

        if args.file is not None:
            file_path = Path(args.file)
            binary_flag = True if getattr(args, "binary", False) else None
            manifest, _, cipher = prepare_v4_file_transfer(
                file_path,
                profile,
                passphrase=args.passphrase,
                binary=binary_flag,
                max_bytes=max_bytes,
                transfer_id=tid,
            )
            selected_chunks = (
                parse_chunk_ranges(args.chunks, total_chunks=manifest.total_chunks)
                if args.chunks
                else None
            )
            n_send = len(selected_chunks) if selected_chunks is not None else manifest.total_chunks
            est_bytes = min(manifest.file_size, n_send * manifest.raw_chunk_size)
            est_s = profile.estimate_transfer_duration_s(est_bytes, repeat=args.repeat)
            if not _warn_long_duration(est_s, args.yes):
                print("Transfer cancelled.")
                return 0

            print(
                f"Streaming {file_path.name} ({_format_bytes(manifest.file_size)}, "
                f"profile={profile.name}, chunks={n_send}/{manifest.total_chunks}, "
                f"repeat={args.repeat}x, tid={manifest.transfer_id:08X}, est={_format_mmss(est_s)})..."
            )
            t0 = time.monotonic()
            sent_chunks = 0

            def _on_chunk(c_idx: int, _n_samp: int) -> None:
                nonlocal sent_chunks
                if c_idx < 0:
                    return
                sent_chunks += 1
                elapsed = max(1e-3, time.monotonic() - t0)
                bytes_done = min(est_bytes, sent_chunks * manifest.raw_chunk_size)
                rate = bytes_done / elapsed
                eta = max(0.0, (est_bytes - bytes_done) / rate) if rate > 0 else None
                sys.stdout.write(
                    f"\r[TX {sent_chunks}/{n_send * args.repeat}] "
                    f"{_format_bytes(bytes_done)} / {_format_bytes(est_bytes)} | "
                    f"{rate / 1024:.1f} KB/s | ETA {_format_mmss(eta)} | "
                    f"tid={manifest.transfer_id:08X}   "
                )
                sys.stdout.flush()

            def _all_frames():
                for _ in range(args.repeat):
                    yield from iter_encode_v4_file(
                        file_path,
                        profile,
                        manifest=manifest,
                        cipher=cipher,
                        chunk_indices=selected_chunks,
                        include_manifest=True,
                    )

            play_audio_stream(
                iter_modulate_v4(_all_frames(), profile, amplitude=amplitude),
                profile.sample_rate,
                device=out_dev,
                on_chunk_played=_on_chunk,
            )
            sys.stdout.write("\n")
            print("Transmission complete.")
            return 0

        # Inline text on OFDM profile
        assert args.text is not None
        raw = args.text.encode("utf-8")
        manifest, frames = encode_v4_bytes_transfer(
            raw,
            profile,
            payload_type=PAYLOAD_TEXT,
            passphrase=args.passphrase,
            max_bytes=max_bytes,
            transfer_id=tid,
        )
        print(
            f"Transmitting {len(raw)} bytes (profile={profile.name}, "
            f"chunks={manifest.total_chunks}, tid={manifest.transfer_id:08X})..."
        )

        def _text_frames():
            for _ in range(args.repeat):
                for i, f in enumerate(frames):
                    yield i, f

        play_audio_stream(
            iter_modulate_v4(_text_frames(), profile, amplitude=amplitude),
            profile.sample_rate,
            device=out_dev,
        )
        print("Transmission complete.")
        return 0

    # Legacy FSK / MFSK (Protocol v3)
    chunks, desc = _build_transfer_chunks(args, profile)
    waveform = modulate_transfer(
        chunks, profile, amplitude=amplitude, repeat=args.repeat
    )
    duration_s = len(waveform) / profile.sample_rate

    print(
        f"Transmitting {desc} "
        f"(profile={profile.name}, chunks={len(chunks)}, repeat={args.repeat}x, "
        f"encrypted={'yes' if args.passphrase else 'no'}, duration={duration_s:.2f}s)..."
    )
    play_audio(waveform, profile.sample_rate, device=_parse_device(args.device))
    print("Transmission complete.")
    return 0


def _cmd_listen(args: argparse.Namespace) -> int:
    profile = get_profile(args.profile)
    store = None if args.no_save else MessageStore(args.save_dir)
    cp_store = (
        CheckpointStore.for_save_dir(args.save_dir)
        if (profile.phy == "ofdm" and not args.no_save)
        else None
    )
    device = _parse_device(args.device)
    out_dev = _parse_device(args.output_device)
    amplitude = _validate_amplitude(args.amplitude)

    print(
        f"Acoustic Modem Listener — profile={profile.name} "
        f"({profile.phy.upper()}, {profile.sample_rate} Hz)"
    )
    print(f"Encryption: {'enabled (passphrase set)' if args.passphrase else 'disabled (plaintext)'}")
    if store is not None:
        print(f"Auto-save inbox: {store.save_dir.resolve()}")
    else:
        print("Auto-save inbox: disabled (--no-save)")
    if cp_store is not None:
        print(f"Resumable checkpoints: {cp_store.db_path.resolve()}")
    if args.arq and profile.phy == "ofdm":
        print("Superframe ARQ responder: ENABLED (auto ACK / bitmap NACK)")
    print("Tip: Disable OS mic Noise Suppression / Windows Voice Clarity for best range.")
    print("Press Ctrl+C to stop.\n")

    last_level_print = 0.0
    level_line_active = False

    def _clear_level_line() -> None:
        nonlocal level_line_active
        if level_line_active:
            sys.stdout.write("\r" + " " * 78 + "\r")
            sys.stdout.flush()
            level_line_active = False

    def _on_level(dbfs: float) -> None:
        nonlocal last_level_print, level_line_active
        now = time.monotonic()
        if now - last_level_print < 0.25:
            return
        last_level_print = now
        bars = max(0, min(20, int((dbfs + 60.0) / 3.0)))
        meter = "#" * bars + "." * (20 - bars)
        sys.stdout.write(f"\r[LISTENING] [{meter}] {dbfs:6.1f} dBFS")
        sys.stdout.flush()
        level_line_active = True

    def _on_event(event: ReceiverEvent) -> None:
        _clear_level_line()
        if event.kind == "sync" and event.sync is not None:
            print(
                f"[SYNC] Chirp detected (SNR: {event.sync.snr_db:.1f} dB, "
                f"score: {event.sync.correlation_score:.2f})"
            )
        elif event.kind == "manifest" and event.manifest is not None:
            m = event.manifest
            print(
                f"[MANIFEST] tid={m.transfer_id:08X} | {m.filename or 'text'} "
                f"({_format_bytes(m.file_size)}, {m.total_chunks} chunks, "
                f"enc={'yes' if m.encrypted else 'no'})"
            )
        elif event.kind == "header" and event.header is not None:
            h = event.header
            chunk_str = (
                f", chunk={h.chunk_index + 1}/{h.total_chunks}"
                if h.total_chunks > 1
                else ""
            )
            print(
                f"[HEADER] Receiving {h.body_len} bytes{chunk_str} "
                f"(encrypted={'yes' if h.is_encrypted else 'no'}, "
                f"compressed={'yes' if h.is_compressed else 'no'}, "
                f"header_fec={h.header_errors_corrected})"
            )
        elif event.kind == "chunk" and event.chunk is not None:
            c = event.chunk
            dup_str = " [duplicate]" if c.duplicate else ""
            res_str = " [resumed]" if c.resumed else ""
            tid_fmt = f"0x{c.transfer_id:08X}" if profile.phy == "ofdm" else f"0x{c.transfer_id:04X}"
            rate_str = (
                f" | {c.throughput_bps / 1024:.1f} KB/s | ETA {_format_mmss(c.eta_seconds)}"
                if c.throughput_bps > 0
                else ""
            )
            print(
                f"[CHUNK {c.received_count}/{c.total_chunks}] "
                f"transfer={tid_fmt} (idx={c.chunk_index}, "
                f"fec={c.body_errors_corrected} B){rate_str}{res_str}{dup_str}"
            )
        elif event.kind == "message" and event.message is not None and event.sync is not None:
            m = event.message
            fec_total = m.header_errors_corrected + m.body_errors_corrected
            size_b = m.size_bytes if m.size_bytes is not None else len(m.data)
            if m.payload_type == "file":
                print(
                    f"[FILE] {m.filename} ({_format_bytes(size_b)}, "
                    f"chunks={m.total_chunks}, FEC={fec_total} B, "
                    f"sha256={m.sha256[:12]}...)"
                )
            else:
                print(f"[MESSAGE] (chunks={m.total_chunks}, FEC corrected {fec_total} B):\n{m.text}")
            if store is not None:
                saved = store.save(m, event.sync, profile.name)
                if saved.saved_file:
                    print(f"[SAVED FILE] -> {store.save_dir / saved.saved_file}")
                else:
                    print(f"[SAVED] -> {store.jsonl_path}")
            print("-" * 60)
        elif event.kind == "error":
            print(f"[ERROR] {event.error}")

    try:
        if args.arq and profile.phy == "ofdm":
            sd = _import_sounddevice()
            tx_mute = threading.Event()
            audio_q: queue.Queue[np.ndarray] = queue.Queue()
            responder = FileTransferResponder(
                profile,
                passphrase=args.passphrase,
                checkpoint_store=cp_store,
                output_files_dir=store.files_dir if store is not None else None,
                amplitude=amplitude,
                sync_threshold=args.threshold,
            )

            def _cb(indata, frames, time_info, status):  # noqa: ARG001
                if tx_mute.is_set():
                    return
                audio_q.put(indata[:, 0].copy())

            with sd.InputStream(
                samplerate=profile.sample_rate,
                channels=1,
                dtype="float32",
                device=device,
                blocksize=0,
                latency="high",
                callback=_cb,
            ):
                while True:
                    try:
                        chunk = audio_q.get(timeout=0.1)
                    except queue.Empty:
                        continue
                    arq_evs = responder.feed_audio(chunk)
                    _on_level(responder.receiver.last_rms_dbfs)
                    for aev in arq_evs:
                        _clear_level_line()
                        if aev.kind == "manifest" and aev.manifest is not None:
                            print(
                                f"[MANIFEST] tid={aev.manifest.transfer_id:08X} | "
                                f"{aev.manifest.filename or 'text'} "
                                f"({_format_bytes(aev.manifest.file_size)}, "
                                f"{aev.manifest.total_chunks} chunks)"
                            )
                        elif aev.kind == "chunk" and aev.chunk is not None:
                            c = aev.chunk
                            print(
                                f"[CHUNK {c.received_count}/{c.total_chunks}] "
                                f"tid={c.transfer_id:08X} idx={c.chunk_index}"
                            )
                        elif aev.kind == "complete" and aev.message is not None and aev.sync is not None:
                            print(f"[COMPLETE] {aev.message.text} (sha256={aev.message.sha256[:12]}...)")
                            if store is not None:
                                saved = store.save(aev.message, aev.sync, profile.name)
                                if saved.saved_file:
                                    print(f"[SAVED FILE] -> {store.save_dir / saved.saved_file}")
                        elif aev.kind == "tx_audio" and aev.waveform is not None:
                            print(f"[ARQ TX] Sending {aev.tx_reason} (missing={list(aev.missing_chunks)})")
                            tx_mute.set()
                            try:
                                time.sleep(0.25)
                                play_audio(aev.waveform, profile.sample_rate, device=out_dev)
                                time.sleep(0.35)
                            finally:
                                tx_mute.clear()
                        elif aev.kind == "error":
                            print(f"[ERROR] {aev.error}")
        else:
            listen_microphone(
                profile=profile,
                on_event=_on_event,
                passphrase=args.passphrase,
                device=device,
                on_level=_on_level,
                sync_threshold=args.threshold,
                checkpoint_store=cp_store,
                output_files_dir=store.files_dir if store is not None else None,
            )
    except KeyboardInterrupt:
        pass
    finally:
        if cp_store is not None:
            cp_store.close()
        _clear_level_line()
        print("Listener stopped.")
    return 0


def _cmd_encode_wav(args: argparse.Namespace) -> int:
    profile = get_profile(args.profile)
    amplitude = _validate_amplitude(args.amplitude)

    if profile.phy == "ofdm":
        if args.text is not None and args.file is not None:
            raise ValueError("Provide either inline text or --file, not both")
        if args.text is None and args.file is None:
            raise ValueError("Provide either inline text or --file")

        max_bytes = (
            args.max_bytes if args.max_bytes is not None else profile.max_transfer_bytes
        )
        tid = _parse_transfer_id(args.transfer_id)

        if args.file is not None:
            file_path = Path(args.file)
            binary_flag = True if getattr(args, "binary", False) else None
            manifest, _, cipher = prepare_v4_file_transfer(
                file_path,
                profile,
                passphrase=args.passphrase,
                binary=binary_flag,
                max_bytes=max_bytes,
                transfer_id=tid,
            )
            selected_chunks = (
                parse_chunk_ranges(args.chunks, total_chunks=manifest.total_chunks)
                if args.chunks
                else None
            )

            def _frames():
                for _ in range(args.repeat):
                    yield from iter_encode_v4_file(
                        file_path,
                        profile,
                        manifest=manifest,
                        cipher=cipher,
                        chunk_indices=selected_chunks,
                        include_manifest=True,
                    )

            out_path, total_samples = write_wav_stream(
                args.output,
                iter_modulate_v4(_frames(), profile, amplitude=amplitude),
                profile.sample_rate,
            )
            desc = f"{file_path.name} ({_format_bytes(manifest.file_size)})"
            n_chunks = (
                len(selected_chunks)
                if selected_chunks is not None
                else manifest.total_chunks
            )
        else:
            assert args.text is not None
            raw = args.text.encode("utf-8")
            manifest, frames = encode_v4_bytes_transfer(
                raw,
                profile,
                payload_type=PAYLOAD_TEXT,
                passphrase=args.passphrase,
                max_bytes=max_bytes,
                transfer_id=tid,
            )

            def _text_frames():
                for _ in range(args.repeat):
                    for i, f in enumerate(frames):
                        yield i, f

            out_path, total_samples = write_wav_stream(
                args.output,
                iter_modulate_v4(_text_frames(), profile, amplitude=amplitude),
                profile.sample_rate,
            )
            desc = f"{len(raw)} bytes"
            n_chunks = manifest.total_chunks

        duration_s = total_samples / profile.sample_rate
        print(f"WAV written: {out_path}")
        print(
            f"Profile: {profile.name} | Payload: {desc} | Chunks: {n_chunks} | "
            f"Transfer ID: {manifest.transfer_id:08X} | Repeat: {args.repeat}x | "
            f"Encrypted: {'yes' if args.passphrase else 'no'} | Duration: {duration_s:.2f}s"
        )
        return 0

    chunks, desc = _build_transfer_chunks(args, profile)
    waveform = modulate_transfer(
        chunks, profile, amplitude=amplitude, repeat=args.repeat
    )
    out_path = write_wav(args.output, waveform, profile.sample_rate)
    duration_s = len(waveform) / profile.sample_rate

    print(f"WAV written: {out_path}")
    print(
        f"Profile: {profile.name} | Payload: {desc} | Chunks: {len(chunks)} | "
        f"Repeat: {args.repeat}x | Encrypted: {'yes' if args.passphrase else 'no'} | "
        f"Duration: {duration_s:.2f}s"
    )
    return 0


def _cmd_decode_wav(args: argparse.Namespace) -> int:
    profile = get_profile(args.profile)

    if profile.phy == "ofdm":
        store = MessageStore(args.save_dir) if args.save_dir else None
        cp_store = CheckpointStore.for_save_dir(args.save_dir) if args.save_dir else None
        out_files_dir = store.files_dir if store is not None else None
        try:
            msg, sync = decode_wav_stream(
                args.wav,
                profile,
                passphrase=args.passphrase,
                checkpoint_store=cp_store,
                output_files_dir=out_files_dir,
                sync_threshold=args.threshold,
            )
        finally:
            if cp_store is not None:
                cp_store.close()
    else:
        store = MessageStore(args.save_dir) if args.save_dir else None
        samples, _ = read_wav(args.wav, target_sample_rate=profile.sample_rate)
        msg, sync = decode_audio_buffer(
            samples,
            profile,
            passphrase=args.passphrase,
            sync_threshold=args.threshold,
        )

    fec_total = msg.header_errors_corrected + msg.body_errors_corrected
    print(
        f"[DECODED] profile={profile.name} | type={msg.payload_type} | "
        f"chunks={msg.total_chunks} | SNR={sync.snr_db:.1f} dB | "
        f"encrypted={'yes' if msg.encrypted else 'no'} | "
        f"compressed={'yes' if msg.compressed else 'no'} | FEC={fec_total} B"
    )
    print(msg.text)

    if args.output:
        out_path = Path(args.output)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if msg.payload_type == "file":
            if msg.saved_path and Path(msg.saved_path).exists():
                shutil.copyfile(msg.saved_path, out_path)
            else:
                out_path.write_bytes(msg.data)
            print(f"Saved binary file to: {out_path}")
        else:
            out_path.write_text(msg.text, encoding="utf-8")
            print(f"Saved text to: {out_path}")

    if store is not None:
        saved = store.save(msg, sync, profile.name)
        if saved.saved_file:
            print(f"Saved file to inbox: {store.save_dir / saved.saved_file}")
        print(f"Saved to inbox: {store.jsonl_path}")

    return 0


def _cmd_transfers(args: argparse.Namespace) -> int:
    cp_store = CheckpointStore.for_save_dir(args.save_dir)
    try:
        if args.delete:
            tid = _parse_transfer_id(args.delete)
            assert tid is not None
            removed = cp_store.delete_transfer(tid)
            if removed:
                print(f"Deleted transfer checkpoint {tid:08X}.")
            else:
                print(f"Transfer checkpoint {tid:08X} not found.")
            return 0

        if args.prune:
            removed = cp_store.prune_stale(older_than_days=args.older_than_days)
            print(
                f"Pruned {removed} stale transfer checkpoint(s) "
                f"(older than {args.older_than_days:g} days)."
            )
            return 0

        transfers = cp_store.list_transfers()
        if not transfers:
            print("No incomplete resumable transfers.")
            return 0

        print(
            f"{'Transfer ID':<12} {'Profile':<16} {'Progress':<18} "
            f"{'File':<24} Missing Chunks"
        )
        print("-" * 88)
        for t in transfers:
            pct = f"{t.received_chunks}/{t.total_chunks} ({t.percent_complete:4.1f}%)"
            name = (t.filename or "(awaiting manifest)")[:24]
            spec = cp_store.missing_chunks_spec(t.transfer_id) if t.total_chunks > 0 else "?"
            print(
                f"{t.transfer_id:08X}     {t.profile:<16} {pct:<18} {name:<24} {spec}"
            )
            if spec and spec != "?":
                print(
                    f"  Resume cmd: acoustic-modem send --file <path> --profile {t.profile or 'ofdm-cable'} "
                    f"--transfer-id {t.transfer_id:08X} --chunks {spec}"
                )
        return 0
    finally:
        cp_store.close()


def _cmd_web(args: argparse.Namespace) -> int:
    try:
        import uvicorn
        from .web import create_app, ensure_self_signed_cert, get_lan_ip
    except ImportError as exc:
        raise AudioIOError(
            "Web dependencies not installed. Run 'pip install -e \".[web]\"'."
        ) from exc

    app = create_app(save_dir=args.save_dir)
    scheme = "https" if args.https else "http"
    ssl_kwargs: dict[str, str] = {}

    if args.https:
        cert_dir = Path(args.cert_dir).expanduser()
        cert_path, key_path = ensure_self_signed_cert(cert_dir)
        ssl_kwargs["ssl_certfile"] = str(cert_path)
        ssl_kwargs["ssl_keyfile"] = str(key_path)
        print(f"TLS certificate: {cert_path}")

    print(f"Acoustic Modem Web App (inbox: {Path(args.save_dir).resolve()})")
    print(f"  Local URL : {scheme}://127.0.0.1:{args.port}")
    lan_ip = get_lan_ip()
    if args.host in ("0.0.0.0", "::") and lan_ip:
        print(f"  LAN URL   : {scheme}://{lan_ip}:{args.port}")
        if not args.https:
            print(
                "  Note: Browsers require --https for microphone access on LAN IPs."
            )
    print("Press Ctrl+C to stop.\n")

    uvicorn.run(app, host=args.host, port=args.port, **ssl_kwargs)
    return 0


def _cmd_chat(args: argparse.Namespace) -> int:
    from .profiles import PROFILES

    def _print_profiles() -> None:
        print("Available profiles:")
        for name in sorted(PROFILES):
            p = PROFILES[name]
            marker = " (current)" if name == profile.name else ""
            print(f"  {name}{marker} — {p.description}")

    def _handle_command(line: str) -> bool:
        """Handle chat commands. Returns True if command was handled."""
        nonlocal profile, session, ack_timeout, _restart_rx
        parts = line.split()
        cmd = parts[0].lower()
        if cmd == "/profile" or cmd == "/switch":
            if len(parts) < 2:
                print("Usage: /profile <name>  or  /switch <name>")
                _print_profiles()
                return True
            new_name = parts[1]
            if new_name not in PROFILES:
                print(f"Unknown profile '{new_name}'.")
                _print_profiles()
                return True
            if new_name == profile.name:
                print(f"Already using profile '{profile.name}'.")
                return True
            profile = get_profile(new_name)
            ack_timeout = args.ack_timeout or profile.ack_timeout_s
            session = ChatSession(
                profile=profile,
                sender_name=args.name,
                passphrase=args.passphrase,
                amplitude=amplitude,
                max_retries=args.max_retries,
                sync_threshold=args.threshold,
            )
            print(f"Switched to profile: {profile.name}")
            _restart_rx = True
            return True
        if cmd == "/profiles":
            _print_profiles()
            return True
        if cmd in ("/quit", "/exit"):
            return "quit"
        return False

    profile = get_profile(args.profile)
    amplitude = _validate_amplitude(args.amplitude)
    store = None if args.no_save else MessageStore(args.save_dir)
    in_dev = _parse_device(args.input_device)
    out_dev = _parse_device(args.output_device)
    ack_timeout = args.ack_timeout or profile.ack_timeout_s

    session = ChatSession(
        profile=profile,
        sender_name=args.name,
        passphrase=args.passphrase,
        amplitude=amplitude,
        max_retries=args.max_retries,
        sync_threshold=args.threshold,
    )

    sd = _import_sounddevice()
    stop_event = threading.Event()
    tx_mute = threading.Event()
    tx_lock = threading.Lock()
    ack_events: dict[int, threading.Event] = {}
    audio_q: queue.Queue = queue.Queue()
    _restart_rx = False
    _rx_thread: threading.Thread | None = None

    def _transmit(waveform, label: str) -> None:
        with tx_lock:
            tx_mute.set()
            try:
                play_audio(waveform, profile.sample_rate, device=out_dev)
                time.sleep(0.40)  # post-TX room reverb cooldown
            finally:
                tx_mute.clear()

    def _mic_cb(indata, frames, time_info, status):  # noqa: ARG001
        if tx_mute.is_set():
            return
        audio_q.put(indata[:, 0].copy())

    def _rx_worker() -> None:
        nonlocal _restart_rx, session, profile, ack_timeout
        warmup = int(round(0.25 * profile.sample_rate))
        with sd.InputStream(
            samplerate=profile.sample_rate,
            channels=1,
            dtype="float32",
            device=in_dev,
            blocksize=0,
            latency="high",
            callback=_mic_cb,
        ):
            while not stop_event.is_set():
                if _restart_rx:
                    # Profile was switched; re-create stream with new sample rate
                    _restart_rx = False
                    break
                try:
                    chunk = audio_q.get(timeout=0.1)
                except queue.Empty:
                    for ev in session.check_stalled_transfers():
                        if ev.kind == "tx_audio" and ev.waveform is not None:
                            print(f"\n[NACK ->] Requesting missing chunks {ev.missing_chunks}", flush=True)
                            _transmit(ev.waveform, "nack")
                    continue
                if warmup > 0:
                    if len(chunk) <= warmup:
                        warmup -= len(chunk)
                        continue
                    chunk = chunk[warmup:]
                    warmup = 0

                for ev in session.feed_audio(chunk):
                    if ev.kind == "incoming" and ev.message is not None and ev.sync is not None:
                        print(
                            f"\n[{ev.sender}] (SNR={ev.sync.snr_db:.1f} dB): {ev.text}",
                            flush=True,
                        )
                        if store is not None:
                            store.save(ev.message, ev.sync, profile.name)
                    elif ev.kind == "chunk" and ev.chunk is not None:
                        print(
                            f"\n[CHUNK {ev.chunk.received_count}/{ev.chunk.total_chunks}]",
                            flush=True,
                        )
                    elif ev.kind == "ack" and ev.transfer_id is not None:
                        evt = ack_events.get(ev.transfer_id)
                        if evt is not None:
                            evt.set()
                    elif ev.kind == "tx_audio" and ev.waveform is not None:
                        time.sleep(0.35)  # half-duplex turnaround guard
                        _transmit(ev.waveform, ev.tx_reason or "ctrl")
                    elif ev.kind == "error":
                        print(f"\n[RX ERROR] {ev.error}", flush=True)

    print(
        f"Acoustic Modem v3 Chat — you={session.sender_name} | "
        f"profile={profile.name} | encrypted={'yes' if args.passphrase else 'no'}"
    )
    print("Commands: /profile <name>, /switch <name>, /profiles, /quit, /exit")
    print("Type a message and press Enter to transmit.\n")

    rx_thread = threading.Thread(target=_rx_worker, daemon=True)
    rx_thread.start()

    try:
        while not stop_event.is_set():
            try:
                line = input(f"{session.sender_name}> ").strip()
            except EOFError:
                break
            if not line:
                continue
            cmd_result = _handle_command(line)
            if cmd_result == "quit":
                break
            if cmd_result:
                # Command handled (profile switch); restart RX worker if needed
                if _restart_rx:
                    # Wait for old RX thread to exit
                    rx_thread.join(timeout=2.0)
                    # Start new RX thread with updated profile/sample_rate
                    _rx_thread = rx_thread
                    rx_thread = threading.Thread(target=_rx_worker, daemon=True)
                    rx_thread.start()
                    # Update ack_timeout in case profile changed
                    ack_timeout = args.ack_timeout or profile.ack_timeout_s
                    print(f"  [Profile switched to {profile.name}; listening restarted]")
                continue

            wait_start = time.monotonic()
            while session.is_channel_busy and time.monotonic() - wait_start < 10.0:
                time.sleep(0.1)

            tid, chunks, waveform = session.prepare_send(line)
            ev_ack = threading.Event()
            ack_events[tid] = ev_ack

            attempt = 1
            delivered = False
            while True:
                dur = len(waveform) / profile.sample_rate
                print(
                    f"  [TX attempt {attempt}/{args.max_retries + 1}] "
                    f"{len(chunks)} chunk(s), {dur:.1f}s...",
                    flush=True,
                )
                _transmit(waveform, "message")
                print(f"  [Waiting ACK up to {ack_timeout:.0f}s...]", flush=True)
                if ev_ack.wait(timeout=ack_timeout) or session.is_delivered(tid):
                    delivered = True
                    break
                retry_wave = session.build_retry_waveform(tid)
                if retry_wave is None:
                    break
                attempt += 1
                backoff = random.uniform(1.0, 2.5)
                print(f"  [No ACK — retrying in {backoff:.1f}s...]", flush=True)
                time.sleep(backoff)
                waveform = retry_wave

            ack_events.pop(tid, None)
            print("  [✓ Delivered]" if delivered else "  [✗ Unconfirmed (no ACK)]", flush=True)
    except KeyboardInterrupt:
        pass
    finally:
        stop_event.set()
        if rx_thread is not None:
            rx_thread.join(timeout=2.0)
        print("\nChat stopped.")
    return 0


def _cmd_tui(args: argparse.Namespace) -> int:
    try:
        from .tui import TuiConfig, run_tui
    except ImportError as exc:
        raise AudioIOError(
            "TUI dependencies not installed. Run 'pip install -e \".[tui]\"'."
        ) from exc

    amplitude = _validate_amplitude(args.amplitude)
    config = TuiConfig(
        profile_name=args.profile,
        mode=args.mode,
        sender_name=args.name,
        passphrase=args.passphrase,
        input_device=_parse_device(args.input_device),
        output_device=_parse_device(args.output_device),
        save_dir=args.save_dir,
        no_save=args.no_save,
        amplitude=amplitude,
        max_retries=args.max_retries,
        ack_timeout=args.ack_timeout,
        sync_threshold=args.threshold,
    )
    run_tui(config)
    return 0


def build_parser() -> argparse.ArgumentParser:
    profile_choices = sorted(PROFILES)
    parser = argparse.ArgumentParser(
        prog="acoustic-modem",
        description="Offline laptop-to-laptop text & file acoustic communicator (Protocols v3 & v4)",
    )
    sub = parser.add_subparsers(dest="command", required=True)

    # devices
    sub.add_parser("devices", help="List available system audio input/output devices")

    # send
    p_send = sub.add_parser("send", help="Encode and transmit text or a file over speaker")
    p_send.add_argument("text", nargs="?", default=None, help="UTF-8 text to transmit")
    p_send.add_argument(
        "-f", "--file", default=None, help="Read text or binary file (<= 64 KB FSK / <= 32 MB OFDM)"
    )
    p_send.add_argument(
        "--binary",
        action="store_true",
        help="Send --file as a binary file transfer (preserves filename)",
    )
    p_send.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Repeat all chunks N times for noisy rooms (default: 1)",
    )
    p_send.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_PROFILE,
        help=f"Audio profile (default: {DEFAULT_PROFILE})",
    )
    p_send.add_argument("-p", "--passphrase", default=None, help="Optional encryption passphrase")
    p_send.add_argument("--device", default=None, help="Output audio device ID or name")
    p_send.add_argument(
        "--input-device", default=None, help="Input mic device ID or name (used with --arq)"
    )
    p_send.add_argument(
        "--amplitude",
        type=float,
        default=0.8,
        help="Peak output amplitude in (0.0, 1.0] (default: 0.8)",
    )
    p_send.add_argument(
        "--arq",
        action="store_true",
        help="Enable two-way superframe windowed ARQ (OFDM profiles)",
    )
    p_send.add_argument(
        "--arq-timeout",
        type=float,
        default=None,
        help="Seconds to wait for window ACK/NACK in --arq mode",
    )
    p_send.add_argument(
        "--max-bytes",
        type=int,
        default=None,
        help="Override profile maximum transfer size in bytes",
    )
    p_send.add_argument(
        "--transfer-id",
        default=None,
        help="Explicit 32-bit hex transfer ID (for manual resume on OFDM)",
    )
    p_send.add_argument(
        "--chunks",
        default=None,
        help="Comma-separated chunk ranges to send (e.g. '0,5-12,18' for manual resume)",
    )
    p_send.add_argument(
        "--yes",
        "-y",
        action="store_true",
        help="Skip confirmation prompt when estimated transfer duration > 30 min",
    )

    # listen
    p_listen = sub.add_parser("listen", help="Continuously listen on microphone and decode")
    p_listen.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_PROFILE,
        help=f"Audio profile (default: {DEFAULT_PROFILE})",
    )
    p_listen.add_argument("-p", "--passphrase", default=None, help="Optional decryption passphrase")
    p_listen.add_argument("--device", default=None, help="Input audio device ID or name")
    p_listen.add_argument(
        "--output-device", default=None, help="Output speaker device ID or name (used with --arq)"
    )
    p_listen.add_argument(
        "--amplitude",
        type=float,
        default=0.8,
        help="ACK/NACK TX amplitude in --arq mode (default: 0.8)",
    )
    p_listen.add_argument(
        "--arq",
        action="store_true",
        help="Enable automatic superframe window ACK/NACK replies (OFDM profiles)",
    )
    p_listen.add_argument(
        "--save-dir",
        default="./inbox",
        help="Directory for messages.jsonl, files/, and .transfers/ checkpoints (default: ./inbox)",
    )
    p_listen.add_argument(
        "--no-save",
        action="store_true",
        help="Disable saving decoded messages and checkpoints to disk",
    )
    p_listen.add_argument(
        "--threshold",
        type=float,
        default=0.16,
        help="Chirp sync correlation threshold (default: 0.16)",
    )

    # encode-wav
    p_ewav = sub.add_parser("encode-wav", help="Encode text or a file into a 16-bit PCM WAV file")
    p_ewav.add_argument("text", nargs="?", default=None, help="UTF-8 text to encode")
    p_ewav.add_argument(
        "-f", "--file", default=None, help="Read text or binary file (<= 64 KB FSK / <= 32 MB OFDM)"
    )
    p_ewav.add_argument(
        "--binary",
        action="store_true",
        help="Encode --file as a binary file transfer (preserves filename)",
    )
    p_ewav.add_argument(
        "--repeat",
        type=int,
        default=1,
        help="Repeat all chunks N times for noisy rooms (default: 1)",
    )
    p_ewav.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_PROFILE,
        help=f"Audio profile (default: {DEFAULT_PROFILE})",
    )
    p_ewav.add_argument("-p", "--passphrase", default=None, help="Optional encryption passphrase")
    p_ewav.add_argument("-o", "--output", default="message.wav", help="Output WAV file path")
    p_ewav.add_argument(
        "--amplitude",
        type=float,
        default=0.8,
        help="Peak output amplitude in (0.0, 1.0] (default: 0.8)",
    )
    p_ewav.add_argument(
        "--max-bytes", type=int, default=None, help="Override profile max transfer size in bytes"
    )
    p_ewav.add_argument(
        "--transfer-id", default=None, help="Explicit 32-bit hex transfer ID (OFDM resume)"
    )
    p_ewav.add_argument(
        "--chunks", default=None, help="Comma-separated chunk ranges to encode (e.g. '0,5-12')"
    )

    # decode-wav
    p_dwav = sub.add_parser("decode-wav", help="Decode a WAV file into text or a binary file")
    p_dwav.add_argument("wav", help="Input WAV file path")
    p_dwav.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_PROFILE,
        help=f"Audio profile (default: {DEFAULT_PROFILE})",
    )
    p_dwav.add_argument("-p", "--passphrase", default=None, help="Optional decryption passphrase")
    p_dwav.add_argument("-o", "--output", default=None, help="Optional output file path")
    p_dwav.add_argument(
        "--save-dir",
        default=None,
        help="Optional inbox directory (enables resumable v4 checkpoints and inbox saving)",
    )
    p_dwav.add_argument(
        "--threshold",
        type=float,
        default=0.16,
        help="Chirp sync correlation threshold (default: 0.16)",
    )

    # transfers (resumable v4 checkpoint manager)
    p_xfer = sub.add_parser(
        "transfers", help="Inspect, resume, or prune incomplete Protocol v4 checkpoints"
    )
    p_xfer.add_argument(
        "--save-dir",
        default="./inbox",
        help="Inbox directory containing .transfers/checkpoints.db (default: ./inbox)",
    )
    p_xfer.add_argument(
        "--prune",
        action="store_true",
        help="Delete stale incomplete transfers older than --older-than-days",
    )
    p_xfer.add_argument(
        "--older-than-days",
        type=float,
        default=7.0,
        help="Age threshold in days for --prune (default: 7.0)",
    )
    p_xfer.add_argument(
        "--delete",
        default=None,
        help="Delete a specific transfer checkpoint by hex ID",
    )

    # web
    p_web = sub.add_parser("web", help="Launch the local-network web application")
    p_web.add_argument(
        "--host",
        default="127.0.0.1",
        help="Bind address (use 0.0.0.0 for LAN access, default: 127.0.0.1)",
    )
    p_web.add_argument(
        "--port",
        type=int,
        default=8000,
        help="Port to listen on (default: 8000)",
    )
    p_web.add_argument(
        "--https",
        action="store_true",
        help="Serve HTTPS with an auto-generated self-signed cert (needed for LAN mic)",
    )
    p_web.add_argument(
        "--cert-dir",
        default="~/.acoustic_modem/certs",
        help="Directory for auto-generated TLS cert/key (default: ~/.acoustic_modem/certs)",
    )
    p_web.add_argument(
        "--save-dir",
        default="./inbox",
        help="Inbox directory shared with CLI (default: ./inbox)",
    )

    # chat
    p_chat = sub.add_parser(
        "chat", help="Interactive half-duplex two-way acoustic chat with ACK/NACK"
    )
    p_chat.add_argument("--name", default=None, help="Your chat nickname (default: hostname)")
    p_chat.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_PROFILE,
        help=f"Audio profile (default: {DEFAULT_PROFILE})",
    )
    p_chat.add_argument("-p", "--passphrase", default=None, help="Optional shared passphrase")
    p_chat.add_argument("--input-device", default=None, help="Microphone device ID or name")
    p_chat.add_argument("--output-device", default=None, help="Speaker device ID or name")
    p_chat.add_argument("--amplitude", type=float, default=0.8, help="TX amplitude (default: 0.8)")
    p_chat.add_argument("--max-retries", type=int, default=2, help="Max auto-retries (default: 2)")
    p_chat.add_argument(
        "--ack-timeout",
        type=float,
        default=None,
        help="Seconds to wait for ACK before retrying",
    )
    p_chat.add_argument("--save-dir", default="./inbox", help="Inbox directory (default: ./inbox)")
    p_chat.add_argument("--no-save", action="store_true", help="Disable saving chat messages")
    p_chat.add_argument("--threshold", type=float, default=0.16, help="Sync threshold (default: 0.16)")

    # tui
    p_tui = sub.add_parser(
        "tui", help="Launch interactive rich Terminal UI (TUI) dashboard"
    )
    p_tui.add_argument(
        "--mode",
        choices=["chat", "simplex"],
        default="chat",
        help="Initial operating mode: two-way chat or one-way simplex (default: chat)",
    )
    p_tui.add_argument("--name", default=None, help="Your chat nickname (default: hostname)")
    p_tui.add_argument(
        "--profile",
        choices=profile_choices,
        default=DEFAULT_PROFILE,
        help=f"Audio profile (default: {DEFAULT_PROFILE})",
    )
    p_tui.add_argument("-p", "--passphrase", default=None, help="Optional shared passphrase")
    p_tui.add_argument("--input-device", default=None, help="Microphone device ID or name")
    p_tui.add_argument("--output-device", default=None, help="Speaker device ID or name")
    p_tui.add_argument("--amplitude", type=float, default=0.8, help="TX amplitude (default: 0.8)")
    p_tui.add_argument("--max-retries", type=int, default=2, help="Max auto-retries in chat mode (default: 2)")
    p_tui.add_argument(
        "--ack-timeout",
        type=float,
        default=None,
        help="Seconds to wait for ACK before retrying in chat mode",
    )
    p_tui.add_argument("--save-dir", default="./inbox", help="Inbox directory (default: ./inbox)")
    p_tui.add_argument("--no-save", action="store_true", help="Disable loading/saving inbox messages")
    p_tui.add_argument("--threshold", type=float, default=0.16, help="Sync threshold (default: 0.16)")

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)

    try:
        if args.command == "devices":
            return _cmd_devices()
        if args.command == "send":
            return _cmd_send(args)
        if args.command == "listen":
            return _cmd_listen(args)
        if args.command == "encode-wav":
            return _cmd_encode_wav(args)
        if args.command == "decode-wav":
            return _cmd_decode_wav(args)
        if args.command == "transfers":
            return _cmd_transfers(args)
        if args.command == "web":
            return _cmd_web(args)
        if args.command == "chat":
            return _cmd_chat(args)
        if args.command == "tui":
            return _cmd_tui(args)
    except (
        ValueError,
        FileNotFoundError,
        AudioIOError,
        DSPError,
        FramingError,
        DecryptionError,
    ) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
