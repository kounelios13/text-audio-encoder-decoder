"""Cross-platform audio I/O (sounddevice + WAV), streaming I/O, and continuous receiver."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Iterable, Iterator
from dataclasses import dataclass
import math
from pathlib import Path
import queue
import threading
import time
from typing import Callable, Literal
import wave

import numpy as np
from scipy.signal import resample_poly, sosfilt

from .checkpoints import CheckpointStore
from .crypto import DecryptionError, SessionCipher
from .dsp import (
    DSPError,
    SyncResult,
    _demodulate_bytes_with_pos,
    design_bandpass,
    detect_chirp,
)
from .framing import (
    HEADER_ENCODED_LEN,
    ChunkProgress,
    DecodedMessage,
    FrameHeader,
    FramingError,
    TransferAssembler,
    decode_chunk_body,
    decode_header,
    decode_nack_body,
)
from .framing_v4 import (
    PKT_DATA,
    PKT_MANIFEST,
    PKT_NACK_BITMAP,
    PacketHeaderV4,
    TransferManifest,
    decode_v4_data_chunk,
    decode_v4_header,
    decode_v4_manifest,
    decode_v4_nack_bitmap,
    decode_v4_raw_body,
)
from .ofdm import (
    OfdmFrameState,
    demodulate_ofdm_body,
    demodulate_ofdm_header,
    modulate_ofdm_raw_frame,
    ofdm_body_required_samples,
    ofdm_header_required_samples,
)
from .profiles import AudioProfile

EventKind = Literal[
    "sync",
    "header",
    "manifest",
    "chunk",
    "message",
    "ack",
    "nack",
    "burst_end",
    "error",
]


class AudioIOError(Exception):
    """Raised when audio hardware or WAV file I/O fails."""


@dataclass(frozen=True)
class AudioDevice:
    """Summary of an available system audio input/output device."""

    index: int
    name: str
    max_input_channels: int
    max_output_channels: int
    default_sample_rate: float
    is_default_input: bool
    is_default_output: bool


@dataclass(frozen=True)
class ReceiverEvent:
    """Event emitted by StreamingReceiver during continuous reception."""

    kind: EventKind
    sync: SyncResult | None = None
    header: FrameHeader | PacketHeaderV4 | None = None
    manifest: TransferManifest | None = None
    chunk: ChunkProgress | None = None
    message: DecodedMessage | None = None
    missing_chunks: tuple[int, ...] = ()
    error: str | None = None


def _import_sounddevice():
    """Import sounddevice lazily so offline WAV/DSP code works without PortAudio."""
    try:
        import sounddevice as sd
    except OSError as exc:
        raise AudioIOError(
            "PortAudio library not found. On Linux install it with "
            "'sudo apt install libportaudio2'. On Windows reinstall 'sounddevice'."
        ) from exc
    except ImportError as exc:
        raise AudioIOError(
            "sounddevice is not installed. Run 'pip install sounddevice'."
        ) from exc
    return sd


def list_audio_devices() -> list[AudioDevice]:
    """Return available system audio devices."""
    sd = _import_sounddevice()
    devices = sd.query_devices()
    default_in, default_out = sd.default.device

    result: list[AudioDevice] = []
    for idx, dev in enumerate(devices):
        result.append(
            AudioDevice(
                index=idx,
                name=str(dev["name"]),
                max_input_channels=int(dev["max_input_channels"]),
                max_output_channels=int(dev["max_output_channels"]),
                default_sample_rate=float(dev["default_samplerate"]),
                is_default_input=(idx == default_in),
                is_default_output=(idx == default_out),
            )
        )
    return result


def play_audio(
    samples: np.ndarray,
    sample_rate: int,
    device: int | str | None = None,
) -> None:
    """Play a mono float32 waveform over the selected speaker (blocking)."""
    sd = _import_sounddevice()
    arr = np.asarray(samples, dtype=np.float32)
    try:
        sd.play(arr, samplerate=sample_rate, device=device, blocking=True)
    except Exception as exc:
        raise AudioIOError(f"Audio playback failed: {exc}") from exc


def iter_modulate_v4(
    frames_iter: Iterable[tuple[int, bytes]],
    profile: AudioProfile,
    amplitude: float = 0.8,
) -> Iterator[tuple[int, np.ndarray]]:
    """Yield `(chunk_index, float32_waveform)` one OFDM frame at a time in O(1) RAM."""
    if profile.phy != "ofdm" or profile.ofdm is None:
        raise ValueError(f"iter_modulate_v4 requires an OFDM profile, got '{profile.name}'")

    fs = profile.sample_rate
    lead = np.zeros(int(round(max(profile.lead_silence_s, 0.02) * fs)), dtype=np.float32)
    gap = np.zeros(int(round(profile.ofdm.inter_frame_gap_s * fs)), dtype=np.float32)
    trail = np.zeros(int(round(max(profile.trail_silence_s, 0.02) * fs)), dtype=np.float32)

    first = True
    for chunk_idx, frame_bytes in frames_iter:
        wave_core = modulate_ofdm_raw_frame(
            frame_bytes, profile, amplitude=amplitude, include_lead_trail=False
        )
        if first:
            first = False
            chunk_wave = np.concatenate((lead, wave_core, gap))
        else:
            chunk_wave = np.concatenate((wave_core, gap))
        yield chunk_idx, chunk_wave

    if not first and trail.size > 0:
        yield -2, trail


def play_audio_stream(
    waveform_iter: Iterable[tuple[int, np.ndarray]],
    sample_rate: int,
    device: int | str | None = None,
    on_chunk_played: Callable[[int, int], None] | None = None,
    stop_event: threading.Event | None = None,
) -> int:
    """Stream `(chunk_index, float32_waveform)` buffers to a single OutputStream.

    Returns total samples written. Supports mid-transfer cancellation via `stop_event`.
    """
    sd = _import_sounddevice()
    total_samples = 0
    try:
        with sd.OutputStream(
            samplerate=sample_rate,
            channels=1,
            dtype="float32",
            device=device,
        ) as stream:
            for chunk_idx, buf in waveform_iter:
                if stop_event is not None and stop_event.is_set():
                    break
                arr = np.ascontiguousarray(buf, dtype=np.float32).reshape(-1, 1)
                if arr.shape[0] == 0:
                    continue
                stream.write(arr)
                total_samples += arr.shape[0]
                if on_chunk_played is not None:
                    on_chunk_played(chunk_idx, arr.shape[0])
    except Exception as exc:
        raise AudioIOError(f"Streaming audio playback failed: {exc}") from exc
    return total_samples


def write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> Path:
    """Write a float32 mono waveform to a 16-bit PCM WAV file."""
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    clipped = np.clip(np.asarray(samples, dtype=np.float64), -1.0, 1.0)
    pcm16 = np.round(clipped * 32767.0).astype("<i2")

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        wf.writeframes(pcm16.tobytes())

    return out_path


def write_wav_stream(
    path: str | Path,
    waveform_iter: Iterable[tuple[int, np.ndarray]],
    sample_rate: int,
    on_chunk_written: Callable[[int, int], None] | None = None,
) -> tuple[Path, int]:
    """Stream float32 waveform chunks directly into a 16-bit PCM WAV file in O(1) RAM.

    Returns `(out_path, total_samples)`.
    """
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    total_samples = 0

    with wave.open(str(out_path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sample_rate)
        for chunk_idx, buf in waveform_iter:
            arr = np.asarray(buf, dtype=np.float64)
            if arr.size == 0:
                continue
            clipped = np.clip(arr, -1.0, 1.0)
            pcm16 = np.round(clipped * 32767.0).astype("<i2")
            wf.writeframes(pcm16.tobytes())
            total_samples += arr.size
            if on_chunk_written is not None:
                on_chunk_written(chunk_idx, arr.size)

    return out_path, total_samples


def read_wav(
    path: str | Path,
    target_sample_rate: int | None = None,
) -> tuple[np.ndarray, int]:
    """Read a 16-bit PCM WAV file as mono float32 in [-1.0, 1.0].

    Multi-channel WAV files are automatically downmixed to mono. If
    `target_sample_rate` is specified and differs from the file's sample rate,
    the signal is resampled using polyphase filtering.
    """
    in_path = Path(path)
    if not in_path.exists():
        raise AudioIOError(f"WAV file not found: {in_path}")

    try:
        with wave.open(str(in_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            frame_count = wf.getnframes()
            if sample_width != 2:
                raise AudioIOError(
                    f"Only 16-bit PCM WAV is supported (got {sample_width * 8}-bit)"
                )
            raw = wf.readframes(frame_count)
    except wave.Error as exc:
        raise AudioIOError(f"Invalid WAV file '{in_path}': {exc}") from exc

    pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
    if channels > 1:
        pcm = pcm.reshape(-1, channels).mean(axis=1)

    if target_sample_rate is not None and target_sample_rate != sample_rate:
        g = math.gcd(target_sample_rate, sample_rate)
        up = target_sample_rate // g
        down = sample_rate // g
        pcm = resample_poly(pcm, up, down)
        sample_rate = target_sample_rate

    return pcm.astype(np.float32), sample_rate


def decode_wav_stream(
    path: str | Path,
    profile: AudioProfile,
    passphrase: str | None = None,
    *,
    checkpoint_store: CheckpointStore | None = None,
    output_files_dir: str | Path | None = None,
    on_event: Callable[[ReceiverEvent], None] | None = None,
    sync_threshold: float = 0.16,
    block_duration_s: float = 2.0,
) -> tuple[DecodedMessage, SyncResult]:
    """Stream-decode a WAV file of arbitrary size in O(1) RAM via `StreamingReceiver`."""
    in_path = Path(path)
    if not in_path.exists():
        raise AudioIOError(f"WAV file not found: {in_path}")

    receiver = StreamingReceiver(
        profile=profile,
        passphrase=passphrase,
        sync_threshold=sync_threshold,
        checkpoint_store=checkpoint_store,
        output_files_dir=output_files_dir,
    )

    first_sync: SyncResult | None = None
    decoded_msg: DecodedMessage | None = None
    last_exc: Exception | None = None

    def _consume(events: list[ReceiverEvent]) -> None:
        nonlocal first_sync, decoded_msg, last_exc
        for ev in events:
            if ev.kind == "sync" and ev.sync is not None and first_sync is None:
                first_sync = ev.sync
            if ev.kind == "message" and ev.message is not None and decoded_msg is None:
                decoded_msg = ev.message
                if ev.sync is not None and first_sync is None:
                    first_sync = ev.sync
            if ev.kind == "error" and ev.error:
                if "passphrase" in ev.error.lower() or "decryption" in ev.error.lower():
                    last_exc = DecryptionError(ev.error)
                else:
                    last_exc = FramingError(ev.error)
            if on_event is not None:
                on_event(ev)

    try:
        with wave.open(str(in_path), "rb") as wf:
            channels = wf.getnchannels()
            sample_width = wf.getsampwidth()
            sample_rate = wf.getframerate()
            if sample_width != 2:
                raise AudioIOError(
                    f"Only 16-bit PCM WAV is supported (got {sample_width * 8}-bit)"
                )

            frames_per_block = max(1024, int(round(block_duration_s * sample_rate)))
            need_resample = sample_rate != profile.sample_rate
            if need_resample:
                g = math.gcd(profile.sample_rate, sample_rate)
                up = profile.sample_rate // g
                down = sample_rate // g

            while True:
                raw = wf.readframes(frames_per_block)
                if not raw:
                    break
                pcm = np.frombuffer(raw, dtype="<i2").astype(np.float64) / 32768.0
                if channels > 1:
                    pcm = pcm.reshape(-1, channels).mean(axis=1)
                if need_resample and pcm.size > 0:
                    pcm = resample_poly(pcm, up, down)
                _consume(receiver.feed(pcm.astype(np.float32)))
                if decoded_msg is not None:
                    break
    except wave.Error as exc:
        raise AudioIOError(f"Invalid WAV file '{in_path}': {exc}") from exc

    if decoded_msg is None:
        _consume(receiver.flush())

    if decoded_msg is not None and first_sync is not None:
        return decoded_msg, first_sync
    if first_sync is None:
        raise DSPError("Synchronization chirp not detected")
    if last_exc is not None:
        raise last_exc
    raise DSPError("Incomplete multi-chunk transfer in WAV file")


class StreamingReceiver:
    """Continuous, hardware-independent acoustic receiver state machine.

    Supports both FSK/MFSK (Protocol v3) and OFDM (Protocol v4) profiles.
    Feed arbitrary-length float32 mono chunks via `feed(chunk)` and process the
    returned list of `ReceiverEvent`s. Maintains persistent causal Butterworth
    SOS filter state across chunk boundaries.
    """

    def __init__(
        self,
        profile: AudioProfile,
        passphrase: str | None = None,
        sync_threshold: float = 0.16,
        min_snr_db: float = 11.0,
        checkpoint_store: CheckpointStore | None = None,
        output_files_dir: str | Path | None = None,
    ) -> None:
        self.profile = profile
        self.passphrase = passphrase
        self.sync_threshold = sync_threshold
        self.min_snr_db = min_snr_db
        self._output_files_dir = Path(output_files_dir) if output_files_dir else None

        fs = profile.sample_rate
        self._sos = design_bandpass(profile)
        self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

        self._chirp_samples = int(round(profile.chirp_duration_s * fs))
        self._chirp_guard_samples = int(round(profile.chirp_guard_s * fs))
        self._slot_samples = int(round(profile.total_symbol_duration_s * fs))
        self._header_samples = (
            ofdm_header_required_samples(profile)
            if profile.phy == "ofdm"
            else profile.symbols_for_bytes(HEADER_ENCODED_LEN) * self._slot_samples
        )
        self._margin_samples = int(round(0.02 * fs))
        self._detect_hop = int(
            round((0.08 if profile.phy == "ofdm" else 0.20) * fs)
        )
        self._listen_overlap = self._chirp_samples + int(round(0.15 * fs))

        self._buf = np.empty(0, dtype=np.float32)
        self._samples_since_scan = 0
        self._state: Literal["LISTENING", "HEADER_WAIT", "BODY_WAIT"] = "LISTENING"
        self._current_sync: SyncResult | None = None
        self._current_header: FrameHeader | PacketHeaderV4 | None = None
        self._body_start: int = 0
        self._ofdm_frame_state: OfdmFrameState | None = None

        # Protocol v3 (FSK / MFSK) assembler
        self._assembler = TransferAssembler(profile, passphrase=passphrase)

        # Protocol v4 (OFDM) checkpoint & session state
        self._owns_checkpoint_store = False
        if profile.phy == "ofdm":
            if checkpoint_store is not None:
                self._checkpoints: CheckpointStore | None = checkpoint_store
            else:
                self._checkpoints = CheckpointStore(":memory:")
                self._owns_checkpoint_store = True
        else:
            self._checkpoints = checkpoint_store

        self._v4_ciphers: dict[int, SessionCipher] = {}
        self._v4_completed: OrderedDict[int, None] = OrderedDict()
        # tid -> (start_monotonic, initial_received_chunks, resumed_flag)
        self._v4_timing: dict[int, tuple[float, int, bool]] = {}
        self.last_rms_dbfs: float = -120.0

    @property
    def state(self) -> str:
        return self._state

    @property
    def checkpoint_store(self) -> CheckpointStore | None:
        return self._checkpoints

    def _reset_to_listening(self, advance_samples: int) -> None:
        if advance_samples > 0:
            self._buf = self._buf[advance_samples:]
        self._state = "LISTENING"
        self._current_sync = None
        self._current_header = None
        self._body_start = 0
        self._ofdm_frame_state = None
        self._samples_since_scan = len(self._buf)

    def _get_or_restore_v4_cipher(self, transfer_id: int) -> SessionCipher | None:
        cipher = self._v4_ciphers.get(transfer_id)
        if cipher is not None:
            return cipher
        if self._checkpoints is None or not self.passphrase:
            return None
        cp = self._checkpoints.get_transfer(transfer_id)
        if cp is not None and cp.manifest_received and cp.salt:
            cipher = SessionCipher.from_salt(self.passphrase, cp.salt)
            self._v4_ciphers[transfer_id] = cipher
            return cipher
        return None

    def _build_v4_chunk_progress(
        self,
        header: PacketHeaderV4,
        received_count: int,
        body_errors: int,
        duplicate: bool,
    ) -> ChunkProgress:
        tid = header.transfer_id
        now = time.monotonic()
        cp = self._checkpoints.get_transfer(tid) if self._checkpoints is not None else None
        chunk_sz = (
            cp.raw_chunk_size
            if cp is not None and cp.raw_chunk_size > 0
            else self.profile.chunk_payload_bytes
        )
        total_bytes = (
            cp.file_size
            if cp is not None and cp.file_size > 0
            else header.total_chunks * chunk_sz
        )
        bytes_received = min(total_bytes, received_count * chunk_sz)

        timing = self._v4_timing.get(tid)
        if timing is None:
            resumed = received_count > 1
            start_chunks = max(0, received_count - 1)
            self._v4_timing[tid] = (now, start_chunks, resumed)
            throughput_bps = 0.0
            eta_s: float | None = None
        else:
            start_ts, start_chunks, resumed = timing
            elapsed = max(1e-3, now - start_ts)
            session_chunks = max(0, received_count - start_chunks)
            if session_chunks > 0 and elapsed >= 0.05:
                throughput_bps = (session_chunks * chunk_sz) / elapsed
                remaining_bytes = max(0, total_bytes - bytes_received)
                eta_s = remaining_bytes / throughput_bps if throughput_bps > 1e-6 else None
            else:
                throughput_bps = 0.0
                eta_s = None

        return ChunkProgress(
            transfer_id=tid,
            chunk_index=header.seq_index,
            total_chunks=header.total_chunks,
            received_count=received_count,
            header_errors_corrected=header.header_errors_corrected,
            body_errors_corrected=body_errors,
            duplicate=duplicate,
            bytes_received=bytes_received,
            total_bytes=total_bytes,
            throughput_bps=throughput_bps,
            eta_seconds=eta_s,
            resumed=resumed,
            filename=cp.filename if cp is not None else None,
        )

    def _feed_ofdm_step(self, events: list[ReceiverEvent]) -> bool:
        """Advance one step of the OFDM / Protocol v4 state machine. Return True to keep looping."""
        assert self.profile.ofdm is not None
        assert self._checkpoints is not None
        n_cp = self.profile.ofdm.cp_samples

        if self._state == "LISTENING":
            min_scan_len = self._chirp_samples + int(round(0.03 * self.profile.sample_rate))
            if len(self._buf) < min_scan_len or self._samples_since_scan < self._detect_hop:
                return False

            self._samples_since_scan = 0
            sync = detect_chirp(
                self._buf,
                self.profile,
                threshold=self.sync_threshold,
                min_snr_db=self.min_snr_db,
                find_first=True,
            )
            if sync is None:
                if len(self._buf) > self._listen_overlap:
                    self._buf = self._buf[-self._listen_overlap :]
                return False

            edge_margin = self._chirp_samples
            if sync.chirp_start_sample + self._chirp_samples + edge_margin > len(self._buf):
                return False

            shift = sync.chirp_start_sample
            self._buf = self._buf[shift:]
            aligned_sync = SyncResult(
                chirp_start_sample=0,
                data_start_sample=sync.data_start_sample - shift,
                correlation_score=sync.correlation_score,
                snr_db=sync.snr_db,
            )
            self._current_sync = aligned_sync
            self._state = "HEADER_WAIT"
            events.append(ReceiverEvent(kind="sync", sync=aligned_sync))
            return True

        if self._state == "HEADER_WAIT":
            assert self._current_sync is not None
            data_start = self._current_sync.data_start_sample
            needed = data_start + self._header_samples
            if len(self._buf) < needed:
                return False

            try:
                header_bytes, frame_state = demodulate_ofdm_header(
                    self._buf, data_start, self.profile
                )
                header = decode_v4_header(header_bytes)
            except (DSPError, FramingError) as exc:
                events.append(
                    ReceiverEvent(
                        kind="error",
                        sync=self._current_sync,
                        error=f"v4 Header decode failed: {exc}",
                    )
                )
                self._reset_to_listening(self._chirp_samples)
                return True

            if header.is_ack and header.body_len == 0:
                events.append(
                    ReceiverEvent(kind="ack", sync=self._current_sync, header=header)
                )
                adv = max(self._chirp_samples, frame_state.pos_int - n_cp)
                self._reset_to_listening(min(len(self._buf), adv))
                return True

            if header.is_burst_end and header.body_len == 0:
                events.append(
                    ReceiverEvent(kind="burst_end", sync=self._current_sync, header=header)
                )
                adv = max(self._chirp_samples, frame_state.pos_int - n_cp)
                self._reset_to_listening(min(len(self._buf), adv))
                return True

            self._current_header = header
            self._ofdm_frame_state = frame_state
            self._state = "BODY_WAIT"
            events.append(
                ReceiverEvent(kind="header", sync=self._current_sync, header=header)
            )
            return True

        # BODY_WAIT (OFDM)
        assert self._current_sync is not None
        assert isinstance(self._current_header, PacketHeaderV4)
        assert self._ofdm_frame_state is not None
        header = self._current_header

        needed = ofdm_body_required_samples(
            self._ofdm_frame_state, header.body_len, self.profile
        )
        if len(self._buf) < needed:
            return False

        advance_pos = max(self._chirp_samples, needed - n_cp)
        try:
            body_bytes, end_pos = demodulate_ofdm_body(
                self._buf, self._ofdm_frame_state, header.body_len, self.profile
            )
            advance_pos = max(self._chirp_samples, end_pos - n_cp)

            if header.packet_type == PKT_NACK_BITMAP:
                missing = decode_v4_nack_bitmap(body_bytes, header, self.profile)
                events.append(
                    ReceiverEvent(
                        kind="nack",
                        sync=self._current_sync,
                        header=header,
                        missing_chunks=tuple(missing),
                    )
                )
                self._reset_to_listening(min(len(self._buf), advance_pos))
                return True

            if header.packet_type == PKT_MANIFEST:
                manifest, cipher, b_errs = decode_v4_manifest(
                    body_bytes, header, self.profile, passphrase=self.passphrase
                )
                if manifest.transfer_id not in self._v4_completed:
                    if cipher is not None:
                        self._v4_ciphers[manifest.transfer_id] = cipher
                    self._checkpoints.record_manifest(
                        manifest,
                        self.profile.name,
                        header_errors=header.header_errors_corrected,
                        body_errors=b_errs,
                    )
                    if cipher is not None:
                        self._checkpoints.decrypt_pending_chunks(
                            manifest.transfer_id, cipher
                        )
                    events.append(
                        ReceiverEvent(
                            kind="manifest",
                            sync=self._current_sync,
                            header=header,
                            manifest=manifest,
                        )
                    )
                    if self._checkpoints.is_complete(manifest.transfer_id):
                        fin = self._checkpoints.finalize_transfer(
                            manifest.transfer_id,
                            output_files_dir=self._output_files_dir,
                        )
                        self._mark_v4_completed(manifest.transfer_id)
                        events.append(
                            ReceiverEvent(
                                kind="message",
                                sync=self._current_sync,
                                header=header,
                                manifest=manifest,
                                message=fin.message,
                            )
                        )
                self._reset_to_listening(min(len(self._buf), advance_pos))
                return True

            if header.packet_type == PKT_DATA:
                tid = header.transfer_id
                if tid in self._v4_completed:
                    prog = ChunkProgress(
                        transfer_id=tid,
                        chunk_index=header.seq_index,
                        total_chunks=header.total_chunks,
                        received_count=header.total_chunks,
                        header_errors_corrected=header.header_errors_corrected,
                        body_errors_corrected=0,
                        duplicate=True,
                    )
                    events.append(
                        ReceiverEvent(
                            kind="chunk",
                            sync=self._current_sync,
                            header=header,
                            chunk=prog,
                        )
                    )
                    self._reset_to_listening(min(len(self._buf), advance_pos))
                    return True

                cipher = self._get_or_restore_v4_cipher(tid) if header.is_encrypted else None
                if header.is_encrypted and cipher is None:
                    # Out-of-order encrypted chunk before Manifest arrived: RS-decode and buffer raw
                    raw_ct, b_errs = decode_v4_raw_body(body_bytes, header, self.profile)
                    dup, verified_cnt = self._checkpoints.record_chunk(
                        tid,
                        header.seq_index,
                        header.total_chunks,
                        header.flags,
                        raw_ct,
                        is_encrypted_raw=True,
                        profile_name=self.profile.name,
                        header_errors=header.header_errors_corrected,
                        body_errors=b_errs,
                    )
                    prog = self._build_v4_chunk_progress(header, verified_cnt, b_errs, dup)
                    events.append(
                        ReceiverEvent(
                            kind="chunk",
                            sync=self._current_sync,
                            header=header,
                            chunk=prog,
                        )
                    )
                else:
                    verified_payload, b_errs = decode_v4_data_chunk(
                        body_bytes, header, self.profile, cipher=cipher
                    )
                    dup, verified_cnt = self._checkpoints.record_chunk(
                        tid,
                        header.seq_index,
                        header.total_chunks,
                        header.flags,
                        verified_payload,
                        is_encrypted_raw=False,
                        profile_name=self.profile.name,
                        header_errors=header.header_errors_corrected,
                        body_errors=b_errs,
                    )
                    prog = self._build_v4_chunk_progress(header, verified_cnt, b_errs, dup)
                    events.append(
                        ReceiverEvent(
                            kind="chunk",
                            sync=self._current_sync,
                            header=header,
                            chunk=prog,
                        )
                    )
                    if self._checkpoints.is_complete(tid):
                        fin = self._checkpoints.finalize_transfer(
                            tid, output_files_dir=self._output_files_dir
                        )
                        self._mark_v4_completed(tid)
                        events.append(
                            ReceiverEvent(
                                kind="message",
                                sync=self._current_sync,
                                header=header,
                                chunk=prog,
                                message=fin.message,
                            )
                        )
        except (DSPError, FramingError, DecryptionError) as exc:
            events.append(
                ReceiverEvent(
                    kind="error",
                    sync=self._current_sync,
                    header=header,
                    error=str(exc),
                )
            )

        self._reset_to_listening(min(len(self._buf), advance_pos))
        return True

    def _mark_v4_completed(self, transfer_id: int) -> None:
        self._v4_completed[transfer_id] = None
        self._v4_ciphers.pop(transfer_id, None)
        self._v4_timing.pop(transfer_id, None)
        while len(self._v4_completed) > 64:
            self._v4_completed.popitem(last=False)

    def feed(self, chunk: np.ndarray) -> list[ReceiverEvent]:
        """Process the next chunk of raw mono float32 samples at profile.sample_rate."""
        raw = np.asarray(chunk, dtype=np.float64).ravel()
        if raw.size == 0:
            return []

        # Live RMS level in dBFS for CLI/TUI/Web status meters
        rms = float(np.sqrt(np.mean(raw * raw)))
        self.last_rms_dbfs = 20.0 * math.log10(max(rms, 1e-6))

        # Causal continuous bandpass filtering (preserves state across chunks)
        filtered, self._zi = sosfilt(self._sos, raw, zi=self._zi)
        filtered_f32 = filtered.astype(np.float32)

        if self._buf.size == 0:
            self._buf = filtered_f32
        else:
            self._buf = np.concatenate((self._buf, filtered_f32))
        self._samples_since_scan += raw.size

        events: list[ReceiverEvent] = []
        if self.profile.phy == "ofdm":
            while self._feed_ofdm_step(events):
                pass
            return events

        # Protocol v3 (FSK / MFSK) state machine — unchanged
        while True:
            if self._state == "LISTENING":
                min_scan_len = self._chirp_samples + int(round(0.05 * self.profile.sample_rate))
                if len(self._buf) < min_scan_len or self._samples_since_scan < self._detect_hop:
                    break

                self._samples_since_scan = 0
                sync = detect_chirp(
                    self._buf,
                    self.profile,
                    threshold=self.sync_threshold,
                    min_snr_db=self.min_snr_db,
                )
                if sync is None:
                    if len(self._buf) > self._listen_overlap:
                        self._buf = self._buf[-self._listen_overlap :]
                    break

                edge_margin = self._chirp_samples
                if sync.chirp_start_sample + self._chirp_samples + edge_margin > len(self._buf):
                    break

                shift = sync.chirp_start_sample
                self._buf = self._buf[shift:]
                aligned_sync = SyncResult(
                    chirp_start_sample=0,
                    data_start_sample=sync.data_start_sample - shift,
                    correlation_score=sync.correlation_score,
                    snr_db=sync.snr_db,
                )
                self._current_sync = aligned_sync
                self._state = "HEADER_WAIT"
                events.append(ReceiverEvent(kind="sync", sync=aligned_sync))

            elif self._state == "HEADER_WAIT":
                assert self._current_sync is not None
                data_start = self._current_sync.data_start_sample
                needed = data_start + self._header_samples + self._margin_samples
                if len(self._buf) < needed:
                    break

                try:
                    header_bytes, body_start = _demodulate_bytes_with_pos(
                        self._buf, data_start, HEADER_ENCODED_LEN, self.profile
                    )
                    header = decode_header(header_bytes)
                except (DSPError, FramingError) as exc:
                    events.append(
                        ReceiverEvent(
                            kind="error",
                            sync=self._current_sync,
                            error=f"Header decode failed: {exc}",
                        )
                    )
                    self._reset_to_listening(self._chirp_samples)
                    continue

                if header.is_ack and header.body_len == 0:
                    events.append(
                        ReceiverEvent(
                            kind="ack",
                            sync=self._current_sync,
                            header=header,
                        )
                    )
                    self._reset_to_listening(min(len(self._buf), body_start))
                    continue

                self._current_header = header
                self._body_start = body_start
                self._state = "BODY_WAIT"
                events.append(
                    ReceiverEvent(
                        kind="header",
                        sync=self._current_sync,
                        header=header,
                    )
                )

            elif self._state == "BODY_WAIT":
                assert self._current_sync is not None
                assert isinstance(self._current_header, FrameHeader)
                body_samples = (
                    self.profile.symbols_for_bytes(self._current_header.body_len)
                    * self._slot_samples
                )
                needed = self._body_start + body_samples + self._margin_samples
                if len(self._buf) < needed:
                    break

                body_end = self._body_start + body_samples
                try:
                    body_bytes, tracked_end = _demodulate_bytes_with_pos(
                        self._buf,
                        self._body_start,
                        self._current_header.body_len,
                        self.profile,
                    )
                    body_end = tracked_end
                    if self._current_header.is_nack:
                        missing = decode_nack_body(
                            body_bytes, self._current_header, self.profile
                        )
                        events.append(
                            ReceiverEvent(
                                kind="nack",
                                sync=self._current_sync,
                                header=self._current_header,
                                missing_chunks=tuple(missing),
                            )
                        )
                        self._reset_to_listening(min(len(self._buf), body_end))
                        continue

                    chunk_plain, body_errors = decode_chunk_body(
                        body_bytes, self._current_header, self.profile
                    )
                    progress, msg = self._assembler.add_chunk(
                        self._current_header,
                        chunk_plain,
                        body_errors_corrected=body_errors,
                    )
                except (DSPError, FramingError, DecryptionError) as exc:
                    events.append(
                        ReceiverEvent(
                            kind="error",
                            sync=self._current_sync,
                            header=self._current_header,
                            error=str(exc),
                        )
                    )
                    self._reset_to_listening(min(len(self._buf), body_end))
                    continue

                if self._current_header.total_chunks > 1:
                    events.append(
                        ReceiverEvent(
                            kind="chunk",
                            sync=self._current_sync,
                            header=self._current_header,
                            chunk=progress,
                        )
                    )

                if msg is not None:
                    events.append(
                        ReceiverEvent(
                            kind="message",
                            sync=self._current_sync,
                            header=self._current_header,
                            chunk=progress,
                            message=msg,
                        )
                    )
                self._reset_to_listening(min(len(self._buf), body_end))

        return events

    def flush(self) -> list[ReceiverEvent]:
        """Feed trailing silence to complete any pending frame at end-of-stream."""
        pad_s = 0.35 if self.profile.phy == "ofdm" else 0.25
        pad = np.zeros(int(round(pad_s * self.profile.sample_rate)), dtype=np.float32)
        return self.feed(pad)


def listen_microphone(
    profile: AudioProfile,
    on_event: Callable[[ReceiverEvent], None],
    passphrase: str | None = None,
    device: int | str | None = None,
    stop_event: threading.Event | None = None,
    on_level: Callable[[float], None] | None = None,
    blocksize: int = 0,
    sync_threshold: float = 0.16,
    warmup_s: float = 0.25,
    tx_mute_event: threading.Event | None = None,
    checkpoint_store: CheckpointStore | None = None,
    output_files_dir: str | Path | None = None,
) -> None:
    """Continuously capture microphone audio and dispatch ReceiverEvents."""
    sd = _import_sounddevice()
    audio_queue: queue.Queue[np.ndarray] = queue.Queue()
    receiver = StreamingReceiver(
        profile=profile,
        passphrase=passphrase,
        sync_threshold=sync_threshold,
        checkpoint_store=checkpoint_store,
        output_files_dir=output_files_dir,
    )
    warmup_remaining = int(round(warmup_s * profile.sample_rate))

    def _callback(indata, frames, time_info, status):  # noqa: ARG001
        if tx_mute_event is not None and tx_mute_event.is_set():
            return
        audio_queue.put(indata[:, 0].copy())

    try:
        with sd.InputStream(
            samplerate=profile.sample_rate,
            channels=1,
            dtype="float32",
            device=device,
            blocksize=blocksize,
            latency="high",
            callback=_callback,
        ):
            while stop_event is None or not stop_event.is_set():
                try:
                    chunk = audio_queue.get(timeout=0.1)
                except queue.Empty:
                    continue
                if warmup_remaining > 0:
                    if len(chunk) <= warmup_remaining:
                        warmup_remaining -= len(chunk)
                        continue
                    chunk = chunk[warmup_remaining:]
                    warmup_remaining = 0
                events = receiver.feed(chunk)
                if on_level is not None:
                    on_level(receiver.last_rms_dbfs)
                for event in events:
                    on_event(event)
    except KeyboardInterrupt:
        return
    except Exception as exc:
        raise AudioIOError(f"Microphone capture failed: {exc}") from exc
