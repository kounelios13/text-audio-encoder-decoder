"""Cross-platform audio I/O (sounddevice + WAV) and continuous streaming receiver."""

from dataclasses import dataclass
import math
from pathlib import Path
import queue
import threading
from typing import Callable, Literal
import wave

import numpy as np
from scipy.signal import resample_poly, sosfilt

from .crypto import DecryptionError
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
from .profiles import AudioProfile

EventKind = Literal["sync", "header", "chunk", "message", "ack", "nack", "error"]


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
    header: FrameHeader | None = None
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


class StreamingReceiver:
    """Continuous, hardware-independent acoustic receiver state machine.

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
    ) -> None:
        self.profile = profile
        self.passphrase = passphrase
        self.sync_threshold = sync_threshold
        self.min_snr_db = min_snr_db

        fs = profile.sample_rate
        self._sos = design_bandpass(profile)
        self._zi = np.zeros((self._sos.shape[0], 2), dtype=np.float64)

        self._chirp_samples = int(round(profile.chirp_duration_s * fs))
        self._chirp_guard_samples = int(round(profile.chirp_guard_s * fs))
        self._slot_samples = int(round(profile.total_symbol_duration_s * fs))
        self._syms_per_byte = 8 // profile.bits_per_symbol
        self._header_samples = (
            HEADER_ENCODED_LEN * self._syms_per_byte * self._slot_samples
        )
        self._margin_samples = int(round(0.02 * fs))
        self._detect_hop = int(round(0.20 * fs))
        self._listen_overlap = self._chirp_samples + int(round(0.15 * fs))

        self._buf = np.empty(0, dtype=np.float32)
        self._samples_since_scan = 0
        self._state: Literal["LISTENING", "HEADER_WAIT", "BODY_WAIT"] = "LISTENING"
        self._current_sync: SyncResult | None = None
        self._current_header: FrameHeader | None = None
        self._body_start: int = 0
        self._assembler = TransferAssembler(profile, passphrase=passphrase)
        self.last_rms_dbfs: float = -120.0

    @property
    def state(self) -> str:
        return self._state

    def _reset_to_listening(self, advance_samples: int) -> None:
        if advance_samples > 0:
            self._buf = self._buf[advance_samples:]
        self._state = "LISTENING"
        self._current_sync = None
        self._current_header = None
        self._body_start = 0
        self._samples_since_scan = len(self._buf)

    def feed(self, chunk: np.ndarray) -> list[ReceiverEvent]:
        """Process the next chunk of raw mono float32 samples at profile.sample_rate."""
        raw = np.asarray(chunk, dtype=np.float64).ravel()
        if raw.size == 0:
            return []

        # Live RMS level in dBFS for CLI status meters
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
                    # Trim old audio while retaining enough overlap for boundary-straddling chirps
                    if len(self._buf) > self._listen_overlap:
                        self._buf = self._buf[-self._listen_overlap :]
                    break

                # Ensure the full chirp has arrived so a partial chirp entering the
                # trailing edge of the buffer (especially after digital silence)
                # cannot trigger prematurely ahead of the true global peak.
                edge_margin = self._chirp_samples
                if sync.chirp_start_sample + self._chirp_samples + edge_margin > len(self._buf):
                    break

                # Align buffer so chirp starts at index 0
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
                    # Advance past the failed chirp so we don't re-trigger on it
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
                assert self._current_header is not None
                body_samples = (
                    self._current_header.body_len
                    * self._syms_per_byte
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
        pad = np.zeros(int(round(0.25 * self.profile.sample_rate)), dtype=np.float32)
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
) -> None:
    """Continuously capture microphone audio and dispatch ReceiverEvents."""
    sd = _import_sounddevice()
    audio_queue: queue.Queue[np.ndarray] = queue.Queue()
    receiver = StreamingReceiver(
        profile=profile,
        passphrase=passphrase,
        sync_threshold=sync_threshold,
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
