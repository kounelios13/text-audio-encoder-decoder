# ADR-0004: Hardware-Independent `StreamingReceiver`, `sounddevice` I/O & Dual-Format `MessageStore`

- **Status:** Accepted
- **Date:** 2026-11-22 (Phase 3)

## Context

Connecting the DSP engine to live microphones and speakers across Linux and Windows 10/11 introduces OS audio driver differences (PortAudio, PipeWire, PulseAudio, WASAPI), non-deterministic callback chunk sizes, and the need to test continuous reception thoroughly in CI without physical audio hardware. Additionally, decoded messages and files must be persisted reliably and shared across CLI, TUI, and Web App sessions.

## Decision

1. **Hardware-independent `StreamingReceiver` state machine (`src/acoustic_modem/audio_io.py`):**
   - Separate all streaming reception logic from audio hardware into a pure-Python class accepting arbitrary-length `float32` chunks via `feed(chunk) -> list[ReceiverEvent]` and `flush()`.
   - Maintain a 3-state machine (`LISTENING -> HEADER_WAIT -> BODY_WAIT`) with persistent causal Butterworth SOS filter state (`self._zi`) across chunk boundaries, rolling chirp overlap buffers, and an edge-margin guard (added in commit `ca71b1c` after real-air testing) so a partial chirp entering the trailing edge of a buffer cannot trigger prematurely ahead of the true global peak.
   - Emit typed `ReceiverEvent` records (`sync`, `header`, `chunk`, `message`, `ack`, `nack`, `error`) and track `last_rms_dbfs` for live meters.
2. **Lazy-imported `sounddevice` + WAV fallback:**
   - Use `sounddevice` (PortAudio bundled on Windows; `libportaudio2` on Linux) with a non-blocking `InputStream` callback feeding a thread-safe `queue.Queue`.
   - Import `sounddevice` lazily (`_import_sounddevice()`) so offline WAV/DSP/Web/test environments work even if PortAudio is not installed.
   - Provide `read_wav` / `write_wav` with automatic stereo-to-mono downmixing and polyphase resampling (`scipy.signal.resample_poly`).
3. **Append-only dual-format `MessageStore` (`src/acoustic_modem/storage.py`):**
   - Persist every decoded item to both `messages.jsonl` (machine-readable structured records with full diagnostics: UTC timestamp, profile, SNR, FEC counts, SHA-256, chunk count) and `messages.txt` (human-readable log), plus raw binary files under `files/<timestamp>_<sanitized_name>`.

## Alternatives Considered

- **PyAudio instead of `sounddevice`:** Harder to install on Windows/modern Python versions and lacks native NumPy array callbacks.
- **SQLite database for inbox storage:** Adds schema migration overhead and makes quick inspection/export harder; append-only `JSONL` + `TXT` + `files/` is transparent, crash-safe, and trivially shared by CLI, TUI, and Web App.
- **Tightly coupling DSP into the microphone callback thread:** Risks audio buffer overruns under heavy FFT/RS work and makes unit testing impossible without hardware.

## Consequences

- **Positive:** `StreamingReceiver` is reused verbatim across `acoustic-modem listen`, `acoustic-modem chat`, `acoustic-modem tui`, and WebSocket `/ws/listen` & `/ws/chat`, and is 100% unit-tested in `tests/test_audio_and_storage.py`.
- **Positive:** Offline WAV tools and CI tests run cleanly on headless Linux containers without PortAudio.
- **Negative:** `MessageStore.load_all()` reads the entire `messages.jsonl` file linearly; suitable for personal/session inbox sizes (hundreds to thousands of records), though very large histories would eventually benefit from pagination or indexing.

## References

- [src/acoustic_modem/audio_io.py](../../src/acoustic_modem/audio_io.py)
- [src/acoustic_modem/storage.py](../../src/acoustic_modem/storage.py)
- [tests/test_audio_and_storage.py](../../tests/test_audio_and_storage.py)
- [phase3.md](../../phase3.md), commit `ca71b1c`
