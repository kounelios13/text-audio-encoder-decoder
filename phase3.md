# Acoustic Modem v2 — Phase 3 Blueprint (Cross-Platform Audio I/O, Streaming Receiver & Storage)

> **Prerequisites:** Phase 1 & Phase 2 complete (`profiles.py`, `crypto.py`, `framing.py`, `dsp.py`, 38/38 tests passing).  
> **Goal of Phase 3:** Connect the DSP engine to real-time microphone/speaker I/O (`sounddevice`), add WAV file read/write fallback, build a continuous streaming receiver state machine, and persist decoded messages to disk—working cleanly on both **Linux** and **Windows 10/11**.

---

## 1. Deliverables

1. `src/acoustic_modem/audio_io.py` — Cross-platform device discovery, speaker playback, WAV file read/write, and continuous streaming receiver (`StreamingReceiver` + `listen_microphone`).
2. `src/acoustic_modem/storage.py` — Auto-save decoded messages with metadata to `messages.jsonl` and human-readable `messages.txt`.
3. `src/acoustic_modem/__init__.py` — Export Phase 3 public APIs.
4. `tests/test_audio_and_storage.py` — Unit tests for WAV round-trip, streaming receiver state machine (fed chunk-by-chunk with random silence/noise + back-to-back messages), and inbox storage persistence (no physical mic/speaker required).

---

## 2. `src/acoustic_modem/audio_io.py` Specification

### 2.1 Audio Device Discovery & Playback
- `AudioDevice` frozen dataclass: `index: int`, `name: str`, `max_input_channels: int`, `max_output_channels: int`, `default_sample_rate: float`, `is_default_input: bool`, `is_default_output: bool`.
- `list_audio_devices() -> list[AudioDevice]`: Wraps `sounddevice.query_devices()` cleanly (gracefully raises a helpful `AudioIOError` if PortAudio is missing on Linux, instructing `sudo apt install libportaudio2`).
- `play_audio(samples: np.ndarray, sample_rate: int, device: int | str | None = None) -> None`: Plays float32 mono waveform via `sounddevice.play(..., blocking=True)`.

### 2.2 WAV File Fallback (Testing & Offline Exchange)
- `write_wav(path: str | Path, samples: np.ndarray, sample_rate: int) -> Path`: Clips float32 to `[-1.0, 1.0]`, converts to 16-bit signed PCM, writes mono WAV via stdlib `wave`.
- `read_wav(path: str | Path, target_sample_rate: int | None = None) -> tuple[np.ndarray, int]`: Reads 16-bit PCM WAV (auto-downmixing stereo to mono), converts to float32 in `[-1.0, 1.0]`, and optionally resamples via `scipy.signal.resample_poly` if `target_sample_rate` differs from the file's sample rate.

### 2.3 Continuous Streaming Receiver (`StreamingReceiver`)
Decouple the streaming state machine from `sounddevice` so it is 100% deterministic and unit-testable (and later reusable by a Web App or TUI!):

```text
[LISTENING] ──(chirp detected)──> [HEADER_WAIT] ──(10B header decoded)──> [BODY_WAIT] ──(body decoded)──> emit event & reset to [LISTENING]
```

- **Causal Continuous Filtering:** Maintain persistent Butterworth SOS filter state (`zi = sosfilt_zi(sos) * 0`, updated on every incoming chunk with `sosfilt(sos, chunk, zi=zi)`) so there are zero filter boundary clicks between mic callbacks.
- **Rolling Buffer Management:**
  - In `LISTENING`: keep a rolling window of ~`1.5 s` of filtered audio, running `detect_chirp()` every ~`0.25 s` of new audio (overlapping by `chirp_duration_s + 0.1 s` so a chirp straddling a chunk boundary is never missed).
  - Once `detect_chirp()` fires: emit a `"sync"` status callback (`snr_db`, `correlation_score`), transition to `HEADER_WAIT`, and buffer until `data_start_sample + header_samples` are available.
  - Decode 10-byte header with `demodulate_bytes` + `decode_header()`. If header FEC fails, emit an `"error"` callback and return to `LISTENING` (advancing past the failed chirp).
  - If header succeeds: emit a `"header"` status callback (`body_len`, `encrypted`, `compressed`), transition to `BODY_WAIT`, and buffer until all body samples arrive.
  - Decode body with `demodulate_bytes` + `decode_body()`. Emit a `"message"` event containing `(DecodedMessage, SyncResult)`, trim consumed samples from the buffer, and immediately return to `LISTENING` for the next transmission.
- **Live Audio Level:** Compute RMS / peak dBFS per incoming chunk so the CLI listener can display a live mic level indicator.
- **`listen_microphone(...)`:** Thin wrapper around `sounddevice.InputStream` pushing chunks into a `queue.Queue` (non-blocking audio callback!) and feeding them into `StreamingReceiver.feed(chunk)` until `KeyboardInterrupt` or `stop_event`.

---

## 3. `src/acoustic_modem/storage.py` Specification

- `StoredMessage` frozen dataclass:
  - `timestamp_utc: str` (ISO-8601 UTC)
  - `text: str`
  - `profile: str`
  - `encrypted: bool`
  - `compressed: bool`
  - `snr_db: float`
  - `header_errors_corrected: int`
  - `body_errors_corrected: int`
- `MessageStore(save_dir: str | Path)`:
  - Creates `save_dir` if needed.
  - `save(message: DecodedMessage, sync: SyncResult, profile_name: str) -> StoredMessage`:
    - Appends one JSON object per line to `save_dir / "messages.jsonl"` (UTF-8).
    - Appends a readable timestamped entry to `save_dir / "messages.txt"` (UTF-8).
  - `load_all() -> list[StoredMessage]`: Reads back saved entries from `messages.jsonl`.

---

## 4. Phase 3 Tests & Acceptance Criteria (`tests/test_audio_and_storage.py`)

- **WAV round-trip:** `encode_frame -> modulate_frame -> write_wav -> read_wav -> decode_audio_buffer` (including stereo WAV downmix and resampling from 44.1 kHz → 48 kHz).
- **Streaming receiver tests (chunk-by-chunk, e.g. 2048-sample chunks):**
  - Single message preceded by 2 seconds of noise/silence decodes cleanly even when the chirp straddles chunk boundaries.
  - Two back-to-back messages in one continuous stream both decode cleanly in order.
  - Corrupted header recovers cleanly and still decodes a subsequent valid message in the same stream.
  - Encrypted message with wrong/missing passphrase emits an error event without crashing the listener.
- **Storage tests:** `MessageStore.save()` writes valid UTF-8 `messages.jsonl` and `messages.txt` and `load_all()` round-trips all fields.
- **Done when:** All Phase 1 + Phase 2 + Phase 3 tests pass cleanly with `pytest -v`.

---

## 5. Next After Phase 3 → Phase 4 (CLI & Real-World Field Testing)

- `src/acoustic_modem/cli.py`: `acoustic-modem` commands (`devices`, `send`, `listen`, `encode-wav`, `decode-wav`) with live status output and Windows 11 / Linux audio setup tips.
- Real-world testing via single-device virtual loopback (PipeWire / VB-Cable) and two-laptop Linux ↔ Windows 10/11 field tests.
