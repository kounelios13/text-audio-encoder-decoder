# Acoustic Modem v2 — Phase 2 Blueprint (DSP Engine & Room Channel Simulation)

> **Prerequisite:** Phase 1 complete (`profiles.py`, `crypto.py`, `framing.py`, 20/20 tests passing).  
> **Goal of Phase 2:** Turn v2 frame bytes into real-world-resilient audio waveforms and reliably demodulate them back into bytes across noisy, reverberant `2–5 m` rooms—verified by an automated `pyroomacoustics` channel simulator before touching live mic/speaker I/O (Phase 3).

---

## 1. Deliverables

1. `src/acoustic_modem/dsp.py` — Complete physical-layer (PHY) modulation, filtering, chirp synchronization, and demodulation engine.
2. `src/acoustic_modem/__init__.py` — Export public Phase 2 DSP APIs.
3. `tests/test_channel_sim.py` — Automated DSP unit tests + noisy-room (`pyroomacoustics` + hardware impairment) simulation suite.

---

## 2. Signal & Waveform Structure

Every transmitted audio packet produced by `modulate_frame(frame_bytes, profile)` has the layout:

```text
+---------------+--------------+---------------+---------------------------+---------------+
| Lead Silence  | Sync Chirp   | Chirp Guard   | FSK Symbols (Header+Body) | Trail Silence |
| 100 ms        | 200–250 ms   | 40–50 ms      | N * (sym_dur + guard_dur) | 100 ms        |
+---------------+--------------+---------------+---------------------------+---------------+
```

- **Sample format:** 1D `numpy.ndarray` of `float32` in `[-1.0, 1.0]` at `profile.sample_rate` (`48000 Hz`).
- **Peak amplitude:** `0.8` (leaves headroom to avoid DAC/OS clipping).
- **Sync Chirp:** Linear FM up-chirp sweeping `profile.chirp_hz[0] -> profile.chirp_hz[1]` over `profile.chirp_duration_s` (`scipy.signal.chirp(..., method="linear")`), tapered with a Tukey/Hann window (`fade_duration_s`) to avoid clicks.
- **Bit-to-Symbol Mapping (MSB-first):**
  - `2fsk`: `0 -> freq[0]`, `1 -> freq[1]` (8 symbols/byte).
  - `4fsk`: `00 -> freq[0]`, `01 -> freq[1]`, `10 -> freq[2]`, `11 -> freq[3]` (4 symbols/byte).
- **Per-Symbol Waveform:**
  - Active tone of duration `profile.symbol_duration_s` with linear or raised-cosine fade-in/fade-out (`profile.fade_duration_s`) followed by silence of duration `profile.guard_duration_s` to absorb early room reflections (reverb).

---

## 3. `src/acoustic_modem/dsp.py` Specification

### 3.1 Frontend Bandpass Filter
- `design_bandpass(profile: AudioProfile) -> np.ndarray`:
  - 4th-order Butterworth bandpass filter (`scipy.signal.butter(..., btype="bandpass", output="sos")`) using `profile.bandpass_hz` and `profile.sample_rate`.
- `apply_bandpass(samples: np.ndarray, profile: AudioProfile) -> np.ndarray`:
  - Removes DC offset (`samples - np.mean(samples)`) and applies `scipy.signal.sosfilt(sos, samples)` (causal filtering so it works identically in Phase 3 real-time streaming).

### 3.2 Chirp Generator & Normalized Matched-Filter Sync
- `generate_chirp(profile: AudioProfile) -> np.ndarray`:
  - Generates the exact unit-energy-normalized chirp template used by both transmitter and receiver.
- `detect_chirp(filtered_samples: np.ndarray, profile: AudioProfile, threshold: float = 0.25) -> SyncResult | None`:
  - Runs fast FFT cross-correlation (`scipy.signal.fftconvolve(filtered_samples, template[::-1], mode="valid")`).
  - Computes sliding local signal energy (via cumulative sum / boxcar) to produce a **normalized correlation score** in `[0.0, 1.0]` (immune to volume changes, distance attenuation, and mic AGC).
  - Finds the strongest peak above `threshold`, estimates SNR (peak vs. median correlation floor), and returns:
    ```python
    @dataclass(frozen=True)
    class SyncResult:
        chirp_start_sample: int   # Sample index where the chirp starts
        data_start_sample: int    # Sample index where symbol 0 (header) starts
        correlation_score: float  # Normalized peak [0..1]
        snr_db: float             # Estimated sync SNR in dB
    ```
  - Returns `None` if no peak exceeds `threshold`.

### 3.3 FSK Modulator & Demodulator
- `modulate_frame(frame_bytes: bytes, profile: AudioProfile, amplitude: float = 0.8) -> np.ndarray`:
  - Converts `frame_bytes` to symbols (MSB-first), generates the lead silence + chirp + chirp guard + FSK symbols + trail silence, and returns `float32` waveform.
- `demodulate_bytes(filtered_samples: np.ndarray, start_sample: int, byte_count: int, profile: AudioProfile) -> bytes`:
  - Extracts `byte_count * (8 // profile.bits_per_symbol)` symbols starting at `start_sample`.
  - **Windowing & Reverb Rejection:** Within each symbol slot (`symbol_duration_s + guard_duration_s`), analyzes the active tone window (`symbol_duration_s`, optionally trimmed slightly at the leading edge by ~5–10% to skip residual reverb tail) multiplied by a Hann window.
  - **Tone Energy Detection:** Vectorized quadrature correlation (complex exponential `exp(-j * 2π * f * t)`) for each frequency in `profile.frequencies`; selects the argmax tone index.
  - **Clock-Drift / Timing Tracking:** Periodically (e.g., every 16 symbols) or per-symbol evaluates small timing offsets (`±1 ms` / `±2 ms`) to maximize tone energy dominance, preventing cumulative sample drift over long frames when two laptops have ±50–100 ppm crystal mismatch.

### 3.4 End-to-End Offline Decode Helper
- `decode_audio_buffer(samples: np.ndarray, profile: AudioProfile, passphrase: str | None = None, sync_threshold: float = 0.25) -> tuple[DecodedMessage, SyncResult]`:
  1. Bandpass-filter `samples`.
  2. Call `detect_chirp()` to find `data_start_sample`.
  3. Demodulate `HEADER_ENCODED_LEN` (10) bytes and call `decode_header()`.
  4. Demodulate `header.body_len` bytes immediately following the header and call `decode_body()`.
  5. Return `(decoded_message, sync_result)`.

> **Streaming Compatibility (for Phase 3):** Keeping `apply_bandpass`, `detect_chirp`, `demodulate_bytes`, `decode_header`, and `decode_body` cleanly separated allows Phase 3's live `InputStream` listener to run chirp detection on rolling buffers, decode the 10-byte header first, compute exact remaining samples to wait for, and decode the body as soon as those samples arrive.

---

## 4. `tests/test_channel_sim.py` Specification

Build a comprehensive test suite covering both ideal and harsh simulated environments:

### 4.1 Clean Loopback Tests
- Round-trip `encode_frame -> modulate_frame -> decode_audio_buffer` for all three profiles (`audible-robust`, `audible-fast`, `ultrasonic`) with plaintext and encrypted messages.
- Random leading silence (0.05 s to 1.5 s) and volume scaling (`0.05x` to `1.0x`) verify chirp sync is position- and gain-invariant.
- Pure noise / silence input returns `None` from `detect_chirp` (no false positives).

### 4.2 Synthetic Channel Impairments (`scipy`)
- **AWGN & Pink Noise SNR Sweep:** Test `audible-robust` at `+10 dB`, `+5 dB`, and `0 dB` SNR.
- **Clock Drift:** Resample the signal by `+100 ppm` and `-100 ppm` (`scipy.signal.resample`) to verify timing tracking holds across a ~300-byte message.
- **Burst Noise:** Inject a loud 150 ms noise clap/dropout right in the middle of the transmission and verify interleaving + Reed-Solomon still recovers the exact message.

### 4.3 Realistic 3D Room Simulation (`pyroomacoustics`)
- Model a `6 m × 5 m × 3 m` room using `pyroomacoustics.ShoeBox`:
  - **2 m moderate room:** `rt60 = 0.35 s`, SNR `+8 dB` → `audible-robust` decodes cleanly.
  - **4.5 m reverberant noisy room:** `rt60 = 0.55 s`, SNR `+3 dB` → `audible-robust` decodes cleanly (with FEC correcting any residual symbol errors).
  - **1 m quiet room:** `rt60 = 0.25 s`, SNR `+12 dB` → `audible-fast` and `ultrasonic` decode cleanly.
- Guard `pyroomacoustics` tests with `pytest.importorskip("pyroomacoustics")` so core tests still run in minimal environments.

---

## 5. Phase 2 Acceptance Criteria

- All Phase 1 + Phase 2 tests pass with `pytest -v`.
- `audible-robust` reliably decodes messages in the simulated **4.5 m reverberant noisy room (`rt60=0.55s`, `+3 dB` SNR)**, under **±100 ppm clock drift**, and through a **150 ms burst-noise clap**.
- No false-positive chirp detections on 5 seconds of pure room/white noise.
- Clean separation of `detect_chirp`, `demodulate_bytes`, `decode_header`, and `decode_body` ready for Phase 3 real-time `sounddevice` streaming.
