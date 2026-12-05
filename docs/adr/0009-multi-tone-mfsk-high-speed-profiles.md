# ADR-0009: High-Speed Multi-Tone MFSK Profiles (`audible-turbo` & `audible-ultra`) & Adaptive Chunking

- **Status:** Accepted
- **Date:** 2026-11-23 (Post-Phase 8)

## Context

With Protocol v3 supporting files up to `64 KB`, the original single-carrier dual-tone FSK profiles exhibited prohibitive transfer durations on incompressible binary files (PNG, JPEG, ZIP, PDF):

- `audible-robust` (`2 bits / 80 ms`): `~2.2 B/s` effective (~76 minutes for `10 KB`, ~8.5 hours for `64 KB`).
- `audible-fast` (`2 bits / 40 ms`): `~4.9 B/s` effective (~34 minutes for `10 KB`).
- `ultrasonic` (`1 bit / 80 ms`): `~1.1 B/s` effective (~2.5 hours for `10 KB`).

Additionally, once modulation speed increases by 25×–100×, the fixed per-chunk overhead (`0.10 s` lead + `0.20–0.25 s` chirp + `0.04–0.05 s` chirp guard + `0.10 s` trail + `0.30 s` inter-chunk silence = `~0.75 s/chunk`) combined with the hardcoded `191 B` chunk cap would waste nearly half of total airtime.

## Decision

1. **Add two backward-compatible Multi-Tone MFSK (`modulation="mfsk"`) profiles** in `src/acoustic_modem/profiles.py`, leaving `audible-robust`, `audible-fast`, and `ultrasonic` untouched:
   - **`audible-turbo` (~51 B/s effective, ~24× faster than `audible-robust`, ~3m 15s for 10 KB):**
     - `6` parallel orthogonal `16-FSK` sub-bands (`3 B/symbol`), `96` tones on an exact `60 Hz` grid (`1.2–6.9 kHz`, `win_len = 800` samples = `16.67 ms`).
     - `26 ms` symbol + `14 ms` guard, `rs_body_nsym = 64`, `chunk_size = 382 B` (2 balanced RS codewords). Engineered to survive real 1–2 m reverberant rooms (`rt60 = 0.25 s`, `12 dB` SNR).
   - **`audible-ultra` (~206 B/s effective, ~95× faster than `audible-robust`, ~49 s for 10 KB):**
     - `12` parallel orthogonal `16-FSK` sub-bands (`6 B/symbol`), `192` tones on an exact `62.5 Hz` grid (`1.0–12.94 kHz`, `win_len = 768` samples = `16.0 ms`).
     - `20 ms` symbol + `4 ms` guard, `rs_body_nsym = 24`, `chunk_size = 924 B` (4 balanced RS codewords). Built for close range, quiet rooms, WAV files, and virtual loopback.
2. **Exact-orthogonality non-coherent DFT & Schroeder phase randomization (`dsp.py`):**
   - Assign deterministic Schroeder phases (`pi * k * (k + 1) / K`) across parallel sub-bands and peak-normalize each symbol to minimize crest factor (PAPR) and boost RMS SNR by ~5–8 dB without clipping.
   - Demodulate with an exact integer-cycle DFT window (`win_len = fs / freq_spacing_hz`, zero inter-tone crosstalk), leading-edge reverb-tail skipping, and the existing ±1 ms clock-drift tracker.
   - Enforce `18 % bytes_per_symbol == 0` (`3` and `6` both divide `HEADER_ENCODED_LEN = 18`) so the header-to-body boundary is always cleanly symbol-aligned with zero wire-format hacks.
3. **Profile-configurable framing & dynamic UI/ARQ parameters:**
   - Make `chunk_size`, `lead_silence_s`, `trail_silence_s`, `inter_chunk_silence_s`, and `ack_timeout_s` fields on `AudioProfile` (defaulting to legacy values for existing profiles), staying 100% Protocol v3 and `zlib` compatible.
   - Generalize symbol counting via `profile.symbols_for_bytes(...)` across `dsp.py` and `StreamingReceiver`.
   - Derive ACK timeouts dynamically from `profile.ack_timeout_s` in CLI, TUI, and Web Chat, and surface throughput/ETA hints (`estimated_throughput_bps`, `estimate_transfer_duration_s`) in the TUI and Web UI.

## Alternatives Considered

- **Coherent / Differential OFDM (DQPSK-OFDM):** Capable of `500–1,200+ B/s` in clean channels, but introduces high DSP complexity (cyclic prefix, CFO estimation, channel equalization, PAPR control) and greater sensitivity to consumer laptop speaker/mic distortion. Non-coherent parallel MFSK achieves a 24×–95× speedup with minimal complexity and high robustness.
- **Higher-order single-carrier FSK (`8-FSK` / `16-FSK`):** Only delivers 4×–10× speedup (`~20–50 B/s`), still leaving 10 KB files at 3–8 minutes.
- **Modifying `audible-fast` in-place or adding `lzma`/`zstd`:** Breaking `audible-fast` would break compatibility with existing recordings; stronger compressors do not help already-compressed binary files (PNG/JPEG/ZIP/PDF), which were the primary slow case.

## Consequences

- **Positive:** Cuts 10 KB incompressible file transfer time from ~76 minutes (`audible-robust`) to **~3m 15s** (`audible-turbo`, room-resilient) or **~49 s** (`audible-ultra`, close/clean/WAV), with 100% Protocol v3 compatibility.
- **Positive:** Users can pick the optimal speed/robustness tier per environment directly from CLI, TUI, or Web App with live ETA visibility.
- **Negative:** `audible-ultra` spans up to `~12.9 kHz` with a short `4 ms` guard, so it is intended for close/quiet links or WAV/loopback rather than distant reverberant rooms (where `audible-turbo` or `audible-robust` should be used).

## References

- [src/acoustic_modem/profiles.py](../../src/acoustic_modem/profiles.py)
- [src/acoustic_modem/dsp.py](../../src/acoustic_modem/dsp.py)
- [src/acoustic_modem/framing.py](../../src/acoustic_modem/framing.py)
- [src/acoustic_modem/audio_io.py](../../src/acoustic_modem/audio_io.py)
- [tests/test_channel_sim.py](../../tests/test_channel_sim.py)
