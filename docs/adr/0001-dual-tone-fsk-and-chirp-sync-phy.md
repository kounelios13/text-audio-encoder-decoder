# ADR-0001: Dual-Tone Frequency-Diversity FSK, Hilbert Chirp Sync & Clock-Drift Tracking

- **Status:** Accepted
- **Date:** 2026-11-22 (Phases 1–2)

## Context

The initial v1 proof of concept (`main.py`) used single-tone binary FSK (`1200 Hz` / `2200 Hz`, `50 ms/bit`, `44.1 kHz`) with energy-threshold packet detection and offline WAV files only. Moving to real-time, over-the-air laptop-to-laptop communication across noisy, reverberant rooms (`2–5+ m`) exposed four physical-layer failure modes:

1. **Multipath comb-filtering notches:** Room reflections create deep frequency-selective nulls that can wipe out a single FSK carrier tone.
2. **Gain, phase, and timing uncertainty:** Different distances, speaker volumes, microphone AGC, and polarity inversions make amplitude-threshold sync unreliable.
3. **Inter-symbol interference (ISI):** Early room reflections (`rt60 = 0.3–0.6 s`) smear energy from symbol `i - 1` into symbol `i`.
4. **Crystal clock drift:** Two independent laptop audio interfaces commonly drift by `±50–100 ppm`, causing symbol boundaries to slip over multi-second frames.

## Decision

Build the v2 physical layer (`src/acoustic_modem/dsp.py`, `src/acoustic_modem/profiles.py`) around:

1. **48 kHz mono `float32` audio profiles** (`audible-robust`, `audible-fast`, `ultrasonic`), keeping `main.py` untouched as the v1 reference.
2. **2× Dual-tone frequency-diversity FSK** (`4-FSK` for audible profiles, `2-FSK` for `17.4–18.9 kHz` ultrasonic): each symbol transmits two tones separated by `1000–1500 Hz` so a narrowband room notch cannot erase both carriers simultaneously. The demodulator sums non-coherent quadrature energies across each symbol's tone pair.
3. **Causal 4th-order Butterworth bandpass filter (`sosfilt`):** Removes DC offset and out-of-band room noise while preserving filter state identically between offline buffers and real-time streaming.
4. **Linear FM sync chirp + Hilbert-envelope normalized matched filter:** Correlates the filtered signal with the unit-norm chirp template (`fftconvolve`), takes `abs(hilbert(corr))` for carrier-phase and polarity invariance, and divides by sliding local L2 energy for gain/AGC invariance.
5. **Reverb rejection & ±1 ms clock-drift tracking:** Each symbol includes a guard interval (`10–20 ms`), leading-edge trimming (`15%` start, `5%` end) with a Hann window, and periodic (`every 16 symbols`) `±1 ms / ±2 ms` timing nudging based on tone-dominance lookahead.
6. **3D room simulation in CI (`tests/test_channel_sim.py`):** Validate against `pyroomacoustics` `ShoeBox` rooms (up to `4.5 m`, `rt60 = 0.55 s`, `+3 dB` SNR), AWGN/pink noise sweeps, `±100 ppm` clock drift, and `150 ms` burst claps.

## Alternatives Considered

- **Single-tone FSK (v1 style):** Simpler, but failed in simulated reverberant rooms when a single carrier landed in a multipath comb notch.
- **Coherent PSK / QAM / OFDM (for v2 core):** Higher spectral efficiency, but requires carrier-phase tracking, frequency-offset estimation, and channel equalization that are fragile on consumer laptop mics/speakers in reverberant rooms.
- **Zero-phase `sosfiltfilt` filtering:** Eliminates group delay offline, but cannot run causally on live streaming microphone chunks.

## Consequences

- **Positive:** Survives `4.5 m` reverberant noisy rooms (`rt60 = 0.55 s`, `+3 dB` SNR), `±100 ppm` clock drift, and `0.05×`–`1.0×` gain variations with zero false positives on pure noise/silence.
- **Positive:** Identical DSP primitives power offline WAV decoding, live microphone listening, and WebSocket browser streaming.
- **Negative:** Conservative symbol/guard durations (`40–80 ms/symbol` at `1–2 bits/symbol`) yield low raw throughput (`2.2–4.9 B/s`), which later motivated high-speed multi-tone MFSK profiles (see [ADR-0009](0009-multi-tone-mfsk-high-speed-profiles.md)).
- **Operational note:** OS-level microphone noise suppression / Windows 11 Voice Clarity can mistake sustained FSK tones for noise and must be disabled for best range.

## References

- [src/acoustic_modem/dsp.py](../../src/acoustic_modem/dsp.py)
- [src/acoustic_modem/profiles.py](../../src/acoustic_modem/profiles.py)
- [tests/test_channel_sim.py](../../tests/test_channel_sim.py)
- [phase1.md](../../phase1.md), [phase2.md](../../phase2.md)
