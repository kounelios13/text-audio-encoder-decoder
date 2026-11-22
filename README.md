# Text-to-Audio Encoder & Decoder (`acoustic-modem`)

An offline text-to-audio communication tool. This repository contains:

- **v2 (`src/acoustic_modem/`)** — *In progress (Phases 1–3 complete)*: A cross-platform (Linux & Windows 10/11) laptop-to-laptop acoustic communicator designed for noisy rooms (2–5+ m), with configurable dual-tone audible/ultrasonic profiles, chirp synchronization, Reed-Solomon FEC, burst-error interleaving, optional AES-256-GCM passphrase encryption, streaming audio I/O, and inbox persistence.
- **v1 ([main.py](main.py))** — Legacy standalone standard-library WAV encoder/decoder kept as a reference.

---

## v2 Setup (Linux & Windows 10/11)

### Requirements
- Python 3.10+
- On **Linux**, install PortAudio for real-time audio (used in Phase 3+):
  ```bash
  sudo apt install libportaudio2
  ```
- On **Windows 10/11**, `sounddevice` ships with PortAudio bundled—no extra system install needed.

### Install in a Virtual Environment

```bash
# Linux / macOS
python3 -m venv venv
source venv/bin/activate
pip install -e ".[dev]"

# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -e ".[dev]"
```

---

## v2 Implemented Components

### Phase 1 — Profiles, Framing, FEC & Encryption

#### Audio Profiles (`acoustic_modem.profiles`)

All profiles target `48,000 Hz` mono float32 (native rate on Windows WASAPI and Linux PipeWire/PulseAudio) and use **2x dual-tone frequency diversity** (each symbol transmits two widely-spaced orthogonal tones to defeat room multipath comb-filtering notches).

| Profile | Modulation | Symbol Tone Pairs (Hz) | Symbol + Guard | RS Parity (`nsym`) | Interleave Depth | Intended Use |
| --- | --- | --- | --- | --- | --- | --- |
| `audible-robust` *(default)* | Dual-tone 4-FSK | `(1150, 2250)`, `(1400, 2500)`, `(1650, 2750)`, `(1900, 3000)` | `60 ms + 20 ms` | `64` (corrects 32 B/block) | `8` | Noisy rooms, 2–5+ m |
| `audible-fast` | Dual-tone 4-FSK | `(1500, 3000)`, `(1850, 3350)`, `(2200, 3700)`, `(2550, 4050)` | `30 ms + 10 ms` | `32` (corrects 16 B/block) | `4` | Quiet / close range |
| `ultrasonic` | Dual-tone 2-FSK | `(17400, 18400)`, `(17900, 18900)` | `60 ms + 20 ms` | `64` (corrects 32 B/block) | `8` | Near-inaudible, short range |

#### Frame Format & Error Correction (`acoustic_modem.framing`)

```text
+-----------------------------------+------------------------------------------+
| Protected Header (10 B)           | Interleaved RS-Encoded Body (N B)        |
| version (1B) + flags (1B) +       | Balanced RS codewords over:              |
| body_len (2B) + RS parity (6B)    |   optional zlib -> AES-256-GCM OR CRC32  |
+-----------------------------------+------------------------------------------+
```

- **Max payload:** 1024 UTF-8 bytes.
- **Smart compression:** Applies `zlib` (level 9) only when it strictly reduces payload size.
- **Balanced multi-block Reed-Solomon FEC:** Splits payloads spanning multiple 255-byte RS codewords evenly across blocks (zero extra overhead) and applies zero-padding matrix byte interleaving so burst noise is spread across codewords.
- **Header protection:** The 4-byte header has 6 RS parity bytes (recovers up to 3 corrupted header bytes).

#### Optional Encryption (`acoustic_modem.crypto`)

- **Cipher:** AES-256-GCM (12-byte random nonce, 16-byte authentication tag).
- **KDF:** `scrypt` (`salt`: 16 random bytes, `n=16384`, `r=8`, `p=1`).
- **Wire layout:** `salt (16 B) || nonce (12 B) || ciphertext + tag`.

---

### Phase 2 — Physical-Layer DSP Engine (`acoustic_modem.dsp`)

- **Frontend Bandpass Filter:** Causal 4th-order Butterworth bandpass (`design_bandpass`, `apply_bandpass`) matched to the active profile.
- **Chirp Synchronization:** Linear FM up-chirp (`generate_chirp`) detected via normalized FFT matched filtering with the Hilbert analytic envelope (`detect_chirp`), making sync invariant to gain/AGC, carrier phase shifts, and fractional-sample delays.
- **Dual-Tone FSK Modulator & Demodulator:** `modulate_frame` / `demodulate_bytes` / `decode_audio_buffer` with guard intervals, reverb-tail leading-edge trimming, and periodic ±1 ms clock-drift timing tracking.
- **Channel Simulation (`tests/test_channel_sim.py`):** Verified against AWGN (`0–10 dB` SNR), pink noise, `±100 ppm` clock drift, `150 ms` burst-noise claps, and `pyroomacoustics` 3D rooms (`2 m` moderate, `4.5 m` reverberant `rt60=0.55 s` at `3 dB` SNR, and `1 m` `audible-fast`/`ultrasonic`).

### Phase 3 — Audio I/O, Streaming Receiver & Storage (`acoustic_modem.audio_io`, `acoustic_modem.storage`)

- **Cross-Platform Audio I/O:** Lazy `sounddevice` wrapper (`list_audio_devices`, `play_audio`, `listen_microphone`) plus WAV file fallback (`write_wav`, `read_wav`) with automatic stereo-to-mono downmix and polyphase resampling.
- **Continuous Streaming Receiver (`StreamingReceiver`):** Hardware-independent state machine (`LISTENING -> HEADER_WAIT -> BODY_WAIT`) with persistent causal Butterworth SOS filter state across chunk boundaries, rolling chirp sync, automatic error recovery, and live `last_rms_dbfs` level tracking.
- **Inbox Persistence (`MessageStore`):** Automatically saves decoded messages with UTC timestamp, profile, SNR, encryption/compression flags, and FEC stats to `messages.jsonl` and human-readable `messages.txt`.

### Python API Usage (Phases 1–3)

```python
from acoustic_modem import (
    decode_audio_buffer,
    encode_frame,
    get_profile,
    modulate_frame,
)

profile = get_profile("audible-robust")

# Encode & modulate into a 48 kHz float32 audio waveform
frame = encode_frame("Meet at 18:00", profile, passphrase="shared-secret")
waveform = modulate_frame(frame, profile)

# Demodulate & decode back into verified text
msg, sync = decode_audio_buffer(waveform, profile, passphrase="shared-secret")
print(msg.text)                   # "Meet at 18:00"
print(sync.snr_db)                # Sync SNR in dB
print(msg.body_errors_corrected)  # RS-corrected byte count
```

### Running Tests

```bash
pytest -v
```

### Roadmap Docs
- [phases.md](phases.md) — Master 8-phase roadmap (Core v2 + Post-v2 expansions).
- [phase1.md](phase1.md) — v2 architecture, Phase 1 specification, and single-device testing strategies.
- [phase2.md](phase2.md) — Phase 2 DSP engine & `pyroomacoustics` noisy-room simulation blueprint.
- [phase3.md](phase3.md) — Phase 3 cross-platform audio I/O, streaming listener, and message storage blueprint.
- [phase4.md](phase4.md) — Phase 4 CLI application & real-world testing blueprint.

---

## Legacy v1 (`main.py`)

[main.py](main.py) is a standalone, zero-dependency Python standard-library BFSK WAV encoder/decoder (`44100 Hz`, `1200 Hz` / `2200 Hz`, `50 ms/bit`, CRC32).

```bash
# Encode text directly
python main.py encode "Hello, world!" -o message.wav

# Encode a text file
python main.py encode-file sample.txt -o sample.wav

# Decode a WAV file
python main.py decode sample.wav -o decoded.txt
```
