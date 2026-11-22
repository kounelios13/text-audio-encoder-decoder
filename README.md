# Text-to-Audio Encoder & Decoder (`acoustic-modem`)

An offline text-to-audio communication tool. This repository contains:

- **v2 (`src/acoustic_modem/`)** — *In progress (Phase 1 complete)*: A cross-platform (Linux & Windows 10/11) laptop-to-laptop acoustic communicator designed for noisy rooms (2–5+ m), with configurable audible/ultrasonic profiles, Reed-Solomon FEC, burst-error interleaving, and optional AES-256-GCM passphrase encryption.
- **v1 ([main.py](main.py))** — Legacy standalone standard-library WAV encoder/decoder kept as a reference.

---

## v2 Setup (Linux & Windows 10/11)

### Requirements
- Python 3.10+
- On **Linux**, install PortAudio for real-time audio (needed in Phase 3+):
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

## v2 Phase 1 — Implemented Components

Phase 1 implements the link, framing, FEC, and encryption layer (`src/acoustic_modem/`):

### Audio Profiles (`acoustic_modem.profiles`)

All profiles target `48,000 Hz` mono float32 (native rate on Windows WASAPI and Linux PipeWire/PulseAudio).

| Profile | Modulation | Frequencies | Symbol + Guard | RS Parity (`nsym`) | Interleave Depth | Intended Use |
| --- | --- | --- | --- | --- | --- | --- |
| `audible-robust` *(default)* | 4-FSK (2 bits/sym) | `1200, 1800, 2400, 3000 Hz` | `60 ms + 20 ms` | `64` (corrects 32 B/block) | `8` | Noisy rooms, 2–5+ m |
| `audible-fast` | 4-FSK (2 bits/sym) | `1500, 2500, 3500, 4500 Hz` | `30 ms + 10 ms` | `32` (corrects 16 B/block) | `4` | Quiet / close range |
| `ultrasonic` | 2-FSK (1 bit/sym) | `17500, 19000 Hz` | `60 ms + 20 ms` | `64` (corrects 32 B/block) | `8` | Near-inaudible, short range |

### Frame Format & Error Correction (`acoustic_modem.framing`)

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

### Optional Encryption (`acoustic_modem.crypto`)

- **Cipher:** AES-256-GCM (12-byte random nonce, 16-byte authentication tag).
- **KDF:** `scrypt` (`salt`: 16 random bytes, `n=16384`, `r=8`, `p=1`).
- **Wire layout:** `salt (16 B) || nonce (12 B) || ciphertext + tag`.

### Python API Usage (Phase 1)

```python
from acoustic_modem import decode_frame, encode_frame, get_profile

profile = get_profile("audible-robust")

# Encode (with optional passphrase encryption)
frame = encode_frame("Meet at 18:00", profile, passphrase="shared-secret")

# Decode
msg = decode_frame(frame, profile, passphrase="shared-secret")
print(msg.text)                   # "Meet at 18:00"
print(msg.encrypted)              # True
print(msg.compressed)             # False
print(msg.body_errors_corrected)  # 0
```

### Running Tests

```bash
pytest -v
```

### Roadmap Docs
- [phase1.md](phase1.md) — v2 architecture, Phase 1 specification, and single-device testing strategies.
- [phase2.md](phase2.md) — Phase 2 DSP engine & `pyroomacoustics` noisy-room simulation blueprint.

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
