# Text-to-Audio Encoder & Decoder (`acoustic-modem`)

An offline laptop-to-laptop text-to-audio communication tool for **Linux** and **Windows 10/11**, engineered for noisy rooms (2–5+ m).

- **v2 (`src/acoustic_modem/`)** — *Phases 1–6 complete (Protocol v3)*: Dual-tone frequency-diversity FSK (audible & ultrasonic profiles), Linear FM chirp sync, unified multi-packet chunking for large text & arbitrary binary files (up to 64 KB) with `--repeat N` redundancy and SHA-256 verification, balanced Reed-Solomon FEC + interleaving, optional AES-256-GCM passphrase encryption (including encrypted filenames), real-time speaker/microphone streaming, inbox & file persistence, full CLI, and a **local-network web app** (FastAPI + WebSocket + Web Audio API with `--https` LAN support).
- **v1 ([main.py](main.py))** — Legacy standalone standard-library WAV encoder/decoder kept as a reference.

---

## Installation (Linux & Windows 10/11)

### Requirements
- Python 3.10+
- **Linux:** Install PortAudio for live speaker/mic audio:
  ```bash
  sudo apt install libportaudio2
  ```
- **Windows 10/11:** `sounddevice` ships with PortAudio bundled—no extra system install needed.

### Install in a Virtual Environment

```bash
# Linux / macOS
python3 -m venv venv
source venv/bin/activate
pip install -e ".[dev,web]"

# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -e ".[dev,web]"
```

---

## CLI Quickstart (`acoustic-modem`)

### 1. List Audio Devices
```bash
acoustic-modem devices
```

### 2. Receiver — Continuous Microphone Listener
```bash
acoustic-modem listen --profile audible-robust --passphrase "shared-secret" --save-dir ./inbox
```
- Displays a live microphone level bar, sync SNR, header/FEC status, and decoded messages.
- Automatically saves every received message to `./inbox/messages.jsonl` and `./inbox/messages.txt` (pass `--no-save` to disable).
- Press `Ctrl+C` to stop.

### 3. Sender — Transmit Text or Any File Over Speaker
```bash
# Inline text
acoustic-modem send "Meet at 18:00" --profile audible-robust --passphrase "shared-secret"

# Any text or binary file (up to 64 KB) with optional --repeat N for noisy rooms
acoustic-modem send --file photo.png --profile audible-robust --repeat 2 --passphrase "shared-secret"
```

### 4. Offline WAV Mode (Testing & Phone Playback)
```bash
# Encode text or file to 16-bit PCM WAV
acoustic-modem encode-wav "Hello world" -o message.wav --profile audible-robust -p "secret"

# Decode WAV back to text (supports mono/stereo and auto-resampling)
acoustic-modem decode-wav message.wav --profile audible-robust -p "secret" -o decoded.txt --save-dir ./inbox
```

### 5. Local-Network Web App (Phone & Laptop Browser UI)
```bash
# Localhost (plain HTTP)
acoustic-modem web

# Local network with microphone access (auto-generates self-signed TLS cert)
acoustic-modem web --host 0.0.0.0 --port 8443 --https --save-dir ./inbox
```
Open the printed URL on your laptop or phone to access the 2-tab UI:
- **Listen & Inbox:** Start/Stop browser microphone listening, live dBFS level bar & sync/FEC log, WAV upload decode, and shared `./inbox` viewer + TXT/JSONL export.
- **Send:** Type text or load a `.txt` file, play encoded audio over the browser speaker, or download a `.wav` file.

---

## OS Audio Tips & Single-Device Testing

> **Important (Windows 11 & Linux):** OS-level microphone **Noise Suppression / Voice Clarity / Acoustic Echo Cancellation** often treats FSK tones as background noise and filters them out. On Windows 11, open **Sound Settings → Microphone → Audio Enhancements → Off** for best range.

### Testing on a Single Machine (No Second Laptop Needed)
- **Linux (PipeWire / PulseAudio):**
  ```bash
  pactl load-module module-null-sink sink_name=virtual_air
  ```
  Point `send` to `virtual_air` and `listen` to `virtual_air.monitor` (using `--device` or **qpwgraph** / **Helvum** / **pavucontrol**).
- **Windows 10/11:** Install **VB-Cable** (routes `CABLE Input` → `CABLE Output`) or **VoiceMeeter** (also lets you mix background noise live).
- **Phone Playback:** Generate a `.wav` with `encode-wav`, play it from your phone 2–5 m away, and decode it live with `listen`.

---

## Technical Overview

### Audio Profiles (`acoustic_modem.profiles`)

All profiles run at `48,000 Hz` mono float32 and use **2x dual-tone frequency diversity** (each symbol transmits two widely-spaced orthogonal tones to defeat room multipath comb-filtering notches).

| Profile | Modulation | Symbol Tone Pairs (Hz) | Symbol + Guard | RS Parity (`nsym`) | Interleave Depth | Best Use Case |
| --- | --- | --- | --- | --- | --- | --- |
| `audible-robust` *(default)* | Dual-tone 4-FSK | `(1150, 2250)`, `(1400, 2500)`, `(1650, 2750)`, `(1900, 3000)` | `60 ms + 20 ms` | `64` (32 B/block) | `8` | Noisy rooms, 2–5+ m |
| `audible-fast` | Dual-tone 4-FSK | `(1500, 3000)`, `(1850, 3350)`, `(2200, 3700)`, `(2550, 4050)` | `30 ms + 10 ms` | `32` (16 B/block) | `4` | Quiet / close range |
| `ultrasonic` | Dual-tone 2-FSK | `(17400, 18400)`, `(17900, 18900)` | `60 ms + 20 ms` | `64` (32 B/block) | `8` | Near-inaudible, short range |

### Protocol & DSP Stack
- **Framing & FEC (`framing.py`):** Protocol v3 unified chunked transfers up to **64 KB** (text or arbitrary binary files), privacy-preserving inner envelope (payload type + sanitized filename + SHA-256 compressed & encrypted once per transfer), `18 B` RS-protected header (recovers up to 4 corrupted bytes), balanced Reed-Solomon FEC per chunk, matrix byte interleaving, and `TransferAssembler` deduplication for `--repeat N`.
- **Encryption (`crypto.py`):** Optional AES-256-GCM with `scrypt` key derivation (`16 B salt || 12 B nonce || ciphertext + 16 B tag`).
- **DSP (`dsp.py`):** Causal 4th-order Butterworth bandpass filter, Linear FM sync chirp with gain/phase-invariant Hilbert matched-filter detector, dual-tone FSK demodulator with reverb-tail trimming and ±1 ms clock-drift tracking.
- **Audio & Storage (`audio_io.py`, `storage.py`):** `sounddevice` I/O, WAV fallback, `StreamingReceiver` state machine (`LISTENING -> HEADER_WAIT -> BODY_WAIT`), and `MessageStore` (`messages.jsonl` + `messages.txt`).

### Python API Example

```python
from acoustic_modem import decode_audio_buffer, encode_frame, get_profile, modulate_frame

profile = get_profile("audible-robust")
frame = encode_frame("Meet at 18:00", profile, passphrase="shared-secret")
waveform = modulate_frame(frame, profile)

msg, sync = decode_audio_buffer(waveform, profile, passphrase="shared-secret")
print(msg.text, f"(SNR={sync.snr_db:.1f} dB, FEC={msg.body_errors_corrected} B)")
```

### Running Tests

```bash
pytest -v
```
Includes unit tests for crypto, framing/FEC, CLI, streaming receiver, WAV resampling, AWGN/pink noise, ±100 ppm clock drift, 150 ms burst-noise claps, and `pyroomacoustics` 3D room simulations (1 m, 2 m, and 4.5 m reverberant noisy rooms).

### Roadmap Docs
- [phases.md](phases.md) — Master 8-phase roadmap (Core v2 + Post-v2 expansions).
- [phase1.md](phase1.md) — Phase 1 spec & single-device testing strategies.
- [phase2.md](phase2.md) — Phase 2 DSP engine & `pyroomacoustics` room simulation.
- [phase3.md](phase3.md) — Phase 3 audio I/O, streaming receiver & storage.
- [phase4.md](phase4.md) — Phase 4 CLI application & verification.
- [phase5.md](phase5.md) — Phase 5 local-network web app blueprint.
- [phase6.md](phase6.md) — Phase 6 Protocol v3 multi-packet chunking & file transfer blueprint.
- [testing.md](testing.md) — Single-device, virtual loopback, WAV, and web testing commands.

---

## Legacy v1 (`main.py`)

[main.py](main.py) is a standalone, zero-dependency Python standard-library BFSK WAV encoder/decoder (`44100 Hz`, `1200 Hz` / `2200 Hz`, `50 ms/bit`, CRC32).

```bash
python main.py encode "Hello, world!" -o message.wav
python main.py encode-file sample.txt -o sample.wav
python main.py decode sample.wav -o decoded.txt
```
