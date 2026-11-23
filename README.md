# Text-to-Audio Encoder & Decoder (`acoustic-modem`)

An offline laptop-to-laptop text & file communication tool for **Linux** and **Windows 10/11**, engineered for noisy rooms (2–5+ m).

- **v2 (`src/acoustic_modem/`)** — *Phases 1–8 complete (Protocol v3)*: Dual-tone frequency-diversity FSK (audible & ultrasonic profiles), Linear FM chirp sync, unified multi-packet chunking for large text & arbitrary binary files (up to 64 KB) with `--repeat N` redundancy and SHA-256 verification, **interactive two-way half-duplex chat** with compact audio ACK/NACK & selective chunk retries, balanced Reed-Solomon FEC + interleaving, optional AES-256-GCM passphrase encryption, real-time speaker/microphone streaming, inbox & file persistence, full CLI, **rich Textual TUI dashboard** (`acoustic-modem tui`), and a **local-network web app** (FastAPI + WebSocket + Web Audio API with `--https` LAN support).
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
pip install -e ".[dev,web,tui]"

# Windows (PowerShell)
python -m venv venv
.\venv\Scripts\Activate.ps1
pip install -e ".[dev,web,tui]"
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
- Displays a live microphone level bar, sync SNR, chunk progress, header/FEC status, and decoded messages/files.
- Automatically saves received messages to `./inbox/messages.jsonl` & `./inbox/messages.txt`, and binary files to `./inbox/files/` (pass `--no-save` to disable).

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

# Decode WAV back to text or binary file (supports mono/stereo and auto-resampling)
acoustic-modem decode-wav message.wav --profile audible-robust -p "secret" -o decoded.txt --save-dir ./inbox
```

### 5. Local-Network Web App (Phone & Laptop Browser UI)
```bash
# Localhost (plain HTTP)
acoustic-modem web

# Local network with microphone access (auto-generates self-signed TLS cert)
acoustic-modem web --host 0.0.0.0 --port 8443 --https --save-dir ./inbox
```
Open the printed URL on your laptop or phone to access the 3-tab UI:
- **Listen & Inbox:** Mic selector, Start/Stop listening, live dBFS bar, multi-chunk progress bar, WAV upload decode, and shared `./inbox` viewer with **Download File** & TXT/JSONL export.
- **Send:** Speaker selector, text or any-file upload (≤ 64 KB), chunk repeat (`1x–3x`), Play Audio, and Download WAV.
- **Chat:** Half-duplex two-way acoustic chat with encrypted nicknames, automatic audio ACK/NACK, and TX self-echo muting.

### 6. Interactive Two-Way Chat (CLI)
```bash
# Laptop A
acoustic-modem chat --name Alice --profile audible-fast --passphrase "shared-secret"

# Laptop B (or open the Chat tab in the Web App on a phone!)
acoustic-modem chat --name Bob --profile audible-fast --passphrase "shared-secret"
```
- Automatically mutes the local microphone while transmitting (+ `0.4 s` reverb cooldown).
- Sends compact header-only audio ACKs (`18 B`) on delivery and selective NACKs for missing chunks, with automatic retry and live `✓ Delivered` / `✗ Unconfirmed` status.

### 7. Rich Terminal UI (TUI Dashboard)
```bash
acoustic-modem tui --name Alice --profile audible-robust --passphrase "shared-secret" --save-dir ./inbox
```
- 3-zone interactive **Textual** dashboard with live microphone dBFS meter, rolling noise-floor estimate, sync SNR, modem state badge, and chunk progress bar.
- Collapsible left settings sidebar (`Ctrl+B`) to hot-switch **Chat / Simplex** mode, audio profile, mic/speaker devices, nickname, and passphrase without restarting.
- Loads persisted `./inbox` history on startup, supports sending files via `/file <path>` or `Ctrl+F`, and toggles verbose link events with `Ctrl+L`.

---

## OS Audio Tips & Single-Device Testing

> **Important (Windows 11 & Linux):** OS-level microphone **Noise Suppression / Voice Clarity / Acoustic Echo Cancellation** often treats FSK tones as background noise and filters them out. On Windows 11, open **Sound Settings → Microphone → Audio Enhancements → Off** for best range.

See [testing.md](testing.md) for single-device speaker→mic tests, Linux PipeWire/PulseAudio virtual loopback, Windows 10/11 `VB-Cable`/`VoiceMeeter`, WAV round-trips, and LAN web testing.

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
- **Framing & FEC (`framing.py`):** Protocol v3 unified chunked transfers up to **64 KB** (text, binary files, and chat), privacy-preserving inner envelope (payload type + sanitized filename/sender + SHA-256 compressed & encrypted once per transfer), `18 B` RS-protected header (recovers up to 4 corrupted bytes), compact ACK/NACK control frames, balanced Reed-Solomon FEC per chunk, matrix byte interleaving, and `TransferAssembler` deduplication.
- **Encryption (`crypto.py`):** Optional AES-256-GCM with `scrypt` key derivation (`16 B salt || 12 B nonce || ciphertext + 16 B tag`).
- **DSP (`dsp.py`):** Causal 4th-order Butterworth bandpass filter, Linear FM sync chirp with gain/phase-invariant Hilbert matched-filter detector, dual-tone FSK demodulator with reverb-tail trimming and ±1 ms clock-drift tracking.
- **Chat ARQ (`chat.py`):** Hardware-independent `ChatSession` managing half-duplex Stop-and-Wait ARQ, automatic ACKs, selective NACK retries, and self-echo filtering.
- **Audio & Storage (`audio_io.py`, `storage.py`):** `sounddevice` I/O, WAV fallback, `StreamingReceiver` state machine, and `MessageStore` (`messages.jsonl`, `messages.txt`, `files/`).

### Running Tests

```bash
pytest -v
```

### Roadmap Docs
- [phases.md](phases.md) — Master 8-phase roadmap (Core v2 + Post-v2 expansions).
- [phase1.md](phase1.md) – [phase8.md](phase8.md) — Detailed blueprints for Phases 1–8.
- [testing.md](testing.md) — Single-device, virtual loopback, WAV, and web testing commands.

---

## Legacy v1 (`main.py`)

[main.py](main.py) is a standalone, zero-dependency Python standard-library BFSK WAV encoder/decoder (`44100 Hz`, `1200 Hz` / `2200 Hz`, `50 ms/bit`, CRC32).

```bash
python main.py encode "Hello, world!" -o message.wav
python main.py encode-file sample.txt -o sample.wav
python main.py decode sample.wav -o decoded.txt
```
