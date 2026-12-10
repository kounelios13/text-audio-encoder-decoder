# Text-to-Audio Encoder & Decoder (`acoustic-modem`)

An offline laptop-to-laptop text & file communication tool for **Linux** and **Windows 10/11**, engineered for noisy rooms (2–5+ m).

- **v2 (`src/acoustic_modem/`)** — *Phases 1–9 complete (Protocols v3 & v4)*: Dual-tone frequency-diversity FSK, parallel multi-tone MFSK (`audible-turbo`, `audible-ultra`), and **high-throughput OFDM** profiles (`ofdm-air-robust`, `ofdm-air-fast`, `ofdm-cable` for **5–10+ MB** files up to **32 MB**), Linear FM chirp sync, Protocol v4 upfront Manifest + per-chunk AES-256-GCM AEAD + smart compression, constant-memory streaming WAV/audio I/O, SQLite WAL resumable disk checkpoints (`acoustic-modem transfers`), optional two-way superframe windowed ARQ (`--arq`), interactive two-way half-duplex chat, rich Textual TUI dashboard (`acoustic-modem tui`), and local-network web app (FastAPI + WebSocket + streaming WAV with `--https` LAN support).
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

# Any text or binary file (<= 64 KB on FSK/MFSK, up to 32 MB on OFDM profiles)
acoustic-modem send --file photo.png --profile audible-turbo --repeat 2 --passphrase "shared-secret"

# Large 5–10+ MB file over AUX cable / loopback / WAV (Protocol v4 OFDM + optional two-way ARQ)
acoustic-modem send --file archive.zip --profile ofdm-cable --arq --passphrase "shared-secret"
```

### 3b. Resumable Large-File Checkpoints (`transfers`)
```bash
# Inspect incomplete Protocol v4 transfers & copy-pasteable resume commands
acoustic-modem transfers --save-dir ./inbox

# Manually re-send only missing chunks from a previous transfer
acoustic-modem send --file archive.zip --profile ofdm-cable --transfer-id A1B2C3D4 --chunks 7-12,45

# Prune stale incomplete checkpoints older than 7 days
acoustic-modem transfers --save-dir ./inbox --prune --older-than-days 7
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

| Profile | Modulation | Band / Tones | Symbol + Guard | RS Parity (`nsym`) | Chunk Size | Effective Rate (10 KB) | Best Use Case |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `audible-robust` *(default)* | Dual-tone 4-FSK | `1.15–3.0 kHz` (4 pairs) | `60 ms + 20 ms` | `64` (32 B/block) | `191 B` | `~2.2 B/s` (~76 min) | Noisy rooms, 2–5+ m |
| `audible-fast` | Dual-tone 4-FSK | `1.5–4.05 kHz` (4 pairs) | `30 ms + 10 ms` | `32` (16 B/block) | `191 B` | `~4.9 B/s` (~34 min) | Quiet / close range (legacy 4-FSK) |
| `audible-turbo` | 6-band 16-FSK (`mfsk`) | `1.2–6.9 kHz` (96 tones, 3 B/sym) | `26 ms + 14 ms` | `64` (32 B/block) | `382 B` | `~51 B/s` (~3m 15s) | Fast transfers, normal rooms 1–2 m |
| `audible-ultra` | 12-band 16-FSK (`mfsk`) | `1.0–12.9 kHz` (192 tones, 6 B/sym) | `20 ms + 4 ms` | `24` (12 B/block) | `924 B` | `~206 B/s` (~49 s) | Maximum speed, close/quiet or WAV |
| `ultrasonic` | Dual-tone 2-FSK | `17.4–18.9 kHz` (2 pairs) | `60 ms + 20 ms` | `64` (32 B/block) | `191 B` | `~1.1 B/s` (~2.5 hr) | Near-inaudible, short range |
| `ofdm-air-robust` | OFDM QPSK + Viterbi 1/2 | `0.5–11.5 kHz` (`N=4096`, 812 data) | `85.3 ms + 32.0 ms CP` | `32` + inner K=5 | `2,048 B` | `~5.4 kbps` (up to 32 MB) | Large files over air, rooms 1–3 m |
| `ofdm-air-fast` | OFDM 16-QAM + Viterbi 2/3 | `0.6–15.0 kHz` (`N=4096`, 1078 data) | `85.3 ms + 32.0 ms CP` | `32` + inner K=5 | `4,096 B` | `~18.8 kbps` (up to 32 MB) | Large files over air, close 0.3–1 m |
| `ofdm-cable` | OFDM 64-QAM | `0.56–20.1 kHz` (`N=1024`, 364 data) | `21.3 ms + 1.33 ms CP` | `16` (8 B/block) | `8,192 B` | `~75+ kbps` (5 MB ~9 min) | 3.5 mm AUX / loopback / offline WAV |

### Protocol & DSP Stack
- **Framing & FEC (`framing.py`, `framing_v4.py`, `fec.py`):** Protocol v3 unified chunked transfers up to **64 KB** (FSK/MFSK) and **Protocol v4** chunked transfers up to **32 MB** (OFDM) with 32-bit transfer/chunk IDs, upfront periodic Manifest, smart per-chunk compression, `32 B` RS+CRC16 QPSK-protected headers, vectorized NumPy GF(256) RS fast path, and compact windowed bitmap NACKs.
- **Encryption (`crypto.py`):** Optional AES-256-GCM with `scrypt` key derivation (whole-stream in v3; per-transfer `SessionCipher` + deterministic chunk nonces & AAD in v4 so wrong passphrases fail immediately on packet 0).
- **DSP & OFDM PHY (`dsp.py`, `ofdm.py`):** Causal 4th-order Butterworth bandpass filter, Linear FM sync chirp with gain/phase-invariant Hilbert matched-filter detector, dual-tone FSK / parallel MFSK demodulators, and real-baseband OFDM (`irfft`) with antipodal training sync, MRC header diversity, comb-pilot CPE/SFO tracking with windowed-sinc ±100 ppm resampling, and K=5 CSI-weighted soft Viterbi inner FEC for reverberant air links.
- **Resumable Checkpoints & ARQ (`checkpoints.py`, `file_arq.py`, `chat.py`):** Crash-safe SQLite WAL checkpoint store (`<save_dir>/.transfers/checkpoints.db`) with constant-memory streaming finalization, superframe windowed ARQ (`FileTransferSession` / `FileTransferResponder`), and half-duplex Stop-and-Wait chat (`ChatSession`).
- **Audio & Storage (`audio_io.py`, `storage.py`):** `sounddevice` I/O, constant-memory streaming WAV/audio TX & RX (`iter_modulate_v4`, `play_audio_stream`, `write_wav_stream`, `decode_wav_stream`), `StreamingReceiver` state machine, and `MessageStore` (`messages.jsonl`, `messages.txt`, `files/`).

### Running Tests

```bash
pytest -v
```

### Roadmap & Architecture Docs
- [docs/adr/README.md](docs/adr/README.md) — Architecture Decision Records (ADRs 0001–0009).
- [phases.md](phases.md) — Master 9-phase roadmap (Core v2 + Post-v2 expansions).
- [phase1.md](phase1.md) – [phase9.md](phase9.md) — Detailed blueprints for Phases 1–9.
- [testing.md](testing.md) — Single-device, virtual loopback, WAV, and web testing commands.

---

## Legacy v1 (`main.py`)

[main.py](main.py) is a standalone, zero-dependency Python standard-library BFSK WAV encoder/decoder (`44100 Hz`, `1200 Hz` / `2200 Hz`, `50 ms/bit`, CRC32).

```bash
python main.py encode "Hello, world!" -o message.wav
python main.py encode-file sample.txt -o sample.wav
python main.py decode sample.wav -o decoded.txt
```
