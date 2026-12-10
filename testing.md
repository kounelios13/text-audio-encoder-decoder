# Acoustic Modem v2 — Testing Guide

Quick reference commands for testing `acoustic-modem` on one or two devices (Linux & Windows 10/11).

Activate your virtual environment first:
```bash
# Linux / macOS
source venv/bin/activate

# Windows (PowerShell)
.\venv\Scripts\Activate.ps1
```

---

## 1. Automated Test Suite (Unit + `pyroomacoustics` 3D Room Sim)

```bash
pytest -v
```
Runs all 50 tests: crypto, framing/FEC, CLI, streaming receiver, WAV resampling, AWGN/pink noise, ±100 ppm clock drift, 150 ms burst-noise claps, and 3D reverberant room simulations (1 m, 2 m, and 4.5 m).

---

## 2. Live Single-Device Test (Speaker → Microphone, 2 Terminals)

Check available audio devices first if you want to pick a specific speaker/mic (`--device <id>`):
```bash
acoustic-modem devices
```

### Terminal 1 — Start the Receiver
```bash
acoustic-modem listen --profile audible-fast --passphrase "test-key" --save-dir ./inbox
```

### Terminal 2 — Send Inline Text
```bash
acoustic-modem send "Live single-device loopback test!" --profile audible-fast --passphrase "test-key" --amplitude 0.4
```

### Terminal 2 — Send a `.txt` File (up to 1,024 UTF-8 bytes)
```bash
acoustic-modem send --file sample.txt --profile audible-robust --passphrase "test-key" --amplitude 0.4
```
*(Make sure both terminals use the same `--profile` and `--passphrase`!)*

Decoded messages are printed live and auto-saved to:
- `./inbox/messages.txt` (human-readable log)
- `./inbox/messages.jsonl` (structured JSON lines with SNR & FEC stats)

---

## 3. Silent Virtual Audio Loopback (No Speakers/Mic Needed)

### Linux (PipeWire / PulseAudio)
1. Create a virtual audio sink:
   ```bash
   pactl load-module module-null-sink sink_name=virtual_air
   ```
2. Find the device IDs (`acoustic-modem devices`) or route visually with **qpwgraph** / **Helvum** (PipeWire) or **pavucontrol** (PulseAudio):
   - Point `send` output to `virtual_air`.
   - Point `listen` input to `virtual_air.monitor`.
3. Remove the virtual sink when finished:
   ```bash
   pactl unload-module module-null-sink
   ```

### Windows 10/11
- Install **VB-Cable** (free) and route `send` to `CABLE Input` and `listen` to `CABLE Output`.
- Or use **VoiceMeeter** (free) to mix `send` audio + a background noise track into a single virtual mic input.

---

## 4. Offline WAV Round-Trip & Phone-as-Sender Test

### Encode inline text or a `.txt` file to WAV
```bash
# From inline text
acoustic-modem encode-wav "Hello world" -o message.wav --profile audible-robust --passphrase "test-key"

# From a .txt file
acoustic-modem encode-wav --file sample.txt -o message.wav --profile audible-robust --passphrase "test-key"
```

### Decode a WAV file directly
```bash
acoustic-modem decode-wav message.wav --profile audible-robust --passphrase "test-key" -o decoded.txt --save-dir ./inbox
```

### Phone-as-Sender Over Air (Simulates Two Devices)
1. Generate `message.wav` with `encode-wav` above.
2. Copy `message.wav` to your phone and play it from 2–5 m away while your laptop runs:
   ```bash
   acoustic-modem listen --profile audible-robust --passphrase "test-key" --save-dir ./inbox
   ```

---

## 5. Local-Network Web App Testing (Browser / Phone ↔ Laptop)

### Localhost (Single Machine)
```bash
acoustic-modem web --save-dir ./inbox
```
Open `http://127.0.0.1:8000` in your browser. Click **Start Listening** on the **Listen & Inbox** tab, then send a message from a second terminal (`acoustic-modem send ...`) or from the **Send** tab.

### LAN / Phone Testing (HTTPS Required for Browser Mic)
```bash
acoustic-modem web --host 0.0.0.0 --port 8443 --https --save-dir ./inbox
```
1. Open the printed `https://<your-lan-ip>:8443` URL on your phone or second laptop.
2. Accept the one-time self-signed certificate browser warning so the browser enables microphone access (`getUserMedia`).
3. Click **Start Listening** on one device and **Send → Play Audio** (or `acoustic-modem send`) on the other.

---

## 6. High-Throughput OFDM Large-File Testing (5–10+ MB, Protocol v4)

### Offline 5 MB+ Streaming WAV Round-Trip (`ofdm-cable`)
```bash
# Encode a 5 MB+ binary file in constant RAM
acoustic-modem encode-wav --file big_archive.zip --profile ofdm-cable --passphrase "test-key" -o big.wav

# Stream-decode in bounded RAM with SQLite checkpoint support
acoustic-modem decode-wav big.wav --profile ofdm-cable --passphrase "test-key" --save-dir ./inbox -o recovered.zip
```

### Two-Way Superframe Windowed ARQ (`--arq`)
```bash
# Terminal 1 (Receiver with automatic window ACK / bitmap NACK replies)
acoustic-modem listen --profile ofdm-cable --arq --passphrase "test-key" --save-dir ./inbox

# Terminal 2 (Sender with selective missing-chunk retransmission)
acoustic-modem send --file big_archive.zip --profile ofdm-cable --arq --passphrase "test-key"
```

### Resumable Checkpoints & Manual Selective Resume
```bash
# List incomplete transfers and missing chunk specs
acoustic-modem transfers --save-dir ./inbox

# Re-transmit only missing chunks from an interrupted transfer
acoustic-modem send --file big_archive.zip --profile ofdm-cable --transfer-id A1B2C3D4 --chunks 12-18,44
```

---

## 7. Audio Tips for Best Range (2–5+ m)

- **Windows 11:** Go to **Settings → System → Sound → Microphone → Audio Enhancements** and turn it **Off** (Voice Clarity / noise suppression can filter out FSK tones).
- **Linux:** Disable PipeWire/PulseAudio echo-cancellation or noise-suppression filters on the active mic if SNR looks low.
- **Profiles:** Use `audible-robust` (default) for noisy or 2–5 m rooms, `audible-fast` for quiet close-range tests, and `ultrasonic` for near-inaudible short-range tests (< 1.5 m, hardware-dependent).
