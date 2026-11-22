# Acoustic Modem v2 — Phase 4 Blueprint (CLI Application & Real-World Testing)

> **Status:** **Completed** — `cli.py` and `tests/test_cli.py` implemented; `50/50` tests passing (`pytest -v`) and `acoustic-modem` console script verified.  
> **Goal of Phase 4:** Ship the complete `acoustic-modem` CLI for **Linux and Windows 10/11**, completing Core v2 so users can transmit and receive offline text messages over speakers/microphones or WAV files.

---

## 1. Deliverables

1. `src/acoustic_modem/cli.py` — Full `argparse`-based CLI wired to the `acoustic-modem` console script entrypoint in `pyproject.toml`.
2. `tests/test_cli.py` — Automated CLI tests covering `encode-wav`, `decode-wav`, `--file` input, passphrase encryption/decryption, `--save-dir`, and error exit codes (without requiring live audio hardware).
3. Updated `README.md` & `phases.md` — Complete user-facing CLI guide plus Linux (`libportaudio2`, PipeWire virtual loopback) and Windows 10/11 (`VB-Cable`/`VoiceMeeter`, disabling Voice Clarity / Audio Enhancements) setup notes.

---

## 2. CLI Commands (`src/acoustic_modem/cli.py`)

### 2.1 `acoustic-modem devices`
Lists available system audio devices in a clean table showing:
- Device index (`--device <id>`)
- Device name
- Input/output channel counts and default sample rate
- Markers for default input (`[default in]`) and default output (`[default out]`)

### 2.2 `acoustic-modem send`
Encodes text and transmits it live over the speaker:
```bash
acoustic-modem send "Meet at 18:00" --profile audible-robust --passphrase "secret"
acoustic-modem send --file note.txt --profile audible-fast --device 3
```
- Arguments:
  - Positional `text` (optional if `--file` is provided; mutually exclusive)
  - `-f, --file`: Read UTF-8 message from a text file
  - `--profile`: `audible-robust` (default), `audible-fast`, `ultrasonic`
  - `-p, --passphrase`: Optional passphrase for AES-256-GCM encryption
  - `--device`: Output audio device index or name (default: system default)
  - `--amplitude`: Peak output amplitude in `(0.0, 1.0]` (default: `0.8`)
- Output: Prints profile, payload size, encrypted/compressed flags, transmission duration (seconds), and confirmation once playback completes.

### 2.3 `acoustic-modem listen`
Continuously listens on the microphone, displays live status, and auto-saves decoded messages:
```bash
acoustic-modem listen --profile audible-robust --passphrase "secret" --save-dir ./inbox
```
- Arguments:
  - `--profile`: `audible-robust` (default), `audible-fast`, `ultrasonic`
  - `-p, --passphrase`: Optional passphrase for decrypting incoming messages
  - `--device`: Input audio device index or name (default: system default)
  - `--save-dir`: Directory to auto-save `messages.jsonl` and `messages.txt` (default: `./inbox`; `--no-save` disables disk persistence)
  - `--threshold`: Sync chirp correlation threshold (default: `0.16`)
- Live status output:
  - Startup banner with active profile, sample rate, save directory, and a quick tip about disabling OS mic noise suppression / Voice Clarity.
  - Throttled inline input level meter (`[LISTENING] Mic level: -42.1 dBFS`) updated cleanly via `\r`.
  - Event lines:
    - `[SYNC] Chirp detected (SNR: 14.2 dB, score: 0.42)`
    - `[HEADER] Receiving 94 bytes (encrypted=yes, compressed=no, header_fec=0)`
    - `[MESSAGE] ...` (prints decoded text, FEC stats, and saved path)
    - `[ERROR] ...` (prints error without stopping the listener)
  - Clean shutdown on `Ctrl+C`.

### 2.4 `acoustic-modem encode-wav` & `acoustic-modem decode-wav`
Offline WAV export/import (great for single-device testing, phone playback, and debugging):
```bash
acoustic-modem encode-wav "Hello world" -o message.wav --profile audible-robust -p "secret"
acoustic-modem decode-wav message.wav --profile audible-robust -p "secret" --save-dir ./inbox
```
- `encode-wav`: Accepts `text` or `--file`, `--profile`, `-p/--passphrase`, `-o/--output` (default: `message.wav`).
- `decode-wav`: Accepts `wav` path, `--profile`, `-p/--passphrase`, optional `-o/--output` text file, and optional `--save-dir`.

---

## 3. Verification & Acceptance Criteria

1. **Automated Tests (`pytest -v`):**
   - All Phase 1–3 tests + new `tests/test_cli.py` pass (`encode-wav` → `decode-wav` round-trip, `--file`, encrypted round-trip, wrong passphrase returns non-zero exit code, `--save-dir` persists to `messages.jsonl`/`messages.txt`).
2. **Manual Single-Device Verification:**
   - `acoustic-modem --help` and `acoustic-modem devices` run cleanly.
   - `acoustic-modem encode-wav` + `acoustic-modem decode-wav` round-trip succeeds from the shell.
   - Optional live check via PipeWire `module-null-sink` (Linux) or `VB-Cable` (Windows 10/11) running `listen` and `send` in two terminals.
