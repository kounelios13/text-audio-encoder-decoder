# Acoustic Modem v2 — Phase 5 Blueprint (Local-Network Web App)

> **Status:** **Completed** — `src/acoustic_modem/web/` (`app.py`, `tls.py`, bundled static UI), `acoustic-modem web` CLI command, and `tests/test_web.py` implemented (`55/55` total tests passing).  
> **Prerequisites:** Core v2 complete (Phases 1–4, 50/50 tests passing, live speaker→mic loopback verified).  
> **Goal of Phase 5:** Provide a local-network web app (launched via `acoustic-modem web`) so any laptop or phone on the LAN can open a browser, click **Listen** to decode & store acoustic messages using its own microphone, or switch to **Send** to transmit text/files over its own speaker.

---

## 1. Agreed Design Decisions

- **Capabilities:** Receiver + Sender in a clean 2-tab UI:
  - **Listen & Inbox tab:** Prominent **Listen / Stop** button, profile & optional passphrase inputs, live mic level bar & status log (`LISTENING`, `SYNC`, `HEADER`, `MESSAGE`, `ERROR`), **Decode WAV** file upload, and live auto-updating **Inbox** with export/download.
  - **Send tab:** Text box + `.txt` file picker (≤ 1,024 UTF-8 bytes), profile & optional passphrase inputs, **Play Audio** button (plays over browser speaker via Web Audio API), and **Download WAV** button.
- **Audio Architecture:** Browser captures/plays audio via Web Audio API (`getUserMedia` with `echoCancellation: false, noiseSuppression: false, autoGainControl: false`) and streams raw PCM chunks over WebSocket to the Python backend, which runs our exact `StreamingReceiver` (DSP + dual-tone FSK + balanced RS-FEC + AES-256-GCM) and `MessageStore`.
  - If the browser's `AudioContext.sampleRate` differs from `48000 Hz` (e.g., `44100 Hz` on some phones/Bluetooth mics), the backend automatically resamples incoming chunks via `scipy.signal.resample_poly`.
- **Stack:** **FastAPI + Uvicorn + bundled Vanilla HTML/CSS/JS** (zero Node.js/npm build step; optional extra `pip install -e ".[web]"` or included in dependencies).
- **HTTPS for LAN Devices:** Plain HTTP by default (`http://localhost:8000`) plus an optional `--https` flag (`https://<lan-ip>:8443`) that auto-generates a self-signed TLS certificate for `localhost` + the host's LAN IP using `cryptography` (no `openssl` binary required on Linux or Windows 10/11).
- **Storage:** Reuses `MessageStore` (`./inbox/messages.jsonl` and `./inbox/messages.txt`) so the CLI and Web App share the exact same inbox.

---

## 2. Deliverables & Layout

```text
src/acoustic_modem/
├── cli.py                       # Add `acoustic-modem web` subcommand
└── web/
    ├── __init__.py
    ├── app.py                   # FastAPI app, REST endpoints, WebSocket /ws/listen
    ├── tls.py                   # Auto-generated self-signed TLS cert via cryptography
    └── static/
        ├── index.html           # Responsive mobile-friendly 2-tab UI (Listen & Send)
        ├── styles.css           # Clean modern dark/light UI with live level meter
        ├── app.js               # Web Audio mic capture, WebSocket client, Send & Inbox
        └── pcm-worklet.js       # AudioWorkletProcessor streaming Float32 PCM frames
tests/
└── test_web.py                  # FastAPI TestClient REST + WebSocket streaming tests
```

---

## 3. Backend API Specification (`src/acoustic_modem/web/app.py`)

### 3.1 REST Endpoints
- `GET /` — Serves `static/index.html`.
- `GET /api/profiles` — Returns available profile names, default profile, and metadata (sample rate, modulation, max payload size).
- `POST /api/encode` — Body: `{ text, profile, passphrase?, amplitude? }` → encodes & modulates via `encode_frame` + `modulate_frame` and returns a `audio/wav` binary response (used by both **Play Audio** and **Download WAV** in the browser).
- `POST /api/decode-wav` — Multipart upload of a `.wav` file + `profile`, optional `passphrase`, `save` flag → decodes via `read_wav` + `decode_audio_buffer`, optionally saves to `MessageStore`, returns `{ text, encrypted, compressed, snr_db, header_errors_corrected, body_errors_corrected, stored }`.
- `GET /api/messages` — Returns all saved messages from `MessageStore.load_all()` (newest first).
- `GET /api/messages/export` — Downloads `messages.txt` (or `?format=jsonl` for `messages.jsonl`).

### 3.2 WebSocket Endpoint (`WS /ws/listen`)
1. Client connects and sends a JSON start frame:
   ```json
   { "type": "start", "profile": "audible-robust", "passphrase": null, "sample_rate": 48000, "save": true }
   ```
2. Client streams binary WebSocket frames containing little-endian `Float32Array` mono PCM chunks from `pcm-worklet.js` (with fallback to `ScriptProcessorNode` if `AudioWorklet` is unavailable).
3. Server resamples chunk if `sample_rate != profile.sample_rate`, feeds `StreamingReceiver.feed(chunk)`, and sends back JSON status/event frames:
   - `{ "type": "level", "dbfs": -38.4 }` (throttled ~5 Hz)
   - `{ "type": "sync", "snr_db": 18.2, "score": 0.45 }`
   - `{ "type": "header", "body_len": 94, "encrypted": true, "compressed": false, "header_fec": 0 }`
   - `{ "type": "message", "record": { ...StoredMessage... } }` (auto-saved to `MessageStore` if `save=true`)
   - `{ "type": "error", "message": "..." }` (non-fatal; listener stays active)

### 3.3 CLI Entrypoint (`acoustic-modem web`)
```bash
# Localhost (plain HTTP)
acoustic-modem web

# LAN access with microphone support (auto-generates self-signed cert in ~/.acoustic_modem/certs/)
acoustic-modem web --host 0.0.0.0 --port 8443 --https --save-dir ./inbox
```
Prints the exact local and LAN URLs on startup so you can open it immediately from a phone or second laptop.

---

## 4. Phase 5 Acceptance Criteria (`tests/test_web.py`)

- `GET /` serves the web UI (`200 OK`) and `GET /api/profiles` lists all 3 profiles.
- `POST /api/encode` → `POST /api/decode-wav` round-trip succeeds for plaintext and encrypted messages, and saves to `MessageStore`.
- `WS /ws/listen` receives chunked `float32` PCM bytes (both `48000 Hz` and `44100 Hz` resampled), emits `sync`, `header`, and `message` JSON events, and persists to `MessageStore`.
- `tls.py` generates a valid self-signed cert + key pair with SANs for `localhost`, `127.0.0.1`, and LAN IP using `cryptography`.
- All existing 50 tests + new `tests/test_web.py` pass cleanly with `pytest -v`.
