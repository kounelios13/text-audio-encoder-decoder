# ADR-0005: Local-Network Web App with Server-Side Python DSP over WebSocket & Auto-Generated TLS

- **Status:** Accepted
- **Date:** 2026-11-22 (Phase 5)

## Context

Users often want to receive or send acoustic messages from a phone or second laptop on the same local network without installing Python, PortAudio, or CLI tools on that device. However, reimplementing the full DSP, balanced Reed-Solomon FEC, interleaving, and `scrypt`/AES-256-GCM stack in JavaScript/WebAssembly would duplicate complex signal-processing code and risk subtle wire-format drift. Furthermore, modern browsers block `navigator.mediaDevices.getUserMedia` (microphone access) on non-`localhost` LAN IPs unless served over HTTPS.

## Decision

1. **Server-side DSP with thin browser audio client (`src/acoustic_modem/web/`):**
   - Serve a zero-build **FastAPI + Uvicorn + Vanilla HTML/CSS/JS** web app via `acoustic-modem web` (packaged as optional extra `.[web]`).
   - Browser captures raw mono `Float32Array` PCM via Web Audio API (`AudioWorklet` in `pcm-worklet.js`, with `echoCancellation: false, noiseSuppression: false, autoGainControl: false` and `ScriptProcessorNode` fallback) and streams binary PCM frames over WebSocket (`/ws/listen`, and `/ws/chat` in Phase 7) to the Python backend.
   - Backend automatically resamples incoming browser audio (`resample_poly`) when client `AudioContext.sampleRate != 48000 Hz` (common on phones/Bluetooth headsets) and feeds the exact same `StreamingReceiver` and `MessageStore` used by the CLI.
   - Sending encodes on the server (`POST /api/encode`, `POST /api/encode-file`) and returns `audio/wav` for browser playback or WAV download.
2. **Zero-dependency self-signed TLS (`src/acoustic_modem/web/tls.py`):**
   - Provide `--https` on `acoustic-modem web` to auto-generate a self-signed X.509 certificate (with SANs for `localhost`, `127.0.0.1`, and the detected LAN IP) using the existing `cryptography` library—requiring no external `openssl` binary on Linux or Windows 10/11.

## Alternatives Considered

- **Porting DSP/FEC/crypto to JavaScript or Pyodide/WASM:** Eliminates WebSocket streaming, but duplicates the entire modem stack or imposes multi-megabyte WASM startup latency on mobile browsers.
- **React / Vite / Node.js frontend:** Adds a Node toolchain and build step to a pure-Python repository for a 3-tab utility UI.
- **Requiring users to manually generate TLS certs with `openssl` / `mkcert`:** High friction on Windows 10/11 and offline LANs.

## Consequences

- **Positive:** Single source of truth for DSP, framing, encryption, and inbox persistence (`./inbox`) across CLI, TUI, and Web App.
- **Positive:** Works immediately on phones and laptops over LAN with zero client installation and zero Node.js build dependencies.
- **Negative:** Requires LAN connectivity between the browser device and the Python host during live streaming, and first-time `--https` visitors must accept the self-signed certificate warning in their browser.

## References

- [src/acoustic_modem/web/app.py](../../src/acoustic_modem/web/app.py)
- [src/acoustic_modem/web/tls.py](../../src/acoustic_modem/web/tls.py)
- [src/acoustic_modem/web/static/pcm-worklet.js](../../src/acoustic_modem/web/static/pcm-worklet.js)
- [tests/test_web.py](../../tests/test_web.py)
- [phase5.md](../../phase5.md)
