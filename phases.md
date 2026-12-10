# Acoustic Modem — Master Phase Roadmap

This document tracks all phases of the **Acoustic Modem** project:
- **Core v2 (Phases 1–4):** Production-ready Python simplex (one-way) laptop-to-laptop offline communicator for Linux and Windows 10/11, engineered for noisy 2–5+ m rooms.
- **Post-v2 Expansions (Phases 5–9):** Local-network web app, file transfer, two-way chat, rich TUI, and high-throughput OFDM large-file profiles (5–10+ MB).

> **Legacy Reference:** `main.py` (v1 standalone stdlib WAV encoder/decoder) is kept untouched as a reference.

---

## Summary Table

| Phase | Track | Focus | Status | Spec Doc |
| --- | --- | --- | --- | --- |
| **Phase 1** | Core v2 | Scaffold, Audio Profiles, Framing, Balanced RS-FEC, Interleaving & AES-256-GCM | **Completed** (20 tests) | [phase1.md](phase1.md) |
| **Phase 2** | Core v2 | DSP Engine (Bandpass, Chirp Sync, Dual-Tone FSK) & `pyroomacoustics` 3D Room Sim | **Completed** (38 tests) | [phase2.md](phase2.md) |
| **Phase 3** | Core v2 | Cross-Platform Audio I/O (`sounddevice`), WAV Fallback, Streaming Receiver & Storage | **Completed** (47 tests) | [phase3.md](phase3.md) |
| **Phase 4** | Core v2 | CLI (`send`, `listen`, `devices`, `encode-wav`, `decode-wav`) & Field Testing | **Completed** (50 tests) | [phase4.md](phase4.md) |
| **Phase 5** | Post-v2 | Local-Network Web App (Receiver UI with Listen Button & Message Storage) | **Completed** (55 tests) | [phase5.md](phase5.md) |
| **Phase 6** | Post-v2 | Multi-Packet Chunking & Arbitrary File Transfer (> 1 KB payloads) | **Completed** (60 tests) | [phase6.md](phase6.md) |
| **Phase 7** | Post-v2 | Interactive Two-Way Chat (Half-Duplex, Audio ACK/NACK & Auto-Retry) | **Completed** (65 tests) | [phase7.md](phase7.md) |
| **Phase 8** | Post-v2 | Rich Terminal UI (TUI with Live Audio Level, SNR & Message History) | **Completed** (71 tests) | [phase8.md](phase8.md) |
| **Phase 9** | Post-v2 | High-Throughput OFDM Profiles & Protocol v4 (5–10+ MB Resumable File Transfers) | **Completed** (125 tests) | [phase9.md](phase9.md) |

---

## Core v2 (Phases 1–4)

### Phase 1 — Scaffold, Profiles, Framing, FEC & Encryption *(Completed)*
- **Goal:** Build the hardware-independent data, error-correction, and security foundation.
- **Deliverables:**
  - `pyproject.toml` (Python 3.10+, cross-platform Linux & Windows 10/11 deps).
  - `src/acoustic_modem/profiles.py` (`audible-robust`, `audible-fast`, `ultrasonic` at 48 kHz).
  - `src/acoustic_modem/crypto.py` (optional AES-256-GCM + `scrypt` passphrase encryption).
  - `src/acoustic_modem/framing.py` (v2 header with RS-FEC, smart `zlib`, balanced multi-block Reed-Solomon FEC, zero-padding matrix byte interleaving).
  - `tests/test_crypto.py`, `tests/test_framing.py`.
- **Exit Criteria:** 20/20 unit tests passing, including header FEC recovery (up to 3 bytes) and 40-byte contiguous burst-error recovery.

### Phase 2 — Physical-Layer DSP Engine & 3D Room Simulation *(Completed)*
- **Goal:** Build an acoustic PHY capable of surviving real 2–5 m noisy, reverberant rooms and laptop clock drift.
- **Deliverables:**
  - `src/acoustic_modem/dsp.py`:
    - Causal 4th-order Butterworth bandpass filter.
    - Linear FM sync chirp + gain/phase-invariant normalized FFT matched-filter detector (Hilbert analytic envelope).
    - **2x dual-tone frequency diversity** FSK modulator & demodulator (eliminates room multipath comb-filtering notches).
    - Guard intervals, leading-edge reverb-tail trimming, and periodic ±1 ms clock-drift tracking.
  - `tests/test_channel_sim.py` (clean loopback, AWGN/pink noise, ±100 ppm clock drift, 150 ms burst-noise clap, and `pyroomacoustics` 3D rooms at 1 m, 2 m, and 4.5 m).
- **Exit Criteria:** 38/38 tests passing, including 4.5 m reverberant room (`rt60 = 0.55 s`, `+3 dB` SNR) and zero false positives on 5 s of noise/silence.

### Phase 3 — Cross-Platform Audio I/O, Streaming Receiver & Storage *(Completed)*
- **Goal:** Connect the DSP engine to live microphones/speakers and disk storage while keeping the streaming logic 100% testable without hardware.
- **Deliverables:**
  - `src/acoustic_modem/audio_io.py`:
    - `sounddevice` device listing, blocking speaker playback, and non-blocking `InputStream` capture queue.
    - WAV read/write fallback (stereo downmix + resampling).
    - `StreamingReceiver` state machine (`LISTENING -> HEADER_WAIT -> BODY_WAIT`) with persistent causal SOS filter state, rolling chirp detection, and live audio level reporting.
  - `src/acoustic_modem/storage.py`: Auto-save decoded messages + metadata (timestamp, profile, SNR, FEC stats, encryption flag) to `messages.jsonl` and `messages.txt`.
  - `tests/test_audio_and_storage.py`.
- **Exit Criteria:** All unit tests pass, including chunk-by-chunk streaming with back-to-back messages, boundary-straddling chirps, and recovery after corrupted frames.

### Phase 4 — CLI Application & Real-World Field Testing *(Completed)*
- **Goal:** Ship a complete, user-friendly CLI tool ready for daily offline use on Linux and Windows 10/11.
- **Deliverables:**
  - `src/acoustic_modem/cli.py` (`acoustic-modem` console entrypoint):
    - `devices` — list input/output audio devices and defaults.
    - `send` — encode & transmit text (or `--file`) over speaker with `--profile`, `--passphrase`, `--device`.
    - `listen` — continuous microphone listener with live status (input level, sync SNR, decode progress, FEC stats) and `--save-dir` auto-save.
    - `encode-wav` / `decode-wav` — offline WAV export/import for testing and phone playback.
  - Final `README.md` with Linux (`libportaudio2`, PipeWire virtual loopback) and Windows 10/11 (`VB-Cable`/`VoiceMeeter`, disabling Voice Clarity / Audio Enhancements) guides.
- **Exit Criteria:** Verified end-to-end via single-device virtual loopback (PipeWire / VB-Cable), single-laptop real-air / phone playback, and (when available) two-laptop Linux ↔ Windows 10/11 tests at 1–5 m.

---

## Post-v2 Expansions (Phases 5–9)

### Phase 5 — Local-Network Web App (Receiver & Sender UI) *(Completed)*
- **Goal:** Allow a receiver device (laptop or phone on a local network) to open a simple web page, press a **"Listen"** button, decode incoming acoustic messages via the browser microphone, and store received messages.
- **Key Components:**
  - Lightweight local backend (e.g., FastAPI) serving a clean HTML/JS frontend.
  - Browser microphone capture via Web Audio API (`AudioWorklet`) streaming PCM chunks over WebSocket to `StreamingReceiver` (reusing the exact Python DSP/framing stack from Phases 1–3).
  - Web inbox view backed by `MessageStore` (list, search, export received messages).
  - Note: Local HTTPS (self-signed cert or `localhost`) is required by browsers to grant microphone permission over LAN.

### Phase 6 — Multi-Packet Chunking & Arbitrary File Transfer *(Completed)*
- **Goal:** Lift the 1 KB text limit to support larger text documents and arbitrary binary files.
- **Key Components:**
  - Segmented packet header (`message_id`, `chunk_index`, `total_chunks`, optional filename/MIME metadata).
  - Receiver-side chunk reassembly buffer with progress display and per-chunk FEC + whole-file SHA-256 verification.

### Phase 7 — Interactive Two-Way Chat (Half-Duplex) *(Completed)*
- **Goal:** Enable two devices to hold a live offline back-and-forth conversation over air.
- **Key Components:**
  - Node/device IDs and half-duplex turn-taking (mute local receiver while transmitting to avoid self-echo).
  - Short audio ACK/NACK frames with automatic retransmission on failed packets.

### Phase 8 — Rich Terminal UI (TUI) *(Completed)*
- **Goal:** Upgrade the CLI listener/sender into an interactive terminal dashboard (`textual` or `rich`).
- **Key Components:**
  - Live audio input meter & noise-floor/SNR bar.
  - Interactive profile & audio device selector.
  - Scrollable message history pane with encryption/FEC badges and inline compose box.

### Phase 9 — High-Throughput OFDM Profiles & Protocol v4 (5–10+ MB File Transfers) *(Completed)*
- **Goal:** Enable reliable **5–10+ MB** file transfers (up to 32 MB default cap) across both over-the-air and direct cable/loopback/WAV links while keeping all existing FSK / Protocol v3 profiles 100% backward-compatible.
- **Key Components:**
  - Three new 48 kHz OFDM profiles in `src/acoustic_modem/profiles.py` & `ofdm.py`: `ofdm-air-robust` (QPSK, ~8.2 kbps net), `ofdm-air-fast` (16-QAM, ~29.8 kbps net), and `ofdm-cable` (64-QAM, ~85.8 kbps net; ~8 min for 5 MB / ~16 min for 10 MB incompressible).
  - Protocol v4 framing (`32 B` RS+CRC16 QPSK-protected header, 32-bit transfer/chunk IDs, upfront periodic Manifest, 2–8 KB chunks, smart per-chunk compression, per-chunk AES-256-GCM AEAD, vectorized GF(256) RS syndrome fast path).
  - Constant-memory streaming WAV/audio TX & RX, stdlib `sqlite3` resumable disk checkpoints (`CheckpointStore`), and optional two-way superframe windowed ARQ (`FileTransferSession`).
  - Full-stack integration across CLI (`--arq`, `transfers` subcommand, streaming progress), Web App (streaming WAV upload/download & resumable transfer list), and TUI, verified with `pyroomacoustics` and 5 MB+ end-to-end tests. See [phase9.md](phase9.md).
