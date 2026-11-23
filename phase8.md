# Acoustic Modem — Phase 8 Blueprint (Rich Terminal UI / TUI)

> **Status:** **Completed** — `src/acoustic_modem/tui.py` (`AcousticModemApp`, `TuiConfig`, `NoiseFloorTracker`, `SendFileModal`), `acoustic-modem tui` CLI subcommand, optional `.[tui]` extra (`textual`), and `tests/test_tui.py` implemented (`71/71` total tests passing).  
> **Prerequisites:** Phases 1–7 complete (`65/65` tests passing).  
> **Goal of Phase 8:** Upgrade the CLI experience into an interactive **Textual** terminal dashboard (`acoustic-modem tui`) with live microphone level, noise-floor & sync SNR telemetry, runtime profile/device/mode switching, persistent `MessageStore` history, two-way half-duplex Chat + Simplex modes, and inline text & file sending.

---

## 1. Agreed Design Decisions

- **Framework & Packaging:** Built with **Textual** (`textual>=0.80.0`) as an optional extra in `pyproject.toml` (`pip install -e ".[tui]"`), matching `.[web]` so core CLI dependencies stay lightweight. Running `acoustic-modem tui` without `textual` installed prints a clear install hint.
- **CLI Entrypoint & Operating Modes:**
  - Dedicated `acoustic-modem tui` subcommand (keeping `listen`, `send`, and `chat` lightweight and scriptable).
  - Unified **Chat** (default: half-duplex two-way ACK/NACK ARQ via `ChatSession`) and **Simplex** (one-way listen & broadcast without ACK) mode toggle.
- **3-Zone Dashboard Layout & Telemetry:**
  - **Top Telemetry Bar:** Live microphone input dBFS meter, rolling noise-floor estimate (20th percentile of recent RMS readings), last sync SNR, modem state badge (`LISTENING`, `SYNC`, `HEADER`, `BODY`, `TX`, `COOLDOWN`, `STOPPED`), and active multi-chunk progress bar.
  - **Collapsible Left Settings Sidebar (`Ctrl+B`):** Profile selector (`audible-robust`, `audible-fast`, `ultrasonic`), Mode selector (`Chat` / `Simplex`), Input Mic & Output Speaker selectors, Nickname & Passphrase inputs + **Apply** button, and **Start/Stop Listening** toggle.
  - **Main Message Pane + Inline Compose Bar:** Scrollable message history with badges (encryption lock, FEC corrected bytes, SNR, chunk count, and Chat delivery state `Sending…` / `Waiting ACK…` / `✓ Delivered` / `✗ Unconfirmed`), inline dimmed system notices for link events (`Ctrl+L` toggles verbose link events), plus bottom compose bar with text input, **Send**, and **Send File** modal.
- **Audio Lifecycle & Runtime Reconfiguration:**
  - Auto-starts microphone listening on launch (falling back gracefully to `STOPPED` with an error notice if no mic/PortAudio is available so the user can still inspect inbox history or pick another device).
  - Hot-reloads the capture stream and modem session immediately on profile, audio device, or mode change, and via **Apply** for passphrase/nickname changes.
  - Half-duplex self-echo muting during TX + `0.40 s` room reverb cooldown.
- **Inbox & File Transfers:**
  - Loads recent persisted records from `MessageStore` (`--save-dir`, default `./inbox`) on startup and auto-saves new incoming messages/files (unless `--no-save`).
  - Supports sending arbitrary files (≤ 64 KB) via `/file <path>` in the compose box or the **Send File** modal (`Ctrl+F`), plus `/clear` and `/quit` commands.

---

## 2. Architecture (`src/acoustic_modem/tui.py`)

### 2.1 `TuiConfig` & `AudioBackend` Abstraction
To keep the TUI 100% testable without physical audio hardware (via Textual's headless `app.run_test()` Pilot):
- `TuiConfig` dataclass holds initial CLI/runtime settings (`profile_name`, `mode`, `sender_name`, `passphrase`, `input_device`, `output_device`, `save_dir`, `no_save`, `amplitude`, `max_retries`, `ack_timeout`, `sync_threshold`, `auto_listen`).
- `AudioBackend` protocol/default implementation wraps `list_audio_devices()`, `play_audio()`, and `sounddevice.InputStream` capture; tests can inject a lightweight mock backend to feed synthetic acoustic waveforms and assert transmitted waveforms without PortAudio!

### 2.2 Telemetry Tracking (`NoiseFloorTracker`)
- Maintains a bounded rolling window of recent RMS dBFS samples (e.g., last 60 readings) and computes an estimated ambient noise floor (20th percentile), live input dBFS, peak hold, and estimated live SNR delta alongside the last chirp sync SNR.

### 2.3 Textual App (`AcousticModemApp`)
- **Keybindings:**
  - `Ctrl+B` — Toggle settings sidebar
  - `Ctrl+L` — Toggle verbose link events (sync, header, ACK/NACK, chunk notices)
  - `Ctrl+F` — Open **Send File** modal
  - `Ctrl+R` — Start / Stop listening
  - `Ctrl+Q` — Quit
- **Thread Safety:** Background microphone capture & playback worker threads marshal all UI updates onto the Textual event loop via `app.call_from_thread(...)`.

---

## 3. Acceptance Criteria (`tests/test_tui.py`)

- Headless Textual `Pilot` tests (no audio hardware required):
  - App launches, renders telemetry bar, settings sidebar, and loads pre-existing `MessageStore` records.
  - Live telemetry updates (dBFS bar, noise floor, state badge, chunk progress) reflect fed audio and receiver events.
  - Receiving an acoustic waveform in Chat mode decodes the message, renders it with badges, saves it to `MessageStore`, and transmits a compact audio ACK.
  - Sending a text message in Chat mode transmits audio, transitions through `Waiting ACK…` → `✓ Delivered` upon receiving a simulated peer ACK.
  - Sending a text message and file (`/file <path>`) in Simplex mode transmits valid decodable waveforms without requiring ACK.
  - Hot-reloading profile, mode, and passphrase/nickname updates the active session cleanly.
  - Keyboard shortcuts (`Ctrl+B` sidebar toggle, `Ctrl+L` verbose toggle, `Ctrl+F` file modal) work as expected.
  - CLI `acoustic-modem tui --help` exposes all documented flags; all existing 65 tests continue to pass.
