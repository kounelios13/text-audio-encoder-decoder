# ADR-0008: Rich Terminal UI (`textual`) with Optional Packaging & Injectable `AudioBackend`

- **Status:** Accepted
- **Date:** 2026-11-23 (Phase 8)

## Context

The plain CLI commands (`listen`, `send`, `chat`) are great for scripting and headless usage, but interactive room operation benefits from a single dashboard showing live microphone level, ambient noise floor, sync SNR, modem state, multi-chunk progress, scrollable message history, and runtime profile/device/passphrase switching without restarting the process. At the same time, adding heavy TUI dependencies should not bloat minimal CLI installs, and the TUI must be fully automated-testable in CI without audio hardware.

## Decision

1. **Dedicated `acoustic-modem tui` subcommand with optional `.[tui]` extra:**
   - Build the interactive dashboard (`src/acoustic_modem/tui.py`) using **Textual** (`textual>=0.80.0`), declared under `[project.optional-dependencies].tui` in `pyproject.toml` (mirroring `.[web]`).
   - Keep `listen`, `send`, and `chat` untouched and scriptable; print a clear install hint if `textual` is missing.
2. **Unified Chat + Simplex 3-zone dashboard:**
   - **Top telemetry bar:** Live dBFS meter, `NoiseFloorTracker` (rolling 20th-percentile ambient noise-floor estimate), sync SNR, modem state badge (`LISTENING`, `SYNC`, `HEADER`, `BODY`, `TX`, `COOLDOWN`, `STOPPED`), and chunk progress bar.
   - **Collapsible left settings sidebar (`Ctrl+B`):** Hot-reloadable Profile, Mode (`Chat` / `Simplex`), Input Mic, Output Speaker, Nickname, Passphrase, and Start/Stop Listening controls.
   - **Main feed + compose bar:** Pre-populated from `MessageStore`, inline text & file sending (`/file <path>` or `Ctrl+F` modal), and toggleable verbose link notices (`Ctrl+L`).
3. **Injectable `AudioBackend` Protocol for headless testing:**
   - Abstract `list_devices`, `play`, and `open_input_stream` behind an `AudioBackend` protocol (`DefaultAudioBackend` uses `sounddevice`).
   - Background audio capture/playback threads marshal UI updates safely via `app.call_from_thread(...)`.
   - Tests (`tests/test_tui.py`) inject a mock backend into Textual's headless `app.run_test()` Pilot to verify live audio reception, auto-ACK, simplex file transfer, and hot-reload end-to-end without PortAudio.

## Alternatives Considered

- **Python `curses` or `rich.Live`:** `curses` has poor Windows 10/11 support and lacks high-level widgets (modals, selects, scrollable panes); `rich.Live` is great for status output but not for full keyboard/mouse interactive forms.
- **Making `textual` a mandatory core dependency:** Unnecessarily increases install footprint for users who only need `send`/`listen`/`encode-wav` or the Web App.
- **Merging TUI directly into `listen`/`chat`:** Would break pipe-friendly CLI output and automated shell usage.

## Consequences

- **Positive:** Rich, cross-platform (Linux & Windows 10/11) interactive terminal experience with hot-reconfigurable audio settings and full headless CI test coverage.
- **Positive:** Graceful degradation when no microphone/PortAudio is present (starts in `STOPPED` state so users can still browse inbox history or change devices).
- **Negative:** Adds a second UI surface alongside the Web App (`tui.py` + `web/`), requiring profile metadata and ACK timeout logic to stay driven by `AudioProfile` rather than UI-specific conditionals.

## References

- [src/acoustic_modem/tui.py](../../src/acoustic_modem/tui.py)
- [tests/test_tui.py](../../tests/test_tui.py)
- [pyproject.toml](../../pyproject.toml)
- [phase8.md](../../phase8.md)
