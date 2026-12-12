# Acoustic Modem Architecture Documentation

This directory contains Mermaid diagrams documenting the architecture of the `acoustic-modem` project (v2, Phases 1–9 complete).

## Diagram Index

| # | Diagram | Description |
|---|---------|-------------|
| 01 | [High-Level Architecture](01_high_level_architecture.mmd) | System overview: User interfaces, core library layers, external dependencies |
| 02 | [Protocol Stack](02_protocol_stack.mmd) | Layered protocol stack: Application → Transport → Physical → Crypto/FEC → I/O |
| 03 | [Send Data Flow](03_data_flow_send.mmd) | End-to-end transmit path for both Protocol v3 (FSK/MFSK) and v4 (OFDM) |
| 04 | [Receive Data Flow](04_data_flow_receive.mmd) | End-to-end receive path with unified `StreamingReceiver` state machine |
| 05 | [Component Relationships](05_component_relationships.mmd) | Class diagram showing key dataclasses and their relationships |
| 06 | [StreamingReceiver State Machine](06_state_machines.mmd) | Detailed state machine for the unified continuous receiver |
| 07 | [ARQ State Machines](07_arq_state_machine.mmd) | Superframe Windowed ARQ (sender/responder) and Chat Stop-and-Wait ARQ |
| 08 | [Audio Profiles](08_audio_profiles.mmd) | All 11 profiles with parameters, modulation, and use cases |
| 09 | [CLI Commands](09_cli_commands.mmd) | Command structure, dispatch, and per-command flow diagrams |

## Quick Reference

### Key Architectural Concepts

1. **Dual Protocol Support**: Protocol v3 (≤64 KB, FSK/MFSK) and Protocol v4 (≤32 MB, OFDM) coexist in the same codebase
2. **Unified StreamingReceiver**: Single state machine handles both PHY types (LISTENING → HEADER_WAIT → BODY_WAIT)
3. **Resumable Transfers**: Protocol v4 uses SQLite WAL checkpoints for crash-safe resume of large files
4. **Two ARQ Modes**: 
   - Superframe Windowed ARQ (Protocol v4 file transfers)
   - Stop-and-Wait ARQ (half-duplex chat)
5. **Hardware-Independent Core**: All DSP, framing, and protocol logic is pure Python/NumPy; audio I/O is injected
6. **Per-Chunk AEAD**: Protocol v4 encrypts each chunk independently with deterministic nonces for immediate passphrase verification

### Profile Categories

| Category | Profiles | Max Rate | Use Case |
|----------|----------|----------|----------|
| **Robust FSK** | `audible-robust`, `ultrasonic` | ~1–2 B/s | Noisy rooms, 2–5+ m |
| **Fast FSK** | `audible-fast` | ~5 B/s | Quiet/close range |
| **MFSK** | `audible-turbo`, `audible-ultra` | ~50–200 B/s | Normal rooms, 1–2 m |
| **OFDM Air** | `ofdm-air-robust`, `ofdm-air-fast` | ~5–19 kbps | Large files over air |
| **OFDM Cable** | `ofdm-cable` | ~72+ kbps | Wired/loopback/WAV |

### Viewing Diagrams

These are Mermaid (`.mmd`) files. View them in:
- **GitHub/GitLab**: Native rendering in Markdown files
- **VS Code**: Mermaid Preview extension
- **Mermaid Live Editor**: <https://mermaid.live/> (paste content)
- **Obsidian/Notion**: Native Mermaid support
- **CLI**: `mmdc -i diagram.mmd -o diagram.png` (requires `@mermaid-js/mermaid-cli`)

## Project Structure

```
src/acoustic_modem/
├── __init__.py          # Public API exports
├── cli.py               # Command-line interface (all subcommands)
├── profiles.py          # 11 AudioProfile definitions + OfdmParams
├── dsp.py               # Bandpass, chirp sync, FSK/MFSK mod/demod
├── ofdm.py              # Real-baseband OFDM PHY (QPSK/QAM, K=5 Viterbi)
├── framing.py           # Protocol v3 framing, FEC, interleaving, assembler
├── framing_v4.py        # Protocol v4 framing, Manifest, per-chunk AEAD, bitmap NACK
├── fec.py               # Reed-Solomon balanced codec wrapper
├── crypto.py            # AES-256-GCM + scrypt, SessionCipher
├── checkpoints.py       # SQLite WAL checkpoint store for v4 resume
├── audio_io.py          # sounddevice I/O, streaming WAV, StreamingReceiver
├── storage.py           # MessageStore (JSONL + files/)
├── file_arq.py          # Superframe Windowed ARQ (sender + responder)
├── chat.py              # Half-duplex chat + Stop-and-Wait ARQ
├── tui.py               # Textual TUI dashboard
└── web/                 # FastAPI web application
    ├── __init__.py
    ├── app.py           # FastAPI routes + WebSocket handlers
    ├── tls.py           # Self-signed cert generation
    └── static/          # HTML/JS/CSS + PCM worklet
```

## Key Data Flow Summary

### Transmit (Text/File → Audio)
```
Input → Envelope (SHA-256, filename) → Compress? → Encrypt? → Chunk
  → RS Encode + Interleave → Header RS Encode → Frame Bytes
  → Modulate (FSK/MFSK tones OR OFDM symbols)
  → Chirp + Guard + Symbols + Gap → Waveform
  → play_audio_stream() / write_wav_stream()
```

### Receive (Audio → Text/File)
```
Mic/WAV → Resample → Bandpass (SOS, causal) → StreamingReceiver
  → LISTENING: Chirp detect (Hilbert matched filter)
  → HEADER_WAIT: Demod header (v3: 18B RS | v4: 32B RS+CRC16 QPSK MRC)
  → BODY_WAIT: Demod body → RS Decode + Deinterleave
  → v3: TransferAssembler → Decrypt/CRC → Decompress → Verify SHA-256
  → v4: CheckpointStore → Decrypt/AEAD → Decompress → Finalize (stream SHA-256)
  → DecodedMessage → MessageStore.save()
```

## Architecture Decision Records

See `docs/adr/` for detailed ADRs:
- ADR-0001: Dual-tone FSK + chirp sync PHY
- ADR-0002: Balanced RS FEC + matrix interleaving
- ADR-0003: Passphrase-authenticated encryption
- ADR-0004: Hardware-independent streaming receiver
- ADR-0005: Local-network web app with WebSocket PCM + TLS
- ADR-0006: Protocol v3 unified chunked transfers
- ADR-0007: Half-duplex chat with Stop-and-Wait ARQ
- ADR-0008: Textual TUI with injectable audio backend
- ADR-0009: Multi-tone MFSK high-speed profiles

## Dependencies

| Package | Purpose |
|---------|---------|
| `numpy`, `scipy` | DSP, FFT, filters, resampling, signal processing |
| `reedsolo` | Reed-Solomon FEC |
| `cryptography` | AES-GCM, scrypt KDF |
| `sounddevice` | Cross-platform audio I/O (PortAudio) |
| `fastapi`, `uvicorn` | Web application |
| `textual` | TUI dashboard |
| `sqlite3` (stdlib) | WAL checkpoint store |