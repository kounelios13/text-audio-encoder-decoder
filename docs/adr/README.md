# Architecture Decision Records (ADRs)

This directory records the key architectural decisions made during the design and evolution of **Acoustic Modem** (`acoustic-modem`), from its initial v1 proof of concept (`main.py`) through Protocol v3, the Web App, Two-Way Chat, Textual TUI, and high-speed Multi-tone MFSK profiles.

## Index

| ADR | Title | Status | Phase / Milestone |
| --- | --- | --- | --- |
| [ADR-0001](0001-dual-tone-fsk-and-chirp-sync-phy.md) | Dual-Tone Frequency-Diversity FSK, Hilbert Chirp Sync & Clock-Drift Tracking | Accepted | Phases 1–2 |
| [ADR-0002](0002-balanced-rs-fec-and-matrix-interleaving.md) | Balanced Reed-Solomon FEC, Matrix Byte Interleaving & Smart `zlib` Compression | Accepted | Phase 1 |
| [ADR-0003](0003-passphrase-authenticated-encryption.md) | Optional Passphrase Encryption (`AES-256-GCM` + `scrypt`) & Privacy-Preserving Envelope | Accepted | Phases 1 & 6 |
| [ADR-0004](0004-hardware-independent-streaming-receiver-and-storage.md) | Hardware-Independent `StreamingReceiver`, `sounddevice` I/O & Dual-Format `MessageStore` | Accepted | Phase 3 |
| [ADR-0005](0005-local-network-web-app-with-websocket-pcm-and-tls.md) | Local-Network Web App with Server-Side Python DSP over WebSocket & Auto-Generated TLS | Accepted | Phase 5 |
| [ADR-0006](0006-protocol-v3-unified-chunked-transfers.md) | Protocol v3 Unified Multi-Packet Chunking & Arbitrary Binary File Transfer | Accepted | Phase 6 |
| [ADR-0007](0007-half-duplex-chat-with-stop-and-wait-arq.md) | Interactive Two-Way Half-Duplex Chat with Header-Only ACK & Selective NACK ARQ | Accepted | Phase 7 |
| [ADR-0008](0008-textual-tui-with-injectable-audio-backend.md) | Rich Terminal UI (`textual`) with Optional Packaging & Injectable `AudioBackend` | Accepted | Phase 8 |
| [ADR-0009](0009-multi-tone-mfsk-high-speed-profiles.md) | High-Speed Multi-Tone MFSK Profiles (`audible-turbo` & `audible-ultra`) & Adaptive Chunking | Accepted | Post-Phase 8 |

## Format

Each ADR follows a concise Nygard/MADR structure:
- **Status** & **Date**
- **Context** — the problem, constraints, and forces at play
- **Decision** — the concrete architectural choice made
- **Alternatives Considered** — options evaluated and why they were not chosen
- **Consequences** — trade-offs, benefits, and operational implications
- **References** — pointers to implementing source files, tests, and phase specs
