# ADR-0007: Interactive Two-Way Half-Duplex Chat with Header-Only ACK & Selective NACK ARQ

- **Status:** Accepted
- **Date:** 2026-11-22 (Phase 7)

## Context

One-way simplex transfers (`send` / `listen`) provide no delivery confirmation: a sender cannot know whether the peer received a message or which specific chunk of a multi-chunk message was lost to a room clap. Adding two-way acoustic chat introduces half-duplex challenges: a laptop's microphone hears its own speaker (self-echo), room reverb lingers for hundreds of milliseconds after playback, and two peers may attempt to speak simultaneously.

## Decision

1. **Backward-compatible Protocol v3 control flags (`framing.py`):**
   - Use unused bits in the v3 `flags` byte: `FLAG_ACK = 0x04` and `FLAG_NACK = 0x08`, plus `PAYLOAD_CHAT = 2` (reusing the encrypted inner envelope's `name` slot for the sender's nickname).
   - **Header-only ACK (`encode_ack_frame`):** `18 B` RS-protected header with `body_len = 0`—minimizes turnaround airtime while still correcting up to 4 header byte errors.
   - **Selective NACK (`encode_nack_frame`):** Carries a compact RS-protected list of missing `uint16` chunk indices so the sender retransmits **only** the missing chunks.
2. **Hardware-independent `ChatSession` Stop-and-Wait ARQ engine (`src/acoustic_modem/chat.py`):**
   - Wraps `StreamingReceiver`, tracks pending outgoing transfers (`max_retries`), emits typed `ChatEvent`s (`incoming`, `ack`, `nack`, `chunk`, `status`, `tx_audio`, `error`), and detects stalled incomplete transfers (`check_stalled_transfers`) to trigger NACKs.
   - Reused identically across `acoustic-modem chat` (CLI), `/ws/chat` (Web App), and `acoustic-modem tui` (TUI), and unit-tested with an in-memory two-node acoustic bus (`Alice <-> Bob`).
3. **Half-duplex self-echo and collision mitigation:**
   - Mute/discard local microphone input during speaker playback plus a `0.40 s` post-TX room reverb cooldown.
   - Track `own_transfer_ids` in `ChatSession` as a second line of defense against leaked acoustic echoes.
   - Apply a `0.35 s` half-duplex turnaround guard before transmitting ACKs/NACKs, carrier-sense (`is_channel_busy`) before sending, and randomized retry backoff (`1.0–2.5 s`) on ACK timeout.

## Alternatives Considered

- **Full-duplex frequency-division (separate TX/RX frequency bands):** Requires role assignment (Alice=low band, Bob=high band) and cuts available bandwidth in half.
- **Per-chunk Stop-and-Wait ACK:** Doubles turnaround delays on multi-chunk messages; per-transfer ACK + selective NACK keeps airtime overhead minimal when chunks succeed.
- **Cleartext sender nickname in outer header:** Leaks identity over open air; placing it in the encrypted envelope preserves full metadata privacy.

## Consequences

- **Positive:** Reliable delivery confirmation (`✓ Delivered` / `✗ Unconfirmed`) and fast selective chunk recovery across heterogeneous peers (e.g., Linux CLI ↔ Phone Browser).
- **Positive:** Zero hardware dependency in `ChatSession` enables deterministic multi-node ARQ tests in CI.
- **Negative:** Half-duplex turn-taking with `0.35–0.40 s` guards adds latency to rapid back-and-forth exchanges, which is inherent to single-band acoustic rooms.

## References

- [src/acoustic_modem/chat.py](../../src/acoustic_modem/chat.py)
- [src/acoustic_modem/framing.py](../../src/acoustic_modem/framing.py)
- [tests/test_chat.py](../../tests/test_chat.py)
- [phase7.md](../../phase7.md)
