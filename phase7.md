# Acoustic Modem — Phase 7 Blueprint (Interactive Two-Way Chat with Audio ACK/NACK & Auto-Retry)

> **Status:** **Completed** — `chat.py` (`ChatSession`), Protocol v3 ACK/NACK control frames, `acoustic-modem chat` CLI, Web App **Chat** tab (`/ws/chat`), and `tests/test_chat.py` implemented (`65/65` total tests passing).  
> **Prerequisites:** Phases 1–6 complete (Protocol v3 chunked transfers, CLI & Web App, 60/60 tests passing).  
> **Goal of Phase 7:** Enable two devices (Laptop ↔ Laptop or Laptop CLI ↔ Phone Browser) to hold a reliable, half-duplex offline conversation over air with automatic audio ACK/NACK delivery confirmation, selective chunk retries, self-echo muting, and encrypted sender nicknames.

---

## 1. Agreed Design Decisions

- **ARQ Strategy:** **Per-transfer Stop-and-Wait ARQ**:
  - Sender transmits all chunks of a message, mutes its local mic during playback + `0.4 s` post-TX reverb cooldown, then listens for an **ACK** or **NACK** before timing out.
  - Receiver automatically sends a compact **header-only ACK** (`body_len = 0`, 18 B RS-protected header — no extra body!) after a `0.35 s` turnaround delay once all chunks of a transfer arrive.
  - If a multi-chunk transfer is incomplete after a stall timeout, the receiver sends a **NACK** listing the missing `chunk_index`es, and the sender retransmits **only the missing chunks** (up to `--max-retries 3`).
  - If neither ACK nor NACK arrives before timeout, the sender retries with a short random backoff (`1.0–2.5 s`) to avoid collisions, marking the message `✓ Delivered` or `✗ Unconfirmed`.
- **Sender Identity:** Optional human-readable nickname (`--name Alice`, defaults to system hostname) stored inside the **encrypted inner envelope** (zero cleartext metadata leakage), plus tracking own sent `transfer_id`s so a node never ACKs or displays its own echo.
- **Half-Duplex Self-Echo & Collision Prevention:**
  - Local microphone capture is paused/discarded during playback + `0.4 s` reverb cooldown.
  - Carrier-sense check before transmitting: if the receiver is currently in `HEADER_WAIT` or `BODY_WAIT` (an incoming message is mid-flight), defer sending until the channel clears.
- **Interfaces:** Both **`acoustic-modem chat`** (interactive CLI) and a new **Chat tab** in the Web App (enabling Laptop CLI ↔ Phone Browser chat over air!).

---

## 2. Protocol v3 Control Frame Extension (100% Backward-Compatible)

Uses unused bits in the existing v3 `flags` byte:
- `FLAG_ENCRYPTED = 0x01`
- `FLAG_COMPRESSED = 0x02`
- `FLAG_ACK = 0x04` — Header-only control frame (`body_len = 0`, `total_chunks = 1`, `chunk_index = 0`, `transfer_id = <acked_id>`).
- `FLAG_NACK = 0x08` — Control frame carrying a small RS-protected body of missing `uint16` chunk indices (`>H` per missing index) for `transfer_id`.

### Inner Envelope Nickname Support
- Add `PAYLOAD_CHAT = 2` (or reuse `filename` field in `PAYLOAD_TEXT` as optional `sender` when `PAYLOAD_CHAT = 2` — using `PAYLOAD_CHAT = 2` with the existing `name` slot for `sender` keeps `_pack_envelope` / `_unpack_envelope` 100% uniform with zero extra overhead!).
- Existing `PAYLOAD_TEXT = 0` and `PAYLOAD_FILE = 1` remain untouched.

---

## 3. Core Chat Engine (`src/acoustic_modem/chat.py`)

A hardware-independent `ChatSession` state machine (used by both `acoustic-modem chat` CLI and the Web App's `/ws/chat` WebSocket, and 100% unit-testable with an in-memory simulated two-node acoustic link!):

- **Core Responsibilities:**
  - Manages own `sender_name`, `profile`, `passphrase`, `max_retries` (default `2`), `ack_timeout_s` (profile-aware default, e.g. `12 s` for `audible-fast`, `20 s` for `audible-robust`), and `turnaround_delay_s = 0.35`.
  - Wraps `StreamingReceiver` to process incoming audio chunks and emit typed `ChatEvent`s:
    - `incoming_message` (`sender`, `text`, `transfer_id`, `snr_db`, `fec_errors`) → automatically schedules an **ACK** waveform to be played back!
    - `ack_received` (`transfer_id`) → resolves pending outgoing message as **`delivered`**.
    - `nack_received` (`transfer_id`, `missing_chunks`) → triggers selective retransmission of only the missing chunks.
    - `outgoing_status` (`transfer_id`, `status`: `"sending" | "waiting_ack" | "retrying" | "delivered" | "unconfirmed"`, `attempt`).
    - `chunk_progress` (`transfer_id`, `received`, `total`).
  - Tracks `own_transfer_ids` to ignore any leaked self-echoes.
  - Exposes `prepare_outgoing(text)` → returns `(transfer_id, chunks, waveform)` and `build_ack_waveform(transfer_id)` / `build_nack_waveform(transfer_id, missing)`.

---

## 4. CLI & Web App Integration

### 4.1 CLI (`acoustic-modem chat`)
```bash
acoustic-modem chat --name Alice --profile audible-fast --passphrase "secret" --save-dir ./inbox
```
- Runs a background `listen_microphone` thread (with a `tx_mute` flag set during speaker playback + `0.4 s` cooldown) alongside an interactive input loop where typing a line and pressing Enter transmits it and shows live delivery status (`[Sending...] -> [Waiting ACK...] -> [✓ Delivered]`).
- Automatically sends audio ACKs for incoming messages and saves chat history to `MessageStore`.

### 4.2 Web App (`Chat` Tab + `WS /ws/chat`)
- Third tab (**Chat**) in [index.html](src/acoustic_modem/web/static/index.html):
  - Nickname input, profile, passphrase, Microphone & Speaker selectors, **Connect / Start Chat** button.
  - Chat bubble feed showing sent messages (with live `Sending...` / `Waiting ACK...` / `✓ Delivered` / `✗ Unconfirmed` badges) and received peer messages with sender name & SNR.
  - Browser automatically mutes its `AudioWorklet` sender while playing outgoing speech/ACK audio (+ `0.4 s` cooldown) to prevent self-echo!

---

## 5. Phase 7 Acceptance Criteria (`tests/test_chat.py`)

- **Control frames:** `encode_ack_frame` / `encode_nack_frame` round-trip through `modulate_frame` → `StreamingReceiver` (`kind="ack"` / `kind="nack"`).
- **Simulated Two-Node Chat (`Alice <-> Bob` in-memory acoustic bus):**
  - Alice sends a message → Bob decodes it, sees `sender="Alice"`, auto-generates an ACK → Alice receives the ACK and marks the message `delivered`!
  - **Selective NACK retry:** Drop chunk 1 of a multi-chunk message from Alice → Bob sends a NACK for `[1]` → Alice retransmits **only** chunk 1 → Bob completes the message and sends ACK → Alice marks `delivered`!
  - **Self-echo filtering:** Feed Alice's own transmitted waveform back into Alice's receiver → ignored (no self-ACK, no duplicate incoming message).
  - **Timeout retry:** Drop Bob's first ACK → Alice retries and succeeds on attempt 2.
- **Web App `/ws/chat` test** + all existing 60 tests pass with `pytest -v`.
