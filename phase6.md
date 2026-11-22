# Acoustic Modem — Phase 6 Blueprint (Protocol v3: Multi-Packet Chunking & Arbitrary File Transfer)

> **Status:** **Completed** — Unified Protocol v3 framing (`TransferAssembler`, `encode_transfer`, `modulate_transfer`), `--repeat N`, CLI & Web App arbitrary file transfers, and `tests/test_chunking.py` implemented (`60/60` total tests passing).  
> **Prerequisites:** Phases 1–5 complete (`55/55` tests passing).  
> **Goal of Phase 6:** Upgrade framing to unified **Protocol v3** chunked packets supporting both UTF-8 text and arbitrary binary files (up to **64 KB** default cap), with per-chunk chirp re-sync, optional `--repeat N` redundancy, receiver-side deduplication & reassembly, SHA-256 verification, and full **CLI + Web App** support.

---

## 1. Agreed Design Decisions

- **Unified Protocol v3:** All transmissions (short text, long text, and binary files) use the same chunked framing. A short text message is simply a 1-chunk transfer (`chunk_index=0, total_chunks=1`).
- **Payload Scope & Cap:** UTF-8 text + arbitrary binary files up to **64 KB** (`MAX_TRANSFER_BYTES = 65536`, configurable).
- **Privacy-Preserving Envelope:** Payload type, filename, SHA-256 digest, and raw bytes are packed into an inner envelope **before** compression (`zlib`) and optional encryption (`AES-256-GCM` + `scrypt`)—so when a passphrase is set, even the filename and file type are encrypted, and encryption/compression overhead is paid only **once** per transfer instead of per chunk.
- **Per-Chunk Independent Sync & FEC:** The encrypted/compressed stream is split into chunks of at most `191 bytes` (`255 - 64` so each chunk fits in a single clean Reed-Solomon codeword), each modulated with its own Linear FM sync chirp + guard gap (`0.3 s` inter-chunk silence). This resets clock drift on every chunk and enables real-time chunk progress (`Chunk 3/12`).
- **Simplex Reliability:** Optional `--repeat N` (default `1`, e.g. `--repeat 2` in noisy rooms) retransmits all chunks `N` times; the receiver deduplicates by `(transfer_id, chunk_index)` and verifies the reassembled payload against its embedded **SHA-256** digest.
- **CLI + Web App Integration:** Both the CLI and the Phase 5 Web App support arbitrary file sending, live chunk progress, and saving/downloading received files in `./inbox/files/`.

---

## 2. Protocol v3 Wire Format

### 2.1 Inner Envelope (Compressed & Encrypted Once per Transfer)

```text
+---------------+-------------------+--------------------+---------------+------------------+
| payload_type  | filename_len (2B) | filename (UTF-8)   | sha256 (32 B) | raw_data (N B)   |
| 0=text,1=file | uint16 big-endian | basename only      | of raw_data   | up to 64 KB      |
+---------------+-------------------+--------------------+---------------+------------------+
```

1. Pack inner envelope.
2. Compress with `zlib` (level 9) if strictly smaller (sets `FLAG_COMPRESSED`).
3. If `passphrase` is provided: encrypt with `AES-256-GCM` (`FLAG_ENCRYPTED`). Else append trailing `CRC32` (4 B).
4. Split resulting byte stream into `total_chunks` slices of `<= 191 B` (`chunk_size = min(191, 255 - profile.rs_body_nsym)`).

### 2.2 Per-Chunk Acoustic Frame

```text
+---------------------------+----------------------------------------+
| Protected v3 Header (18B) | Interleaved RS-Encoded Chunk Body      |
| 10B raw + 8B RS parity    | RSCodec(profile.rs_body_nsym) +        |
| (recovers up to 4 bytes)  | matrix interleave(depth)               |
+---------------------------+----------------------------------------+
```

**Header Raw Layout (`>BBHHHH`, 10 bytes):**
- `version` (`uint8`): `3`
- `flags` (`uint8`): bit 0 = `FLAG_ENCRYPTED`, bit 1 = `FLAG_COMPRESSED`
- `transfer_id` (`uint16`): random 16-bit ID identifying the transfer
- `chunk_index` (`uint16`): `0 .. total_chunks - 1`
- `total_chunks` (`uint16`): `1 .. 65535`
- `body_len` (`uint16`): encoded chunk body length in bytes

Each chunk is modulated via `modulate_frame(chunk_bytes, profile)` and concatenated with `0.30 s` silence between chunks (repeated `repeat` times when `repeat > 1`).

---

## 3. Receiver Reassembly (`TransferAssembler`)

New class in `src/acoustic_modem/framing.py` (used by `StreamingReceiver`, `decode_audio_buffer`, CLI, and Web App):
- Tracks in-progress transfers keyed by `transfer_id` (with automatic expiry/pruning of stale incomplete transfers after e.g. 10 minutes or max 16 concurrent transfers).
- On each decoded chunk:
  - Ignores duplicate `chunk_index` for an already-received or completed `transfer_id`.
  - Emits a `"chunk"` progress event: `ChunkProgress(transfer_id, chunk_index, total_chunks, received_count, body_errors_corrected)`.
  - Once `received_count == total_chunks`:
    1. Concatenates chunks `0 .. total_chunks - 1`.
    2. Decrypts (or verifies `CRC32`) and decompresses (`zlib`).
    3. Unpacks inner envelope, verifies `SHA-256(raw_data) == expected_sha256`.
    4. Sanitizes `filename` (`Path(name).name`, stripping path traversal) and returns `DecodedTransfer` (`payload_type`: `"text" | "file"`, `text: str | None`, `data: bytes`, `filename: str | None`, `sha256: str`, `encrypted`, `compressed`, `total_chunks`, `header_errors_corrected`, `body_errors_corrected`).

---

## 4. Storage, CLI & Web App Updates

### 4.1 `storage.py` (`MessageStore`)
- Extend `StoredMessage` (backward-compatible defaults for existing `messages.jsonl` entries):
  - `payload_type: Literal["text", "file"] = "text"`
  - `filename: str | None = None`
  - `saved_file: str | None = None` (relative path under `save_dir / "files"`, e.g. `files/20261122T204500Z_photo.png`)
  - `size_bytes: int = 0`
  - `sha256: str = ""`
  - `total_chunks: int = 1`
- When saving a binary file transfer, write raw bytes to `save_dir / "files" / <timestamp>_<safe_filename>` and log metadata in `messages.jsonl` + `messages.txt`.

### 4.2 `cli.py`
- `send` & `encode-wav`:
  - Support `--file` for **any** file (auto-detect binary vs UTF-8 text, or explicit `--binary` flag) up to 64 KB.
  - Add `--repeat N` (default `1`) and print chunk count + estimated total transmission time before sending.
- `listen` & `decode-wav`:
  - Show live chunk progress: `[CHUNK 2/5] transfer=0x4A1F (FEC=1 B)`
  - On completion of a file transfer: print filename, byte size, SHA-256 verification status, and saved path under `./inbox/files/`.

### 4.3 `web/` (FastAPI + Static UI)
- **Backend (`app.py`):**
  - `POST /api/encode` accepts optional `repeat` (`>= 1`).
  - `POST /api/encode-file` (multipart upload for any file ≤ 64 KB + `profile`, `passphrase`, `repeat`) returns `audio/wav` with `X-Total-Chunks` and `X-Duration-Seconds` headers.
  - `GET /api/files/{filename}` downloads received files from `save_dir / "files"` (strict path-traversal protection).
  - `WS /ws/listen` emits `{ "type": "chunk", "transfer_id", "received", "total", "chunk_index" }` progress events and `{ "type": "message", "record": ... }` when reassembled.
- **Frontend (`index.html`, `app.js`, `styles.css`):**
  - **Send tab:** Accepts any file (up to 64 KB), shows filename + size + `--repeat` selector (`1x`, `2x`, `3x`), and plays/downloads the multi-chunk WAV.
  - **Listen & Inbox tab:** Displays a live **Chunk Progress bar** (`Chunk 2 / 5`) during multi-chunk reception, and renders a **Download File** button on received file items in the Inbox.

---

## 5. Phase 6 Acceptance Criteria

- All existing tests updated cleanly to Protocol v3 + new `tests/test_chunking.py`:
  - Multi-chunk UTF-8 text (> 1 KB) and arbitrary binary file (e.g., synthetic PNG/ZIP bytes) round-trip cleanly with SHA-256 verification and encrypted filename.
  - `--repeat 2` transfer survives **complete destruction of 1 entire chunk** on pass 1 and reassembles cleanly from pass 2 with deduplication.
  - Path-traversal filenames (e.g., `../../etc/passwd`) are safely stripped to basename.
  - Multi-chunk audio (`modulate_transfer` → `StreamingReceiver` & `WS /ws/listen`) emits `chunk` progress events and reassembles cleanly.
  - Web API `POST /api/encode-file` → `POST /api/decode-wav` → `GET /api/files/{name}` round-trips binary files byte-for-byte.
- `pytest -v` passes 100% cleanly on Linux and Windows 10/11.
