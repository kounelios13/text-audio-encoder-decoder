# ADR-0006: Protocol v3 Unified Multi-Packet Chunking & Arbitrary Binary File Transfer

- **Status:** Accepted
- **Date:** 2026-11-22 (Phase 6)

## Context

Protocol v2 (Phases 1–5) was limited to single-frame UTF-8 text payloads up to `1,024 B`. Sending larger text documents or arbitrary binary files (images, configs, archives) in one monolithic acoustic frame causes three problems:

1. **Cumulative clock drift and burst vulnerability:** One unrecoverable error anywhere in a long frame invalidates the entire transmission.
2. **No progress feedback:** Receivers wait silently until the end of a long transfer.
3. **No binary metadata or integrity guarantee:** Raw files need a filename (sanitized against path traversal), payload-type discrimination, and end-to-end cryptographic integrity verification.

## Decision

Upgrade framing to **Protocol v3** (`PROTOCOL_VERSION = 3` in `src/acoustic_modem/framing.py`):

1. **Unified chunked framing:** Every transfer—short text, long text, binary file, or chat message—uses the same chunked wire format. A short text message is simply a 1-chunk transfer (`chunk_index=0, total_chunks=1`).
2. **Expanded 18-byte RS-protected header:** Pack `>BBHHHH` (`version`, `flags`, `transfer_id`, `chunk_index`, `total_chunks`, `body_len` = `10 B`) + `8 B` Reed-Solomon parity (`HEADER_ENCODED_LEN = 18 B`, correcting up to `4 B` errors per chunk header).
3. **Per-chunk independent chirp re-sync & FEC:** Each chunk is modulated with its own Linear FM sync chirp (`modulate_transfer`), resetting symbol timing on every chunk and allowing live progress events (`ChunkProgress`).
4. **64 KB default transfer cap (`MAX_TRANSFER_BYTES = 65536`):** Overridable programmatically; protects memory/airtime in interactive CLI/Web/TUI workflows.
5. **End-to-end SHA-256 + filename sanitization:** Embed `SHA-256(raw_data)` and basename-sanitized filename inside the inner envelope (see [ADR-0003](0003-passphrase-authenticated-encryption.md)); strip POSIX/Windows directory separators and NUL bytes (`_sanitize_filename`) to prevent path traversal on receipt.
6. **Simplex `--repeat N` redundancy + `TransferAssembler` deduplication:** Senders can repeat all chunks `N` times for noisy one-way links; `TransferAssembler` deduplicates by `(transfer_id, chunk_index)` using bounded LRU `OrderedDict`s (`max_active=16`, `max_completed=64`).

## Alternatives Considered

- **Separate v2 single-frame and v3 multi-chunk protocols:** Doubles receiver state-machine complexity and test surface.
- **Continuous multi-chunk stream without per-chunk chirps:** Saves chirp airtime, but loses per-chunk clock-drift reset and cannot recover mid-transfer if one burst knocks sync out.
- **Fountain codes (Luby Transform / Raptor):** Optimal for erasure channels without feedback, but adds significant codec complexity compared to simple indexed chunks + `--repeat N` (simplex) and selective NACK (two-way chat).

## Consequences

- **Positive:** Arbitrary binary files and large text documents transfer reliably with per-chunk progress, deduplication, and byte-exact SHA-256 verification.
- **Positive:** Lays the exact framing foundation needed for Phase 7 selective NACK retries and post-Phase 8 multi-codeword fast chunks without another protocol version bump.
- **Negative:** Breaking wire change from Protocol v2 (`10 B` header → `18 B` header); acceptable because v2 and v3 are self-contained local tools with explicit version validation (`version == 3`).

## References

- [src/acoustic_modem/framing.py](../../src/acoustic_modem/framing.py)
- [src/acoustic_modem/dsp.py](../../src/acoustic_modem/dsp.py)
- [src/acoustic_modem/storage.py](../../src/acoustic_modem/storage.py)
- [tests/test_chunking.py](../../tests/test_chunking.py)
- [phase6.md](../../phase6.md)
