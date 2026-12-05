# ADR-0002: Balanced Reed-Solomon FEC, Matrix Byte Interleaving & Smart `zlib` Compression

- **Status:** Accepted
- **Date:** 2026-11-22 (Phase 1)

## Context

In a real room, acoustic interference is rarely uniform: a cough, door slam, chair scrape, or momentary mic dropout corrupts a contiguous burst of tens of milliseconds (multiple consecutive bytes). Plain CRC32 (as in v1 `main.py`) can only detect corruption and discard the entire message. Furthermore, the frame header carries the payload length and flags—if even one header byte is corrupted, the receiver cannot frame the body.

## Decision

Design the link-layer error-correction pipeline in `src/acoustic_modem/framing.py` with four complementary mechanisms:

1. **Dedicated RS-protected header:** Encode the compact binary header independently with `RSCodec(HEADER_RS_NSYM)` (`6 B` parity in v2 recovering up to `3 B`; expanded to `8 B` parity in v3 recovering up to `4 B` out of `18 B`).
2. **Balanced multi-block Reed-Solomon FEC (`_rs_encode_balanced` / `_rs_decode_balanced`):** Rather than filling 255-byte RS blocks greedily (leaving a tiny final block with disproportionate overhead or uneven burst tolerance), split body data evenly across `n_blocks = ceil(len(data) / (255 - nsym))` codewords, each protected by `profile.rs_body_nsym` parity bytes (`64 B` = up to `32 B` corrected per block on `audible-robust`; `32 B` = up to `16 B` on `audible-fast`).
3. **Zero-padding matrix byte interleaving (`interleave` / `deinterleave`):** Transpose bytes across `profile.interleave_depth` rows (`4` or `8`) without adding padding bytes, spreading any contiguous physical burst error across distant RS codewords and byte positions.
4. **Opportunistic `zlib` compression (`level=9`):** Attempt compression and set `FLAG_COMPRESSED` **only** if the compressed output is strictly smaller than the raw envelope, avoiding expansion on short or already-compressed binary payloads (PNG, ZIP, JPEG).

## Alternatives Considered

- **CRC-only with ARQ retries:** Fails completely in simplex (one-way) broadcast mode and wastes airtime retransmitting whole frames over minor symbol errors.
- **Convolutional / Turbo / LDPC codes:** Stronger near-Shannon soft-decision performance, but require soft-bit LLR extraction and heavier pure-Python/C dependencies; `reedsolo` provides fast byte-oriented burst correction matching FSK symbol/byte boundaries.
- **Unconditional compression or `lzma`/`zstd`:** Unconditional compression inflates tiny messages and pre-compressed binaries; `zlib` is in the Python standard library with zero extra dependencies.

## Consequences

- **Positive:** Recovers cleanly from `150 ms` clap/burst dropouts and heavy room noise without retransmission.
- **Positive:** `_rs_encode_balanced` naturally scales from single-codeword chunks (`191 B`) to multi-codeword high-speed chunks (`382–924 B` in [ADR-0009](0009-multi-tone-mfsk-high-speed-profiles.md)) with zero wire-format changes.
- **Negative:** `rs_body_nsym=64` adds ~25% byte overhead (`33%` expansion) on `audible-robust`, trading throughput for high reliability.

## References

- [src/acoustic_modem/framing.py](../../src/acoustic_modem/framing.py)
- [tests/test_framing.py](../../tests/test_framing.py)
- [phase1.md](../../phase1.md)
