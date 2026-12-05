# ADR-0003: Optional Passphrase Encryption (`AES-256-GCM` + `scrypt`) & Privacy-Preserving Envelope

- **Status:** Accepted
- **Date:** 2026-11-22 (Phases 1 & 6)

## Context

Acoustic transmissions broadcast over open air in shared physical spaces—anyone within earshot with a microphone can record and demodulate the signal. Users need optional confidentiality and authenticity using only a human-memorizable shared passphrase (with no key exchange server or PKI, since communication is strictly offline). In Phase 6 (file transfer) and Phase 7 (chat), metadata such as filenames and sender nicknames also became sensitive.

## Decision

1. **Authenticated encryption (`src/acoustic_modem/crypto.py`):**
   - Derive a 32-byte key from the UTF-8 passphrase using `scrypt` (`n=2**14, r=8, p=1`, random `16 B` salt per transfer).
   - Encrypt with `AES-256-GCM` (`cryptography.hazmat.primitives.ciphers.aead.AESGCM`) using a random `12 B` nonce and `16 B` authentication tag.
   - Wire layout: `salt (16 B) || nonce (12 B) || ciphertext_with_tag (N + 16 B)`.
   - When encryption is disabled, append a `4 B` big-endian `CRC32` instead of the `44 B` crypto overhead.
2. **Encrypt-once privacy-preserving inner envelope (`framing.py`):**
   - Pack `payload_type (1 B) || name_len (2 B) || sanitized_name || sha256 (32 B) || raw_data` into a single inner envelope **before** `zlib` compression and `AES-256-GCM` encryption, and **before** chunking into Protocol v3 packets.
   - The cleartext chunk header exposes only framing metadata (`version`, `flags`, `transfer_id`, `chunk_index`, `total_chunks`, `body_len`).
3. **Clear error semantics:** Raise a dedicated `DecryptionError` on wrong passphrase, missing passphrase, truncation, or tampered ciphertext/tag.

## Alternatives Considered

- **Per-chunk encryption:** Would add `44 B` of salt/nonce/tag overhead to *every* chunk and run `scrypt` dozens of times per file transfer.
- **Cleartext filename / sender in the outer header:** Leaks sensitive metadata over open air and bloats every chunk header.
- **PBKDF2-HMAC-SHA256 instead of `scrypt`:** Less resistant to GPU/ASIC brute-force attacks on short passphrases; `scrypt` with `N=2^14` provides memory-hardness while remaining fast (~tens of ms) on laptops.
- **Asymmetric public-key cryptography (X25519 / Ed25519):** Requires out-of-band public-key distribution; passphrase-based symmetric AEAD is dramatically simpler for ad-hoc offline room transfers.

## Consequences

- **Positive:** Filenames, sender nicknames, payload types, and file contents are all confidential and tamper-evident when a passphrase is set.
- **Positive:** Crypto overhead (`44 B`) and `scrypt` KDF cost are paid only once per transfer regardless of chunk count.
- **Negative:** Compressing before encrypting (`zlib` then `AES-256-GCM`) trades theoretical chosen-plaintext length-oracle resistance (CRIME-style) for substantial airtime savings on an ultra-low-bandwidth acoustic channel; this is acceptable for offline manual messaging where an attacker cannot inject arbitrary chosen plaintexts into a victim's stream.

## References

- [src/acoustic_modem/crypto.py](../../src/acoustic_modem/crypto.py)
- [src/acoustic_modem/framing.py](../../src/acoustic_modem/framing.py)
- [tests/test_crypto.py](../../tests/test_crypto.py)
- [phase1.md](../../phase1.md), [phase6.md](../../phase6.md)
