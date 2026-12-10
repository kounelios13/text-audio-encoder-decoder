"""Optional passphrase-based authenticated encryption (AES-256-GCM + scrypt)."""

from __future__ import annotations

import os
import struct

from cryptography.exceptions import InvalidTag
from cryptography.hazmat.primitives.ciphers.aead import AESGCM
from cryptography.hazmat.primitives.kdf.scrypt import Scrypt

SALT_LEN = 16
NONCE_LEN = 12
TAG_LEN = 16
KEY_LEN = 32

SCRYPT_N = 2**14
SCRYPT_R = 8
SCRYPT_P = 1

_PROTOCOL_V4_BYTE = 4
_DATA_NONCE_DOMAIN = 0x44415441  # b"DATA"


class DecryptionError(Exception):
    """Raised when decryption fails due to wrong passphrase or corrupted data."""


def _derive_key(passphrase: str, salt: bytes) -> bytes:
    if not passphrase:
        raise ValueError("Passphrase must not be empty")
    kdf = Scrypt(
        salt=salt,
        length=KEY_LEN,
        n=SCRYPT_N,
        r=SCRYPT_R,
        p=SCRYPT_P,
    )
    return kdf.derive(passphrase.encode("utf-8"))


def encrypt_bytes(plaintext: bytes, passphrase: str) -> bytes:
    """Encrypt bytes using AES-256-GCM with a scrypt-derived key.

    Wire layout: salt (16 B) || nonce (12 B) || ciphertext_with_tag (N + 16 B)
    """
    salt = os.urandom(SALT_LEN)
    nonce = os.urandom(NONCE_LEN)
    key = _derive_key(passphrase, salt)
    ciphertext_with_tag = AESGCM(key).encrypt(nonce, plaintext, associated_data=None)
    return salt + nonce + ciphertext_with_tag


def decrypt_bytes(blob: bytes, passphrase: str) -> bytes:
    """Decrypt a blob produced by encrypt_bytes."""
    min_len = SALT_LEN + NONCE_LEN + TAG_LEN
    if len(blob) < min_len:
        raise DecryptionError(
            f"Encrypted payload too short ({len(blob)} bytes, need at least {min_len})"
        )
    if not passphrase:
        raise DecryptionError("Passphrase is required to decrypt this message")

    salt = blob[:SALT_LEN]
    nonce = blob[SALT_LEN : SALT_LEN + NONCE_LEN]
    ciphertext_with_tag = blob[SALT_LEN + NONCE_LEN :]

    key = _derive_key(passphrase, salt)
    try:
        return AESGCM(key).decrypt(nonce, ciphertext_with_tag, associated_data=None)
    except InvalidTag as exc:
        raise DecryptionError(
            "Decryption failed: wrong passphrase or tampered/corrupted payload"
        ) from exc


def v4_manifest_aad(transfer_id: int) -> bytes:
    """Associated data binding a Protocol v4 Manifest to its transfer_id."""
    return struct.pack(">BI4s", _PROTOCOL_V4_BYTE, transfer_id & 0xFFFFFFFF, b"MANI")


def v4_chunk_aad(transfer_id: int, chunk_index: int, flags: int) -> bytes:
    """Associated data binding a Protocol v4 chunk to version, flags, tid, and index."""
    return struct.pack(
        ">BBII",
        _PROTOCOL_V4_BYTE,
        flags & 0xFF,
        transfer_id & 0xFFFFFFFF,
        chunk_index & 0xFFFFFFFF,
    )


def v4_chunk_nonce(transfer_id: int, chunk_index: int) -> bytes:
    """Deterministic 12-byte GCM nonce unique per `(session_key, chunk_index)`."""
    return struct.pack(
        ">III",
        transfer_id & 0xFFFFFFFF,
        chunk_index & 0xFFFFFFFF,
        _DATA_NONCE_DOMAIN,
    )


class SessionCipher:
    """Per-transfer AES-256-GCM session cipher deriving scrypt key once per transfer."""

    def __init__(self, salt: bytes, key: bytes) -> None:
        if len(salt) != SALT_LEN:
            raise ValueError(f"Expected {SALT_LEN}-byte salt, got {len(salt)}")
        if len(key) != KEY_LEN:
            raise ValueError(f"Expected {KEY_LEN}-byte key, got {len(key)}")
        self.salt = salt
        self._aesgcm = AESGCM(key)

    @classmethod
    def create(cls, passphrase: str, salt: bytes | None = None) -> SessionCipher:
        """Create a new transfer session cipher with a fresh random (or provided) salt."""
        if not passphrase:
            raise ValueError("Passphrase must not be empty")
        actual_salt = salt if salt is not None else os.urandom(SALT_LEN)
        key = _derive_key(passphrase, actual_salt)
        return cls(actual_salt, key)

    @classmethod
    def from_salt(cls, passphrase: str, salt: bytes) -> SessionCipher:
        """Reconstruct a transfer session cipher from a received Manifest salt."""
        if not passphrase:
            raise DecryptionError("Passphrase is required to decrypt this transfer")
        if len(salt) != SALT_LEN:
            raise DecryptionError(f"Invalid salt length: {len(salt)}")
        key = _derive_key(passphrase, salt)
        return cls(salt, key)

    def encrypt_manifest(
        self,
        plaintext: bytes,
        transfer_id: int,
        nonce: bytes | None = None,
    ) -> tuple[bytes, bytes]:
        """Encrypt Manifest inner record; return `(manifest_nonce_12B, ciphertext_with_tag)`."""
        actual_nonce = nonce if nonce is not None else os.urandom(NONCE_LEN)
        if len(actual_nonce) != NONCE_LEN:
            raise ValueError(f"Expected {NONCE_LEN}-byte nonce, got {len(actual_nonce)}")
        aad = v4_manifest_aad(transfer_id)
        ct = self._aesgcm.encrypt(actual_nonce, plaintext, associated_data=aad)
        return actual_nonce, ct

    def decrypt_manifest(
        self,
        ciphertext_with_tag: bytes,
        transfer_id: int,
        nonce: bytes,
    ) -> bytes:
        """Decrypt Manifest inner record; fails immediately on wrong passphrase."""
        if len(nonce) != NONCE_LEN or len(ciphertext_with_tag) < TAG_LEN:
            raise DecryptionError("Encrypted manifest truncated or invalid nonce")
        aad = v4_manifest_aad(transfer_id)
        try:
            return self._aesgcm.decrypt(nonce, ciphertext_with_tag, associated_data=aad)
        except InvalidTag as exc:
            raise DecryptionError(
                "Manifest decryption failed: wrong passphrase or corrupted manifest"
            ) from exc

    def encrypt_chunk(
        self,
        plaintext: bytes,
        transfer_id: int,
        chunk_index: int,
        flags: int,
    ) -> bytes:
        """Encrypt a single Protocol v4 data chunk with deterministic nonce & AAD."""
        nonce = v4_chunk_nonce(transfer_id, chunk_index)
        aad = v4_chunk_aad(transfer_id, chunk_index, flags)
        return self._aesgcm.encrypt(nonce, plaintext, associated_data=aad)

    def decrypt_chunk(
        self,
        ciphertext_with_tag: bytes,
        transfer_id: int,
        chunk_index: int,
        flags: int,
    ) -> bytes:
        """Authenticate and decrypt a single Protocol v4 data chunk."""
        if len(ciphertext_with_tag) < TAG_LEN:
            raise DecryptionError("Encrypted chunk shorter than GCM authentication tag")
        nonce = v4_chunk_nonce(transfer_id, chunk_index)
        aad = v4_chunk_aad(transfer_id, chunk_index, flags)
        try:
            return self._aesgcm.decrypt(nonce, ciphertext_with_tag, associated_data=aad)
        except InvalidTag as exc:
            raise DecryptionError(
                f"Chunk {chunk_index} authentication failed: wrong passphrase or corrupted data"
            ) from exc
