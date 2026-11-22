"""Optional passphrase-based authenticated encryption (AES-256-GCM + scrypt)."""

import os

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
