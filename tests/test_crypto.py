"""Unit tests for passphrase-based AES-256-GCM encryption."""

import pytest

from acoustic_modem.crypto import (
    NONCE_LEN,
    SALT_LEN,
    DecryptionError,
    decrypt_bytes,
    encrypt_bytes,
)


def test_encrypt_decrypt_roundtrip_ascii_and_unicode():
    for text in ["", "Hello, acoustic modem!", "Καλημέρα 🎙️🔊 日本語"]:
        plaintext = text.encode("utf-8")
        blob = encrypt_bytes(plaintext, "correct-horse-battery-staple")
        assert decrypt_bytes(blob, "correct-horse-battery-staple") == plaintext


def test_random_salt_and_nonce_produce_distinct_ciphertexts():
    plaintext = b"same message"
    blob1 = encrypt_bytes(plaintext, "secret")
    blob2 = encrypt_bytes(plaintext, "secret")
    assert blob1 != blob2
    assert decrypt_bytes(blob1, "secret") == plaintext
    assert decrypt_bytes(blob2, "secret") == plaintext


def test_wrong_passphrase_raises():
    blob = encrypt_bytes(b"top secret", "right-passphrase")
    with pytest.raises(DecryptionError):
        decrypt_bytes(blob, "wrong-passphrase")


def test_empty_passphrase_rejected():
    with pytest.raises(ValueError):
        encrypt_bytes(b"hello", "")

    blob = encrypt_bytes(b"hello", "valid")
    with pytest.raises(DecryptionError):
        decrypt_bytes(blob, "")


@pytest.mark.parametrize(
    "flip_index",
    [
        0,                       # salt
        SALT_LEN,                # nonce
        SALT_LEN + NONCE_LEN,    # ciphertext
        -1,                      # auth tag
    ],
)
def test_tampered_blob_raises(flip_index):
    blob = bytearray(encrypt_bytes(b"integrity check payload", "pass123"))
    blob[flip_index] ^= 0x01
    with pytest.raises(DecryptionError):
        decrypt_bytes(bytes(blob), "pass123")


def test_truncated_blob_raises():
    with pytest.raises(DecryptionError):
        decrypt_bytes(b"too short", "pass123")
