"""Offline laptop-to-laptop acoustic text communicator (v2)."""

from .crypto import DecryptionError, decrypt_bytes, encrypt_bytes
from .framing import (
    FLAG_COMPRESSED,
    FLAG_ENCRYPTED,
    HEADER_ENCODED_LEN,
    MAX_PAYLOAD_BYTES,
    PROTOCOL_VERSION,
    DecodedMessage,
    FrameHeader,
    FramingError,
    decode_body,
    decode_frame,
    decode_header,
    deinterleave,
    encode_frame,
    interleave,
)
from .profiles import DEFAULT_PROFILE, PROFILES, AudioProfile, get_profile

__all__ = [
    "AudioProfile",
    "DEFAULT_PROFILE",
    "PROFILES",
    "get_profile",
    "DecryptionError",
    "encrypt_bytes",
    "decrypt_bytes",
    "FLAG_COMPRESSED",
    "FLAG_ENCRYPTED",
    "HEADER_ENCODED_LEN",
    "MAX_PAYLOAD_BYTES",
    "PROTOCOL_VERSION",
    "DecodedMessage",
    "FrameHeader",
    "FramingError",
    "decode_body",
    "decode_frame",
    "decode_header",
    "deinterleave",
    "encode_frame",
    "interleave",
]
