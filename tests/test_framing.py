"""Unit tests for framing, compression, FEC, and interleaving."""

import pytest

from acoustic_modem import (
    DEFAULT_PROFILE,
    HEADER_ENCODED_LEN,
    MAX_PAYLOAD_BYTES,
    DecryptionError,
    FramingError,
    decode_body,
    decode_frame,
    decode_header,
    deinterleave,
    encode_frame,
    get_profile,
    interleave,
)


def test_interleave_deinterleave_roundtrip():
    for length in [0, 1, 2, 7, 8, 10, 63, 255, 510]:
        data = bytes(i % 256 for i in range(length))
        for depth in [1, 4, 8, 16]:
            mixed = interleave(data, depth)
            assert len(mixed) == length
            assert deinterleave(mixed, depth) == data


@pytest.mark.parametrize("profile_name", ["audible-robust", "audible-fast", "ultrasonic"])
def test_plaintext_roundtrip_all_profiles(profile_name):
    profile = get_profile(profile_name)
    msg = "Hello from laptop A! 🎙️ Καλημέρα"
    frame = encode_frame(msg, profile)
    decoded = decode_frame(frame, profile)

    assert decoded.text == msg
    assert decoded.encrypted is False
    assert decoded.header_errors_corrected == 0
    assert decoded.body_errors_corrected == 0


def test_max_payload_size_and_overflow():
    profile = get_profile(DEFAULT_PROFILE)
    max_msg = "A" * MAX_PAYLOAD_BYTES
    frame = encode_frame(max_msg, profile)
    decoded = decode_frame(frame, profile)
    assert decoded.text == max_msg
    assert decoded.compressed is True

    with pytest.raises(ValueError, match="Message too large"):
        encode_frame("A" * (MAX_PAYLOAD_BYTES + 1), profile)


def test_compression_flag_behavior():
    profile = get_profile(DEFAULT_PROFILE)

    tiny_frame = encode_frame("hi", profile)
    tiny_decoded = decode_frame(tiny_frame, profile)
    assert tiny_decoded.compressed is False
    assert tiny_decoded.text == "hi"

    rep_frame = encode_frame("repeat this sentence! " * 20, profile)
    rep_decoded = decode_frame(rep_frame, profile)
    assert rep_decoded.compressed is True
    assert rep_decoded.text == "repeat this sentence! " * 20


def test_encrypted_frame_roundtrip_and_errors():
    profile = get_profile(DEFAULT_PROFILE)
    msg = "Meet at 18:00 near the north gate."
    frame = encode_frame(msg, profile, passphrase="shared-secret")

    decoded = decode_frame(frame, profile, passphrase="shared-secret")
    assert decoded.text == msg
    assert decoded.encrypted is True

    with pytest.raises(FramingError, match="passphrase is required"):
        decode_frame(frame, profile, passphrase=None)

    with pytest.raises(DecryptionError):
        decode_frame(frame, profile, passphrase="wrong-secret")


def test_header_fec_recovers_up_to_4_corrupted_bytes():
    profile = get_profile(DEFAULT_PROFILE)
    frame = bytearray(encode_frame("Header resilience test", profile))

    # Corrupt 4 bytes in the 18-byte RS-protected v3 header (rs_nsym=8 -> t=4)
    for idx in (0, 4, 10, 15):
        frame[idx] ^= 0xFF

    header = decode_header(bytes(frame[:HEADER_ENCODED_LEN]))
    assert header.header_errors_corrected == 4

    decoded = decode_body(bytes(frame[HEADER_ENCODED_LEN:]), header, profile)
    assert decoded.text == "Header resilience test"
    assert decoded.header_errors_corrected == 4


def test_header_fec_fails_when_overwhelmed():
    profile = get_profile(DEFAULT_PROFILE)
    frame = bytearray(encode_frame("Too many header errors", profile))

    # Corrupt 5 bytes (> t=4)
    for idx in (0, 1, 2, 3, 4):
        frame[idx] ^= 0xFF

    with pytest.raises(FramingError, match="Header FEC failed"):
        decode_header(bytes(frame[:HEADER_ENCODED_LEN]))


def test_body_burst_error_recovery_via_interleaving_and_rs():
    profile = get_profile("audible-robust")  # rs_body_nsym=64 -> t=32 per RS block
    # Create an incompressible-ish ~400-byte message so it spans 2 RS codewords
    msg = "".join(f"{i:03d}:{(i * 73) % 97:02d}-" for i in range(55))
    frame = bytearray(encode_frame(msg, profile))

    # Zero out a contiguous 40-byte burst in the interleaved body.
    # Without interleaving, a 40-byte burst in a single RS block (t=32) would fail!
    burst_start = HEADER_ENCODED_LEN + 20
    for idx in range(burst_start, burst_start + 40):
        frame[idx] = 0x00

    decoded = decode_frame(bytes(frame), profile)
    assert decoded.text == msg
    assert decoded.body_errors_corrected > 0


def test_body_unrecoverable_corruption_raises():
    profile = get_profile("audible-fast")  # rs_body_nsym=32 -> t=16
    frame = bytearray(encode_frame("short message", profile))

    # Destroy nearly the entire body
    for idx in range(HEADER_ENCODED_LEN, len(frame)):
        frame[idx] ^= 0xAA

    with pytest.raises(FramingError, match="Body FEC failed"):
        decode_frame(bytes(frame), profile)
