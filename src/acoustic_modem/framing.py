"""Framing, compression, Reed-Solomon FEC, and byte interleaving."""

from dataclasses import dataclass
import math
import struct
import zlib

from reedsolo import RSCodec, ReedSolomonError

from .crypto import decrypt_bytes, encrypt_bytes
from .profiles import AudioProfile

PROTOCOL_VERSION = 2
MAX_PAYLOAD_BYTES = 1024

FLAG_ENCRYPTED = 0x01
FLAG_COMPRESSED = 0x02

HEADER_FORMAT = ">BBH"
HEADER_RAW_LEN = struct.calcsize(HEADER_FORMAT)  # 4 bytes
HEADER_RS_NSYM = 6
HEADER_ENCODED_LEN = HEADER_RAW_LEN + HEADER_RS_NSYM  # 10 bytes

CRC32_FORMAT = ">I"
CRC32_LEN = struct.calcsize(CRC32_FORMAT)  # 4 bytes


class FramingError(Exception):
    """Raised when frame header or body cannot be parsed or corrected."""


@dataclass(frozen=True)
class FrameHeader:
    """Decoded frame header metadata."""

    version: int
    flags: int
    body_len: int
    header_errors_corrected: int = 0

    @property
    def is_encrypted(self) -> bool:
        return bool(self.flags & FLAG_ENCRYPTED)

    @property
    def is_compressed(self) -> bool:
        return bool(self.flags & FLAG_COMPRESSED)


@dataclass(frozen=True)
class DecodedMessage:
    """Decoded UTF-8 message along with link-layer diagnostics."""

    text: str
    encrypted: bool
    compressed: bool
    header_errors_corrected: int
    body_errors_corrected: int


def _crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _rs_encode_balanced(data: bytes, nsym: int) -> bytes:
    """RS-encode data across balanced codewords to maximize burst-error tolerance."""
    max_data = 255 - nsym
    n_blocks = max(1, math.ceil(len(data) / max_data))
    q, r = divmod(len(data), n_blocks)
    codec = RSCodec(nsym)

    out = bytearray()
    pos = 0
    for i in range(n_blocks):
        chunk_len = q + (1 if i < r else 0)
        out.extend(codec.encode(data[pos : pos + chunk_len]))
        pos += chunk_len
    return bytes(out)


def _rs_decode_balanced(encoded: bytes, nsym: int) -> tuple[bytes, int]:
    """RS-decode balanced codewords produced by `_rs_encode_balanced`."""
    total_len = len(encoded)
    if total_len < nsym:
        raise FramingError("Encoded body shorter than RS parity length")

    n_blocks = max(1, math.ceil(total_len / 255))
    data_len = total_len - n_blocks * nsym
    if data_len < 0:
        raise FramingError("Invalid encoded body length for RS parameters")

    q, r = divmod(data_len, n_blocks)
    codec = RSCodec(nsym)

    out = bytearray()
    total_errors = 0
    pos = 0
    for i in range(n_blocks):
        block_len = q + (1 if i < r else 0) + nsym
        block = encoded[pos : pos + block_len]
        pos += block_len
        try:
            decoded_chunk, _, errata_pos = codec.decode(block)
        except ReedSolomonError as exc:
            raise FramingError(f"Body FEC failed: {exc}") from exc
        out.extend(decoded_chunk)
        total_errors += len(errata_pos)

    return bytes(out), total_errors


def interleave(data: bytes, depth: int) -> bytes:
    """Matrix-interleave bytes across `depth` rows to spread burst errors.

    Zero padding overhead; exact inverse of `deinterleave`.
    """
    if depth < 1:
        raise ValueError("Interleave depth must be >= 1")
    n = len(data)
    if depth == 1 or n <= 1:
        return bytes(data)

    stride = math.ceil(n / depth)
    return b"".join(data[col::stride] for col in range(stride))


def deinterleave(data: bytes, depth: int) -> bytes:
    """Reverse `interleave(data, depth)`."""
    if depth < 1:
        raise ValueError("Interleave depth must be >= 1")
    n = len(data)
    if depth == 1 or n <= 1:
        return bytes(data)

    stride = math.ceil(n / depth)
    out = bytearray(n)
    pos = 0
    for col in range(stride):
        col_len = (n - 1 - col) // stride + 1
        out[col::stride] = data[pos : pos + col_len]
        pos += col_len
    return bytes(out)


def encode_frame(
    text: str,
    profile: AudioProfile,
    passphrase: str | None = None,
) -> bytes:
    """Encode a UTF-8 message into a FEC-protected, interleaved frame."""
    raw = text.encode("utf-8")
    if len(raw) > MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"Message too large ({len(raw)} bytes, max {MAX_PAYLOAD_BYTES} bytes)"
        )

    flags = 0
    payload = raw

    compressed = zlib.compress(raw, level=9)
    if len(compressed) < len(raw):
        payload = compressed
        flags |= FLAG_COMPRESSED

    if passphrase is not None:
        if not passphrase:
            raise ValueError("Passphrase must not be empty when encryption is enabled")
        body_plain = encrypt_bytes(payload, passphrase)
        flags |= FLAG_ENCRYPTED
    else:
        body_plain = payload + struct.pack(CRC32_FORMAT, _crc32(payload))

    body_fec = _rs_encode_balanced(body_plain, profile.rs_body_nsym)
    body_interleaved = interleave(body_fec, profile.interleave_depth)

    if len(body_interleaved) > 0xFFFF:
        raise FramingError("Encoded body exceeds 16-bit header length limit")

    header_raw = struct.pack(
        HEADER_FORMAT,
        PROTOCOL_VERSION,
        flags,
        len(body_interleaved),
    )
    header_codec = RSCodec(HEADER_RS_NSYM)
    header_encoded = bytes(header_codec.encode(header_raw))

    return header_encoded + body_interleaved


def decode_header(header_bytes: bytes) -> FrameHeader:
    """Reed-Solomon decode and validate the fixed-size frame header."""
    if len(header_bytes) != HEADER_ENCODED_LEN:
        raise FramingError(
            f"Expected {HEADER_ENCODED_LEN} header bytes, got {len(header_bytes)}"
        )

    header_codec = RSCodec(HEADER_RS_NSYM)
    try:
        decoded_raw, _, errata_pos = header_codec.decode(header_bytes)
    except ReedSolomonError as exc:
        raise FramingError(f"Header FEC failed: {exc}") from exc

    version, flags, body_len = struct.unpack(HEADER_FORMAT, bytes(decoded_raw))
    if version != PROTOCOL_VERSION:
        raise FramingError(
            f"Unsupported protocol version {version} (expected {PROTOCOL_VERSION})"
        )

    return FrameHeader(
        version=version,
        flags=flags,
        body_len=body_len,
        header_errors_corrected=len(errata_pos),
    )


def decode_body(
    body_bytes: bytes,
    header: FrameHeader,
    profile: AudioProfile,
    passphrase: str | None = None,
) -> DecodedMessage:
    """De-interleave, RS-decode, verify/decrypt, and decompress a frame body."""
    if len(body_bytes) != header.body_len:
        raise FramingError(
            f"Expected {header.body_len} body bytes, got {len(body_bytes)}"
        )

    body_fec = deinterleave(body_bytes, profile.interleave_depth)
    body_plain_bytes, body_errors = _rs_decode_balanced(body_fec, profile.rs_body_nsym)

    if header.is_encrypted:
        if passphrase is None:
            raise FramingError("Message is encrypted; a passphrase is required")
        payload = decrypt_bytes(body_plain_bytes, passphrase)
    else:
        if len(body_plain_bytes) < CRC32_LEN:
            raise FramingError("Decoded body too short for CRC32")
        payload = body_plain_bytes[:-CRC32_LEN]
        received_crc = struct.unpack(CRC32_FORMAT, body_plain_bytes[-CRC32_LEN:])[0]
        calculated_crc = _crc32(payload)
        if received_crc != calculated_crc:
            raise FramingError(
                f"CRC32 mismatch: received {received_crc:08X}, "
                f"calculated {calculated_crc:08X}"
            )

    if header.is_compressed:
        try:
            raw = zlib.decompress(payload)
        except zlib.error as exc:
            raise FramingError(f"Decompression failed: {exc}") from exc
    else:
        raw = payload

    try:
        text = raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise FramingError(f"UTF-8 decoding failed: {exc}") from exc

    return DecodedMessage(
        text=text,
        encrypted=header.is_encrypted,
        compressed=header.is_compressed,
        header_errors_corrected=header.header_errors_corrected,
        body_errors_corrected=body_errors,
    )


def decode_frame(
    frame_bytes: bytes,
    profile: AudioProfile,
    passphrase: str | None = None,
) -> DecodedMessage:
    """Convenience helper to decode a complete frame (header + body)."""
    if len(frame_bytes) < HEADER_ENCODED_LEN:
        raise FramingError("Frame shorter than header")
    header = decode_header(frame_bytes[:HEADER_ENCODED_LEN])
    body = frame_bytes[HEADER_ENCODED_LEN : HEADER_ENCODED_LEN + header.body_len]
    return decode_body(body, header, profile, passphrase=passphrase)
