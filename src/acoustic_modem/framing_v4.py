"""Protocol v4 framing: 32-bit chunked transfers, Manifest, per-chunk AEAD & bitmap NACKs."""

from __future__ import annotations

from collections.abc import Iterator
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import struct
import zlib

from reedsolo import ReedSolomonError

from .crypto import (
    NONCE_LEN,
    SALT_LEN,
    DecryptionError,
    SessionCipher,
    v4_chunk_aad,
)
from .fec import get_rs_codec, rs_decode_balanced, rs_decode_block, rs_encode_balanced
from .framing import (
    CRC32_FORMAT,
    CRC32_LEN,
    PAYLOAD_CHAT,
    PAYLOAD_FILE,
    PAYLOAD_TEXT,
    SHA256_LEN,
    FramingError,
    _crc32,
    _sanitize_filename,
    deinterleave,
    interleave,
)
from .profiles import AudioProfile

PROTOCOL_V4 = 4

PKT_MANIFEST = 0
PKT_DATA = 1
PKT_ACK = 2
PKT_NACK_BITMAP = 3
PKT_BURST_END = 4

V4_FLAG_ENCRYPTED = 0x01
V4_FLAG_COMPRESSED = 0x02
V4_FLAG_FINAL = 0x04

COMP_NONE = 0
COMP_ZLIB_PER_CHUNK = 1

# Raw v4 header (20 B):
# version(1B), packet_type(1B), flags(1B), reserved(1B),
# transfer_id(4B), seq_index(4B), total_chunks(4B), body_len(2B), header_crc16(2B)
V4_HEADER_FORMAT = ">BBBBIIIHH"
V4_HEADER_PREFIX_FORMAT = ">BBBBIIIH"
V4_HEADER_RAW_LEN = struct.calcsize(V4_HEADER_FORMAT)  # 20 bytes
V4_HEADER_RS_NSYM = 12
V4_HEADER_ENCODED_LEN = V4_HEADER_RAW_LEN + V4_HEADER_RS_NSYM  # 32 bytes

_MANIFEST_FIXED_FMT = ">BBQI I32sH".replace(" ", "")  # 1+1+8+4+4+32+2 = 52 B
_MANIFEST_FIXED_LEN = struct.calcsize(_MANIFEST_FIXED_FMT)

_COMPRESS_PROBE_BYTES = 32_768
_INCOMPRESSIBLE_PREFIXES = (
    b"PK\x03\x04",      # ZIP / DOCX / XLSX / JAR / APK
    b"PK\x05\x06",      # empty ZIP
    b"\x1f\x8b",        # gzip
    b"\x89PNG\r\n\x1a\n",  # PNG
    b"\xff\xd8\xff",    # JPEG
    b"\x28\xb5\x2f\xfd",  # zstd
    b"7z\xbc\xaf\x27\x1c",  # 7-Zip
    b"OggS",            # Ogg / Opus / Vorbis
    b"ID3",             # MP3 with ID3 tag
    b"\xff\xfb",        # MP3 frame sync
    b"\xff\xf3",        # MP3 frame sync
    b"BZh",             # bzip2
    b"\xfd7zXZ\x00",    # xz
    b"fLaC",            # FLAC
)


def crc16_ccitt(data: bytes) -> int:
    """Compute CRC-16/CCITT-FALSE (poly 0x1021, init 0xFFFF)."""
    crc = 0xFFFF
    for byte in data:
        crc ^= byte << 8
        for _ in range(8):
            if crc & 0x8000:
                crc = ((crc << 1) ^ 0x1021) & 0xFFFF
            else:
                crc = (crc << 1) & 0xFFFF
    return crc


@dataclass(frozen=True)
class PacketHeaderV4:
    """Decoded Protocol v4 packet header (32-byte RS+CRC16 protected)."""

    version: int
    packet_type: int
    flags: int
    transfer_id: int
    seq_index: int
    total_chunks: int
    body_len: int
    header_errors_corrected: int = 0

    @property
    def chunk_index(self) -> int:
        return self.seq_index

    @property
    def is_encrypted(self) -> bool:
        return bool(self.flags & V4_FLAG_ENCRYPTED)

    @property
    def is_compressed(self) -> bool:
        return bool(self.flags & V4_FLAG_COMPRESSED)

    @property
    def is_final(self) -> bool:
        return bool(self.flags & V4_FLAG_FINAL)

    @property
    def is_manifest(self) -> bool:
        return self.packet_type == PKT_MANIFEST

    @property
    def is_data(self) -> bool:
        return self.packet_type == PKT_DATA

    @property
    def is_ack(self) -> bool:
        return self.packet_type == PKT_ACK

    @property
    def is_nack(self) -> bool:
        return self.packet_type == PKT_NACK_BITMAP

    @property
    def is_burst_end(self) -> bool:
        return self.packet_type == PKT_BURST_END


@dataclass(frozen=True)
class TransferManifest:
    """Upfront transfer metadata carried in `PKT_MANIFEST` packets."""

    transfer_id: int
    payload_type: int
    compression_mode: int
    file_size: int
    raw_chunk_size: int
    total_chunks: int
    file_sha256: str  # 64-char lowercase hex
    filename: str | None = None
    encrypted: bool = False
    salt: bytes = b""
    manifest_nonce: bytes = b""

    @property
    def flags(self) -> int:
        f = 0
        if self.encrypted:
            f |= V4_FLAG_ENCRYPTED
        if self.compression_mode == COMP_ZLIB_PER_CHUNK:
            f |= V4_FLAG_COMPRESSED
        return f


# =========================================================
# Smart Compression Probe & Per-Chunk Compression
# =========================================================


def should_compress_sample(sample: bytes) -> bool:
    """Inspect magic headers and compress a <=32 KB sample to decide on compression."""
    if not sample or len(sample) < 64:
        return False
    for magic in _INCOMPRESSIBLE_PREFIXES:
        if sample.startswith(magic):
            return False
    # MP4 / MOV / HEIC (`....ftyp`)
    if len(sample) >= 12 and sample[4:8] == b"ftyp":
        return False
    # WebP (`RIFF....WEBP`)
    if len(sample) >= 12 and sample[:4] == b"RIFF" and sample[8:12] == b"WEBP":
        return False

    probe = sample[:_COMPRESS_PROBE_BYTES]
    compressed = zlib.compress(probe, level=6)
    return len(compressed) < int(0.95 * len(probe))


def should_compress_file(path: str | Path) -> bool:
    """Probe the first 32 KB of a file on disk to decide whether to enable compression."""
    with Path(path).open("rb") as fh:
        sample = fh.read(_COMPRESS_PROBE_BYTES)
    return should_compress_sample(sample)


def compress_chunk_payload(raw_chunk: bytes) -> bytes:
    """Per-chunk zlib (level 6) with 1-byte marker (0x01=compressed, 0x00=raw)."""
    comp = zlib.compress(raw_chunk, level=6)
    if len(comp) < len(raw_chunk):
        return b"\x01" + comp
    return b"\x00" + raw_chunk


def decompress_chunk_payload(stored_chunk: bytes) -> bytes:
    """Reverse `compress_chunk_payload`."""
    if not stored_chunk:
        raise FramingError("Compressed chunk missing 1-byte compression marker")
    marker = stored_chunk[0]
    body = stored_chunk[1:]
    if marker == 0x00:
        return body
    if marker == 0x01:
        try:
            return zlib.decompress(body)
        except zlib.error as exc:
            raise FramingError(f"Per-chunk zlib decompression failed: {exc}") from exc
    raise FramingError(f"Unknown per-chunk compression marker: 0x{marker:02X}")


# =========================================================
# Header & Body Wire Codecs
# =========================================================


def encode_v4_header(
    *,
    packet_type: int,
    flags: int,
    transfer_id: int,
    seq_index: int,
    total_chunks: int,
    body_len: int,
) -> bytes:
    """Encode a 20-byte raw v4 header + CRC-16 + RS(32, 20) parity -> 32 bytes."""
    if not (0 <= packet_type <= 4):
        raise ValueError(f"Invalid v4 packet_type: {packet_type}")
    if not (0 <= body_len <= 0xFFFF):
        raise FramingError(f"v4 body_len out of uint16 range: {body_len}")
    prefix = struct.pack(
        V4_HEADER_PREFIX_FORMAT,
        PROTOCOL_V4,
        packet_type & 0xFF,
        flags & 0xFF,
        0,
        transfer_id & 0xFFFFFFFF,
        seq_index & 0xFFFFFFFF,
        total_chunks & 0xFFFFFFFF,
        body_len & 0xFFFF,
    )
    crc = crc16_ccitt(prefix)
    raw = prefix + struct.pack(">H", crc)
    return bytes(get_rs_codec(V4_HEADER_RS_NSYM).encode(raw))


def decode_v4_header(header_bytes: bytes) -> PacketHeaderV4:
    """RS-decode and CRC-16 verify a 32-byte Protocol v4 header."""
    if len(header_bytes) != V4_HEADER_ENCODED_LEN:
        raise FramingError(
            f"Expected {V4_HEADER_ENCODED_LEN} v4 header bytes, got {len(header_bytes)}"
        )
    try:
        decoded_raw, errs = rs_decode_block(header_bytes, V4_HEADER_RS_NSYM)
    except (ReedSolomonError, ValueError) as exc:
        raise FramingError(f"v4 Header FEC failed: {exc}") from exc

    (
        version,
        packet_type,
        flags,
        _reserved,
        transfer_id,
        seq_index,
        total_chunks,
        body_len,
        rx_crc,
    ) = struct.unpack(V4_HEADER_FORMAT, decoded_raw)

    calc_crc = crc16_ccitt(decoded_raw[:-2])
    if rx_crc != calc_crc:
        raise FramingError(
            f"v4 Header CRC16 mismatch: received {rx_crc:04X}, calculated {calc_crc:04X}"
        )
    if version != PROTOCOL_V4:
        raise FramingError(
            f"Unsupported v4 protocol version {version} (expected {PROTOCOL_V4})"
        )
    if packet_type not in (
        PKT_MANIFEST,
        PKT_DATA,
        PKT_ACK,
        PKT_NACK_BITMAP,
        PKT_BURST_END,
    ):
        raise FramingError(f"Unknown v4 packet_type: {packet_type}")
    if packet_type == PKT_DATA and (total_chunks < 1 or seq_index >= total_chunks):
        raise FramingError(f"Invalid v4 chunk indices: {seq_index}/{total_chunks}")

    return PacketHeaderV4(
        version=version,
        packet_type=packet_type,
        flags=flags,
        transfer_id=transfer_id,
        seq_index=seq_index,
        total_chunks=total_chunks,
        body_len=body_len,
        header_errors_corrected=errs,
    )


def _protect_v4_body(plain_body: bytes, profile: AudioProfile) -> bytes:
    body_fec = rs_encode_balanced(plain_body, profile.rs_body_nsym)
    body_int = interleave(body_fec, profile.interleave_depth)
    if len(body_int) > 0xFFFF:
        raise FramingError(f"Encoded v4 body exceeds uint16 limit ({len(body_int)} B)")
    return body_int


def decode_v4_raw_body(
    body_bytes: bytes,
    header: PacketHeaderV4,
    profile: AudioProfile,
) -> tuple[bytes, int]:
    """De-interleave and fast-path RS-decode a v4 packet body."""
    if len(body_bytes) != header.body_len:
        raise FramingError(
            f"Expected {header.body_len} v4 body bytes, got {len(body_bytes)}"
        )
    body_fec = deinterleave(body_bytes, profile.interleave_depth)
    try:
        return rs_decode_balanced(body_fec, profile.rs_body_nsym)
    except (ReedSolomonError, ValueError) as exc:
        raise FramingError(f"v4 Body FEC failed: {exc}") from exc


# =========================================================
# Manifest Packet Codec (`PKT_MANIFEST`)
# =========================================================


def encode_v4_manifest(
    manifest: TransferManifest,
    profile: AudioProfile,
    cipher: SessionCipher | None = None,
) -> bytes:
    """Encode a `TransferManifest` into a complete Protocol v4 `PKT_MANIFEST` frame."""
    safe_name = _sanitize_filename(manifest.filename) if manifest.filename else ""
    name_bytes = safe_name.encode("utf-8") if safe_name else b""
    if len(name_bytes) > 0xFFFF:
        raise ValueError("Filename too long")
    digest_bytes = bytes.fromhex(manifest.file_sha256)
    if len(digest_bytes) != SHA256_LEN:
        raise ValueError("Manifest file_sha256 must be a 64-char hex digest")

    inner = (
        struct.pack(
            _MANIFEST_FIXED_FMT,
            manifest.payload_type,
            manifest.compression_mode,
            manifest.file_size,
            manifest.raw_chunk_size,
            manifest.total_chunks,
            digest_bytes,
            len(name_bytes),
        )
        + name_bytes
    )

    flags = manifest.flags
    if cipher is not None:
        nonce = manifest.manifest_nonce if len(manifest.manifest_nonce) == NONCE_LEN else None
        actual_nonce, ct = cipher.encrypt_manifest(inner, manifest.transfer_id, nonce=nonce)
        plain_body = cipher.salt + actual_nonce + ct
        flags |= V4_FLAG_ENCRYPTED
    else:
        plain_body = inner + struct.pack(CRC32_FORMAT, _crc32(inner))
        flags &= ~V4_FLAG_ENCRYPTED

    body_int = _protect_v4_body(plain_body, profile)
    header = encode_v4_header(
        packet_type=PKT_MANIFEST,
        flags=flags,
        transfer_id=manifest.transfer_id,
        seq_index=0,
        total_chunks=manifest.total_chunks,
        body_len=len(body_int),
    )
    return header + body_int


def decode_v4_manifest(
    body_bytes: bytes,
    header: PacketHeaderV4,
    profile: AudioProfile,
    passphrase: str | None = None,
) -> tuple[TransferManifest, SessionCipher | None, int]:
    """Decode & authenticate a `PKT_MANIFEST` body.

    Raises `DecryptionError` immediately if encrypted and passphrase is wrong/missing.
    Returns `(TransferManifest, SessionCipher | None, body_errors_corrected)`.
    """
    if not header.is_manifest:
        raise FramingError("Expected PKT_MANIFEST header")
    plain_body, body_errs = decode_v4_raw_body(body_bytes, header, profile)

    cipher: SessionCipher | None = None
    salt = b""
    nonce = b""

    if header.is_encrypted:
        if len(plain_body) < SALT_LEN + NONCE_LEN + 16:
            raise FramingError("Encrypted v4 manifest body truncated")
        salt = plain_body[:SALT_LEN]
        nonce = plain_body[SALT_LEN : SALT_LEN + NONCE_LEN]
        ct = plain_body[SALT_LEN + NONCE_LEN :]
        if not passphrase:
            raise DecryptionError("Transfer is encrypted; a passphrase is required")
        cipher = SessionCipher.from_salt(passphrase, salt)
        inner = cipher.decrypt_manifest(ct, header.transfer_id, nonce)
    else:
        if len(plain_body) < _MANIFEST_FIXED_LEN + CRC32_LEN:
            raise FramingError("Unencrypted v4 manifest body truncated")
        inner = plain_body[:-CRC32_LEN]
        rx_crc = struct.unpack(CRC32_FORMAT, plain_body[-CRC32_LEN:])[0]
        calc_crc = _crc32(inner)
        if rx_crc != calc_crc:
            raise FramingError(
                f"Manifest CRC32 mismatch: received {rx_crc:08X}, calculated {calc_crc:08X}"
            )

    if len(inner) < _MANIFEST_FIXED_LEN:
        raise FramingError("Manifest inner record truncated")
    (
        payload_type,
        compression_mode,
        file_size,
        raw_chunk_size,
        total_chunks,
        digest_bytes,
        name_len,
    ) = struct.unpack(_MANIFEST_FIXED_FMT, inner[:_MANIFEST_FIXED_LEN])

    if payload_type not in (PAYLOAD_TEXT, PAYLOAD_FILE, PAYLOAD_CHAT):
        raise FramingError(f"Unknown v4 payload_type: {payload_type}")
    if compression_mode not in (COMP_NONE, COMP_ZLIB_PER_CHUNK):
        raise FramingError(f"Unknown v4 compression_mode: {compression_mode}")
    if len(inner) < _MANIFEST_FIXED_LEN + name_len:
        raise FramingError("Manifest filename truncated")

    filename: str | None = None
    if name_len > 0:
        try:
            raw_name = inner[_MANIFEST_FIXED_LEN : _MANIFEST_FIXED_LEN + name_len].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FramingError(f"Invalid manifest filename UTF-8: {exc}") from exc
        filename = _sanitize_filename(raw_name)

    manifest = TransferManifest(
        transfer_id=header.transfer_id,
        payload_type=payload_type,
        compression_mode=compression_mode,
        file_size=file_size,
        raw_chunk_size=raw_chunk_size,
        total_chunks=total_chunks,
        file_sha256=digest_bytes.hex(),
        filename=filename,
        encrypted=header.is_encrypted,
        salt=salt,
        manifest_nonce=nonce,
    )
    return manifest, cipher, body_errs


# =========================================================
# Data Chunk Codec (`PKT_DATA`)
# =========================================================


def encode_v4_data_chunk(
    raw_chunk: bytes,
    *,
    transfer_id: int,
    chunk_index: int,
    total_chunks: int,
    compression_mode: int,
    profile: AudioProfile,
    cipher: SessionCipher | None = None,
) -> bytes:
    """Encode a single Protocol v4 `PKT_DATA` chunk frame."""
    flags = 0
    if compression_mode == COMP_ZLIB_PER_CHUNK:
        payload = compress_chunk_payload(raw_chunk)
        flags |= V4_FLAG_COMPRESSED
    else:
        payload = raw_chunk

    if cipher is not None:
        flags |= V4_FLAG_ENCRYPTED
        protected_chunk = cipher.encrypt_chunk(payload, transfer_id, chunk_index, flags)
    else:
        aad = v4_chunk_aad(transfer_id, chunk_index, flags)
        crc = _crc32(aad + payload)
        protected_chunk = payload + struct.pack(CRC32_FORMAT, crc)

    body_int = _protect_v4_body(protected_chunk, profile)
    header = encode_v4_header(
        packet_type=PKT_DATA,
        flags=flags,
        transfer_id=transfer_id,
        seq_index=chunk_index,
        total_chunks=total_chunks,
        body_len=len(body_int),
    )
    return header + body_int


def verify_or_decrypt_v4_chunk_blob(
    protected_chunk: bytes,
    *,
    transfer_id: int,
    chunk_index: int,
    flags: int,
    cipher: SessionCipher | None = None,
) -> bytes:
    """Verify CRC32 (unencrypted) or AES-256-GCM AEAD (encrypted) on a decoded chunk blob.

    Returns the chunk payload (still per-chunk compressed if `V4_FLAG_COMPRESSED` is set).
    """
    if flags & V4_FLAG_ENCRYPTED:
        if cipher is None:
            raise DecryptionError("SessionCipher required to decrypt v4 data chunk")
        return cipher.decrypt_chunk(protected_chunk, transfer_id, chunk_index, flags)

    if len(protected_chunk) < CRC32_LEN:
        raise FramingError("v4 data chunk shorter than CRC32 trailer")
    payload = protected_chunk[:-CRC32_LEN]
    rx_crc = struct.unpack(CRC32_FORMAT, protected_chunk[-CRC32_LEN:])[0]
    aad = v4_chunk_aad(transfer_id, chunk_index, flags)
    calc_crc = _crc32(aad + payload)
    if rx_crc != calc_crc:
        raise FramingError(
            f"Chunk {chunk_index} CRC32 mismatch: received {rx_crc:08X}, calculated {calc_crc:08X}"
        )
    return payload


def decode_v4_data_chunk(
    body_bytes: bytes,
    header: PacketHeaderV4,
    profile: AudioProfile,
    cipher: SessionCipher | None = None,
) -> tuple[bytes, int]:
    """RS-decode and verify/decrypt a `PKT_DATA` body.

    Returns `(verified_chunk_payload, body_errors_corrected)` where
    `verified_chunk_payload` is ready to store in `CheckpointStore` (still
    per-chunk compressed if `header.is_compressed` is True).
    """
    if not header.is_data:
        raise FramingError("Expected PKT_DATA header")
    protected_chunk, body_errs = decode_v4_raw_body(body_bytes, header, profile)
    verified = verify_or_decrypt_v4_chunk_blob(
        protected_chunk,
        transfer_id=header.transfer_id,
        chunk_index=header.seq_index,
        flags=header.flags,
        cipher=cipher,
    )
    return verified, body_errs


# =========================================================
# ARQ Control Packets (`PKT_ACK`, `PKT_BURST_END`, `PKT_NACK_BITMAP`)
# =========================================================


def encode_v4_ack(
    transfer_id: int,
    window_start: int = 0,
    total_chunks: int = 0,
    *,
    final: bool = False,
) -> bytes:
    """Build a compact 32-byte header-only Protocol v4 ACK control frame."""
    flags = V4_FLAG_FINAL if final else 0
    return encode_v4_header(
        packet_type=PKT_ACK,
        flags=flags,
        transfer_id=transfer_id,
        seq_index=window_start,
        total_chunks=total_chunks,
        body_len=0,
    )


def encode_v4_burst_end(
    transfer_id: int,
    window_start: int,
    total_chunks: int,
    *,
    final: bool = False,
) -> bytes:
    """Build a compact 32-byte header-only end-of-superframe marker."""
    flags = V4_FLAG_FINAL if final else 0
    return encode_v4_header(
        packet_type=PKT_BURST_END,
        flags=flags,
        transfer_id=transfer_id,
        seq_index=window_start,
        total_chunks=total_chunks,
        body_len=0,
    )


def encode_v4_nack_bitmap(
    transfer_id: int,
    window_start: int,
    window_len: int,
    missing_chunks: list[int],
    profile: AudioProfile,
    *,
    total_chunks: int = 0,
) -> bytes:
    """Build a compact windowed bitmap NACK requesting missing chunks in `[window_start, window_start + window_len)`."""
    if window_len < 1 or window_len > 0xFFFF:
        raise ValueError(f"window_len out of range: {window_len}")
    n_bytes = math.ceil(window_len / 8)
    bitmap = bytearray(n_bytes)
    for idx in missing_chunks:
        rel = idx - window_start
        if 0 <= rel < window_len:
            bitmap[rel // 8] |= 1 << (rel % 8)

    raw_payload = struct.pack(">H", window_len) + bytes(bitmap)
    crc = _crc32(raw_payload)
    protected = raw_payload + struct.pack(CRC32_FORMAT, crc)
    body_int = _protect_v4_body(protected, profile)
    header = encode_v4_header(
        packet_type=PKT_NACK_BITMAP,
        flags=0,
        transfer_id=transfer_id,
        seq_index=window_start,
        total_chunks=total_chunks,
        body_len=len(body_int),
    )
    return header + body_int


def decode_v4_nack_bitmap(
    body_bytes: bytes,
    header: PacketHeaderV4,
    profile: AudioProfile,
) -> list[int]:
    """Decode sorted missing chunk indices from a `PKT_NACK_BITMAP` body."""
    if not header.is_nack:
        raise FramingError("Expected PKT_NACK_BITMAP header")
    protected, _ = decode_v4_raw_body(body_bytes, header, profile)
    if len(protected) < 2 + CRC32_LEN:
        raise FramingError("NACK bitmap payload truncated")
    raw_payload = protected[:-CRC32_LEN]
    rx_crc = struct.unpack(CRC32_FORMAT, protected[-CRC32_LEN:])[0]
    if rx_crc != _crc32(raw_payload):
        raise FramingError("NACK bitmap CRC32 mismatch")

    (window_len,) = struct.unpack(">H", raw_payload[:2])
    bitmap = raw_payload[2:]
    expected_bytes = math.ceil(window_len / 8)
    if len(bitmap) != expected_bytes:
        raise FramingError(
            f"NACK bitmap length mismatch: expected {expected_bytes}, got {len(bitmap)}"
        )

    missing: list[int] = []
    base = header.seq_index
    for rel in range(window_len):
        if bitmap[rel // 8] & (1 << (rel % 8)):
            missing.append(base + rel)
    return missing


# =========================================================
# Constant-Memory Streaming File & Bytes Encoders
# =========================================================


def _stream_file_sha256(path: Path) -> tuple[int, str]:
    h = hashlib.sha256()
    total = 0
    with path.open("rb") as fh:
        while True:
            buf = fh.read(65_536)
            if not buf:
                break
            h.update(buf)
            total += len(buf)
    return total, h.hexdigest()


def prepare_v4_file_transfer(
    path: str | Path,
    profile: AudioProfile,
    *,
    passphrase: str | None = None,
    binary: bool | None = None,
    max_bytes: int | None = None,
    transfer_id: int | None = None,
    salt: bytes | None = None,
    manifest_nonce: bytes | None = None,
    compress: bool | None = None,
) -> tuple[TransferManifest, bytes, SessionCipher | None]:
    """Inspect a file on disk in O(1) RAM and construct its v4 Manifest & SessionCipher."""
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")

    limit = max_bytes if max_bytes is not None else profile.max_transfer_bytes
    file_size, sha256_hex = _stream_file_sha256(file_path)
    if file_size > limit:
        raise ValueError(
            f"Payload too large ({file_size} bytes, max {limit} bytes for profile '{profile.name}')"
        )

    if binary is None:
        is_text = file_path.suffix.lower() == ".txt" and file_size <= 1_048_576
        if is_text:
            with file_path.open("rb") as fh:
                sample = fh.read(65_536)
            if b"\x00" in sample:
                is_text = False
            else:
                try:
                    sample.decode("utf-8")
                except UnicodeDecodeError:
                    is_text = False
        ptype = PAYLOAD_TEXT if is_text else PAYLOAD_FILE
    else:
        ptype = PAYLOAD_FILE if binary else PAYLOAD_TEXT

    use_comp = should_compress_file(file_path) if compress is None else compress
    comp_mode = COMP_ZLIB_PER_CHUNK if use_comp else COMP_NONE

    raw_chunk_size = profile.chunk_payload_bytes
    total_chunks = max(1, math.ceil(file_size / raw_chunk_size))
    tid = (
        transfer_id & 0xFFFFFFFF
        if transfer_id is not None
        else int.from_bytes(os.urandom(4), "big")
    )

    cipher: SessionCipher | None = None
    actual_salt = b""
    actual_nonce = b""
    if passphrase is not None:
        if not passphrase:
            raise ValueError("Passphrase must not be empty when encryption is enabled")
        cipher = SessionCipher.create(passphrase, salt=salt)
        actual_salt = cipher.salt
        actual_nonce = (
            manifest_nonce if manifest_nonce is not None else os.urandom(NONCE_LEN)
        )

    manifest = TransferManifest(
        transfer_id=tid,
        payload_type=ptype,
        compression_mode=comp_mode,
        file_size=file_size,
        raw_chunk_size=raw_chunk_size,
        total_chunks=total_chunks,
        file_sha256=sha256_hex,
        filename=file_path.name if ptype == PAYLOAD_FILE else None,
        encrypted=cipher is not None,
        salt=actual_salt,
        manifest_nonce=actual_nonce,
    )
    manifest_frame = encode_v4_manifest(manifest, profile, cipher=cipher)
    return manifest, manifest_frame, cipher


def iter_encode_v4_file(
    path: str | Path,
    profile: AudioProfile,
    *,
    manifest: TransferManifest,
    cipher: SessionCipher | None = None,
    chunk_indices: list[int] | None = None,
    include_manifest: bool = True,
    repeat_manifest_every: int | None = None,
) -> Iterator[tuple[int, bytes]]:
    """Stream encoded Protocol v4 frames directly from disk in O(1) RAM.

    Yields `(chunk_index, frame_bytes)` where `chunk_index == -1` denotes a
    `PKT_MANIFEST` frame and `chunk_index >= 0` denotes `PKT_DATA(chunk_index)`.
    """
    file_path = Path(path)
    manifest_frame = encode_v4_manifest(manifest, profile, cipher=cipher)

    if chunk_indices is None:
        indices = range(manifest.total_chunks)
    else:
        indices = [i for i in chunk_indices if 0 <= i < manifest.total_chunks]

    if repeat_manifest_every is None and profile.ofdm is not None:
        repeat_manifest_every = profile.ofdm.superframe_chunks

    with file_path.open("rb") as fh:
        emitted = 0
        for idx in indices:
            if include_manifest and (
                emitted == 0
                or (repeat_manifest_every and emitted % repeat_manifest_every == 0)
            ):
                yield -1, manifest_frame
            fh.seek(idx * manifest.raw_chunk_size)
            raw_chunk = fh.read(manifest.raw_chunk_size)
            frame = encode_v4_data_chunk(
                raw_chunk,
                transfer_id=manifest.transfer_id,
                chunk_index=idx,
                total_chunks=manifest.total_chunks,
                compression_mode=manifest.compression_mode,
                profile=profile,
                cipher=cipher,
            )
            yield idx, frame
            emitted += 1


def encode_v4_bytes_transfer(
    data: bytes,
    profile: AudioProfile,
    *,
    payload_type: int = PAYLOAD_TEXT,
    filename: str | None = None,
    passphrase: str | None = None,
    max_bytes: int | None = None,
    transfer_id: int | None = None,
    compress: bool | None = None,
) -> tuple[TransferManifest, list[bytes]]:
    """Encode an in-memory bytes/text payload into Protocol v4 frames (manifest + chunks)."""
    limit = max_bytes if max_bytes is not None else profile.max_transfer_bytes
    if len(data) > limit:
        raise ValueError(
            f"Payload too large ({len(data)} bytes, max {limit} bytes for profile '{profile.name}')"
        )

    use_comp = should_compress_sample(data) if compress is None else compress
    comp_mode = COMP_ZLIB_PER_CHUNK if use_comp else COMP_NONE
    raw_chunk_size = profile.chunk_payload_bytes
    total_chunks = max(1, math.ceil(len(data) / raw_chunk_size))
    tid = (
        transfer_id & 0xFFFFFFFF
        if transfer_id is not None
        else int.from_bytes(os.urandom(4), "big")
    )

    cipher: SessionCipher | None = None
    actual_salt = b""
    actual_nonce = b""
    if passphrase is not None:
        if not passphrase:
            raise ValueError("Passphrase must not be empty when encryption is enabled")
        cipher = SessionCipher.create(passphrase)
        actual_salt = cipher.salt
        actual_nonce = os.urandom(NONCE_LEN)

    manifest = TransferManifest(
        transfer_id=tid,
        payload_type=payload_type,
        compression_mode=comp_mode,
        file_size=len(data),
        raw_chunk_size=raw_chunk_size,
        total_chunks=total_chunks,
        file_sha256=hashlib.sha256(data).hexdigest(),
        filename=filename,
        encrypted=cipher is not None,
        salt=actual_salt,
        manifest_nonce=actual_nonce,
    )
    manifest_frame = encode_v4_manifest(manifest, profile, cipher=cipher)
    repeat_every = profile.ofdm.superframe_chunks if profile.ofdm is not None else 32

    frames: list[bytes] = []
    for idx in range(total_chunks):
        if idx == 0 or (repeat_every and idx % repeat_every == 0):
            frames.append(manifest_frame)
        slice_bytes = data[idx * raw_chunk_size : (idx + 1) * raw_chunk_size]
        frames.append(
            encode_v4_data_chunk(
                slice_bytes,
                transfer_id=tid,
                chunk_index=idx,
                total_chunks=total_chunks,
                compression_mode=comp_mode,
                profile=profile,
                cipher=cipher,
            )
        )
    return manifest, frames


# =========================================================
# Manual Resume Chunk-Range Helpers (`0,5-12,18`)
# =========================================================


def parse_chunk_ranges(spec: str, total_chunks: int | None = None) -> list[int]:
    """Parse a range specification like `'0,5-12,18'` into sorted unique indices."""
    indices: set[int] = set()
    for part in spec.split(","):
        token = part.strip()
        if not token:
            continue
        if "-" in token:
            lo_s, hi_s = token.split("-", 1)
            lo = int(lo_s.strip())
            hi = int(hi_s.strip())
            if lo < 0 or hi < lo:
                raise ValueError(f"Invalid chunk range: '{token}'")
            for i in range(lo, hi + 1):
                if total_chunks is None or i < total_chunks:
                    indices.add(i)
        else:
            idx = int(token)
            if idx < 0:
                raise ValueError(f"Invalid negative chunk index: {idx}")
            if total_chunks is None or idx < total_chunks:
                indices.add(idx)
    return sorted(indices)


def format_chunk_ranges(indices: list[int]) -> str:
    """Compress sorted chunk indices `[0, 5, 6, 7, 12]` into `'0,5-7,12'`."""
    if not indices:
        return ""
    uniq = sorted(set(indices))
    ranges: list[str] = []
    start = prev = uniq[0]
    for idx in uniq[1:]:
        if idx == prev + 1:
            prev = idx
        else:
            ranges.append(f"{start}-{prev}" if prev > start else str(start))
            start = prev = idx
    ranges.append(f"{start}-{prev}" if prev > start else str(start))
    return ",".join(ranges)
