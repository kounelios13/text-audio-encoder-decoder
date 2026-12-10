"""Protocol v3 framing: unified chunked transfers, envelope, FEC & interleaving."""

from collections import OrderedDict
from dataclasses import dataclass
import hashlib
import math
import os
from pathlib import Path
import struct
import zlib

from reedsolo import RSCodec, ReedSolomonError

from .crypto import decrypt_bytes, encrypt_bytes
from .profiles import AudioProfile

PROTOCOL_VERSION = 3
MAX_PAYLOAD_BYTES = 1024          # Single-frame convenience limit (encode_frame)
MAX_TRANSFER_BYTES = 65536        # 64 KB default cap for multi-packet transfers

PAYLOAD_TEXT = 0
PAYLOAD_FILE = 1
PAYLOAD_CHAT = 2

FLAG_ENCRYPTED = 0x01
FLAG_COMPRESSED = 0x02
FLAG_ACK = 0x04
FLAG_NACK = 0x08

# v3 Header: version(1B), flags(1B), transfer_id(2B), chunk_idx(2B), total_chunks(2B), body_len(2B)
HEADER_FORMAT = ">BBHHHH"
HEADER_RAW_LEN = struct.calcsize(HEADER_FORMAT)  # 10 bytes
HEADER_RS_NSYM = 8
HEADER_ENCODED_LEN = HEADER_RAW_LEN + HEADER_RS_NSYM  # 18 bytes (corrects up to 4 B)

CRC32_FORMAT = ">I"
CRC32_LEN = struct.calcsize(CRC32_FORMAT)  # 4 bytes
SHA256_LEN = 32


class FramingError(Exception):
    """Raised when frame header, chunk, or transfer assembly fails."""


@dataclass(frozen=True)
class FrameHeader:
    """Decoded Protocol v3 chunk header metadata."""

    version: int
    flags: int
    transfer_id: int
    chunk_index: int
    total_chunks: int
    body_len: int
    header_errors_corrected: int = 0

    @property
    def is_encrypted(self) -> bool:
        return bool(self.flags & FLAG_ENCRYPTED)

    @property
    def is_compressed(self) -> bool:
        return bool(self.flags & FLAG_COMPRESSED)

    @property
    def is_ack(self) -> bool:
        return bool(self.flags & FLAG_ACK)

    @property
    def is_nack(self) -> bool:
        return bool(self.flags & FLAG_NACK)


@dataclass(frozen=True)
class ChunkProgress:
    """Progress metadata emitted as chunks of a transfer arrive."""

    transfer_id: int
    chunk_index: int
    total_chunks: int
    received_count: int
    header_errors_corrected: int
    body_errors_corrected: int
    duplicate: bool = False
    bytes_received: int = 0
    total_bytes: int = 0
    throughput_bps: float = 0.0
    eta_seconds: float | None = None
    resumed: bool = False
    filename: str | None = None


@dataclass(frozen=True)
class DecodedMessage:
    """Decoded text message or binary file along with link-layer diagnostics."""

    text: str
    encrypted: bool
    compressed: bool
    header_errors_corrected: int
    body_errors_corrected: int
    payload_type: str = "text"  # "text", "file", or "chat"
    data: bytes = b""
    filename: str | None = None
    sender: str | None = None
    sha256: str = ""
    total_chunks: int = 1
    saved_path: str | None = None
    size_bytes: int | None = None


def _crc32(data: bytes) -> int:
    return zlib.crc32(data) & 0xFFFFFFFF


def _sanitize_filename(name: str | None) -> str | None:
    """Strip directory components and unsafe characters from a received filename."""
    if not name:
        return None
    # Handle both POSIX and Windows separators safely
    base = name.replace("\\", "/").split("/")[-1].strip()
    base = base.replace("\x00", "")
    if not base or base in (".", ".."):
        return "received.bin"
    return base


def _pack_envelope(
    raw_data: bytes,
    payload_type: int,
    filename: str | None = None,
) -> bytes:
    safe_name = _sanitize_filename(filename) if filename else ""
    name_bytes = safe_name.encode("utf-8") if safe_name else b""
    if len(name_bytes) > 0xFFFF:
        raise ValueError("Filename too long")
    digest = hashlib.sha256(raw_data).digest()
    return (
        struct.pack(">BH", payload_type, len(name_bytes))
        + name_bytes
        + digest
        + raw_data
    )


def _unpack_envelope(blob: bytes) -> tuple[int, str | None, bytes, str]:
    min_len = 3 + SHA256_LEN
    if len(blob) < min_len:
        raise FramingError("Transfer envelope truncated")
    payload_type, name_len = struct.unpack(">BH", blob[:3])
    if payload_type not in (PAYLOAD_TEXT, PAYLOAD_FILE, PAYLOAD_CHAT):
        raise FramingError(f"Unknown payload_type {payload_type}")
    name_end = 3 + name_len
    digest_end = name_end + SHA256_LEN
    if len(blob) < digest_end:
        raise FramingError("Transfer envelope header truncated")
    filename: str | None = None
    if name_len > 0:
        try:
            raw_name = blob[3:name_end].decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FramingError(f"Invalid filename UTF-8: {exc}") from exc
        filename = _sanitize_filename(raw_name)
    expected_digest = blob[name_end:digest_end]
    raw_data = blob[digest_end:]
    actual_digest = hashlib.sha256(raw_data).digest()
    if actual_digest != expected_digest:
        raise FramingError("SHA-256 integrity check failed on reassembled payload")
    return payload_type, filename, raw_data, actual_digest.hex()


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
    """Matrix-interleave bytes across `depth` rows to spread burst errors."""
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


def _encode_single_chunk_frame(
    chunk_plain: bytes,
    profile: AudioProfile,
    flags: int,
    transfer_id: int,
    chunk_index: int,
    total_chunks: int,
) -> bytes:
    body_fec = _rs_encode_balanced(chunk_plain, profile.rs_body_nsym)
    body_interleaved = interleave(body_fec, profile.interleave_depth)
    if len(body_interleaved) > 0xFFFF:
        raise FramingError("Encoded chunk exceeds 16-bit header length limit")

    header_raw = struct.pack(
        HEADER_FORMAT,
        PROTOCOL_VERSION,
        flags,
        transfer_id & 0xFFFF,
        chunk_index,
        total_chunks,
        len(body_interleaved),
    )
    header_encoded = bytes(RSCodec(HEADER_RS_NSYM).encode(header_raw))
    return header_encoded + body_interleaved


def _prepare_stream(
    raw_data: bytes,
    payload_type: int,
    filename: str | None,
    passphrase: str | None,
    max_bytes: int,
) -> tuple[bytes, int]:
    if len(raw_data) > max_bytes:
        raise ValueError(
            f"Payload too large ({len(raw_data)} bytes, max {max_bytes} bytes)"
        )

    envelope = _pack_envelope(raw_data, payload_type, filename=filename)
    flags = 0
    payload = envelope

    compressed = zlib.compress(envelope, level=9)
    if len(compressed) < len(envelope):
        payload = compressed
        flags |= FLAG_COMPRESSED

    if passphrase is not None:
        if not passphrase:
            raise ValueError("Passphrase must not be empty when encryption is enabled")
        stream = encrypt_bytes(payload, passphrase)
        flags |= FLAG_ENCRYPTED
    else:
        stream = payload + struct.pack(CRC32_FORMAT, _crc32(payload))

    return stream, flags


def encode_transfer(
    data: bytes,
    profile: AudioProfile,
    *,
    payload_type: int = PAYLOAD_TEXT,
    filename: str | None = None,
    passphrase: str | None = None,
    max_bytes: int = MAX_TRANSFER_BYTES,
    transfer_id: int | None = None,
) -> list[bytes]:
    """Encode arbitrary text or binary bytes into Protocol v3 chunk frames."""
    stream, flags = _prepare_stream(
        data, payload_type, filename, passphrase, max_bytes
    )
    tid = (
        transfer_id & 0xFFFF
        if transfer_id is not None
        else int.from_bytes(os.urandom(2), "big")
    )

    # Size each chunk according to the profile (1 RS codeword for legacy FSK,
    # multi-codeword chunks for high-speed MFSK profiles to amortize chirp overhead)
    chunk_size = profile.effective_chunk_size
    slices = [stream[i : i + chunk_size] for i in range(0, len(stream), chunk_size)]
    total_chunks = len(slices)
    if total_chunks > 0xFFFF:
        raise FramingError("Transfer exceeds maximum chunk count (65535)")

    return [
        _encode_single_chunk_frame(
            chunk_plain=chunk_slice,
            profile=profile,
            flags=flags,
            transfer_id=tid,
            chunk_index=idx,
            total_chunks=total_chunks,
        )
        for idx, chunk_slice in enumerate(slices)
    ]


def encode_text_transfer(
    text: str,
    profile: AudioProfile,
    passphrase: str | None = None,
    max_bytes: int = MAX_TRANSFER_BYTES,
) -> list[bytes]:
    """Encode a UTF-8 text message (up to `max_bytes`) into v3 chunk frames."""
    return encode_transfer(
        text.encode("utf-8"),
        profile,
        payload_type=PAYLOAD_TEXT,
        filename=None,
        passphrase=passphrase,
        max_bytes=max_bytes,
    )


def encode_file_transfer(
    path: str | Path,
    profile: AudioProfile,
    passphrase: str | None = None,
    max_bytes: int = MAX_TRANSFER_BYTES,
    binary: bool | None = None,
) -> list[bytes]:
    """Encode a file on disk into Protocol v3 chunk frames.

    If `binary` is None, treats files with valid UTF-8 and no NUL bytes and a
    `.txt` suffix as text, and all other files as binary file transfers.
    """
    file_path = Path(path)
    if not file_path.exists():
        raise FileNotFoundError(f"File not found: {file_path}")
    raw = file_path.read_bytes()

    if binary is None:
        is_text = file_path.suffix.lower() == ".txt" and b"\x00" not in raw
        if is_text:
            try:
                raw.decode("utf-8")
            except UnicodeDecodeError:
                is_text = False
        ptype = PAYLOAD_TEXT if is_text else PAYLOAD_FILE
    else:
        ptype = PAYLOAD_FILE if binary else PAYLOAD_TEXT

    return encode_transfer(
        raw,
        profile,
        payload_type=ptype,
        filename=file_path.name if ptype == PAYLOAD_FILE else None,
        passphrase=passphrase,
        max_bytes=max_bytes,
    )


def encode_chat_transfer(
    text: str,
    sender: str | None,
    profile: AudioProfile,
    passphrase: str | None = None,
    max_bytes: int = MAX_TRANSFER_BYTES,
    transfer_id: int | None = None,
) -> tuple[int, list[bytes]]:
    """Encode a chat message with optional encrypted sender nickname."""
    tid = (
        transfer_id & 0xFFFF
        if transfer_id is not None
        else int.from_bytes(os.urandom(2), "big")
    )
    clean_sender = sender.strip()[:64] if sender else None
    chunks = encode_transfer(
        text.encode("utf-8"),
        profile,
        payload_type=PAYLOAD_CHAT,
        filename=clean_sender,
        passphrase=passphrase,
        max_bytes=max_bytes,
        transfer_id=tid,
    )
    return tid, chunks


def encode_ack_frame(transfer_id: int) -> bytes:
    """Build a compact 18-byte header-only ACK control frame for `transfer_id`."""
    header_raw = struct.pack(
        HEADER_FORMAT,
        PROTOCOL_VERSION,
        FLAG_ACK,
        transfer_id & 0xFFFF,
        0,
        1,
        0,
    )
    return bytes(RSCodec(HEADER_RS_NSYM).encode(header_raw))


def encode_nack_frame(
    transfer_id: int,
    missing_chunks: list[int],
    profile: AudioProfile,
) -> bytes:
    """Build a NACK control frame listing missing `uint16` chunk indices."""
    if not missing_chunks:
        raise ValueError("missing_chunks must not be empty")
    unique_missing = sorted({idx & 0xFFFF for idx in missing_chunks})
    raw_list = b"".join(struct.pack(">H", idx) for idx in unique_missing)
    return _encode_single_chunk_frame(
        chunk_plain=raw_list,
        profile=profile,
        flags=FLAG_NACK,
        transfer_id=transfer_id,
        chunk_index=0,
        total_chunks=1,
    )


def decode_nack_body(
    body_bytes: bytes,
    header: FrameHeader,
    profile: AudioProfile,
) -> list[int]:
    """Decode missing chunk indices from a NACK control frame body."""
    if not header.is_nack:
        raise FramingError("Frame header is not a NACK control frame")
    raw_list, _ = decode_chunk_body(body_bytes, header, profile)
    if len(raw_list) == 0 or len(raw_list) % 2 != 0:
        raise FramingError(f"Invalid NACK payload length: {len(raw_list)}")
    return [
        struct.unpack(">H", raw_list[i : i + 2])[0]
        for i in range(0, len(raw_list), 2)
    ]


def encode_frame(
    text: str,
    profile: AudioProfile,
    passphrase: str | None = None,
) -> bytes:
    """Encode a short UTF-8 message (<= 1024 B) into a single v3 frame."""
    raw = text.encode("utf-8")
    if len(raw) > MAX_PAYLOAD_BYTES:
        raise ValueError(
            f"Message too large ({len(raw)} bytes, max {MAX_PAYLOAD_BYTES} bytes)"
        )
    stream, flags = _prepare_stream(
        raw, PAYLOAD_TEXT, None, passphrase, MAX_PAYLOAD_BYTES
    )
    tid = int.from_bytes(os.urandom(2), "big")
    return _encode_single_chunk_frame(
        chunk_plain=stream,
        profile=profile,
        flags=flags,
        transfer_id=tid,
        chunk_index=0,
        total_chunks=1,
    )


def decode_header(header_bytes: bytes) -> FrameHeader:
    """Reed-Solomon decode and validate the 18-byte Protocol v3 frame header."""
    if len(header_bytes) != HEADER_ENCODED_LEN:
        raise FramingError(
            f"Expected {HEADER_ENCODED_LEN} header bytes, got {len(header_bytes)}"
        )

    header_codec = RSCodec(HEADER_RS_NSYM)
    try:
        decoded_raw, _, errata_pos = header_codec.decode(header_bytes)
    except ReedSolomonError as exc:
        raise FramingError(f"Header FEC failed: {exc}") from exc

    version, flags, transfer_id, chunk_index, total_chunks, body_len = struct.unpack(
        HEADER_FORMAT, bytes(decoded_raw)
    )
    if version != PROTOCOL_VERSION:
        raise FramingError(
            f"Unsupported protocol version {version} (expected {PROTOCOL_VERSION})"
        )
    if total_chunks < 1 or chunk_index >= total_chunks:
        raise FramingError(
            f"Invalid chunk indices: {chunk_index}/{total_chunks}"
        )

    return FrameHeader(
        version=version,
        flags=flags,
        transfer_id=transfer_id,
        chunk_index=chunk_index,
        total_chunks=total_chunks,
        body_len=body_len,
        header_errors_corrected=len(errata_pos),
    )


def decode_chunk_body(
    body_bytes: bytes,
    header: FrameHeader,
    profile: AudioProfile,
) -> tuple[bytes, int]:
    """De-interleave and RS-decode a single chunk's body bytes."""
    if len(body_bytes) != header.body_len:
        raise FramingError(
            f"Expected {header.body_len} body bytes, got {len(body_bytes)}"
        )
    body_fec = deinterleave(body_bytes, profile.interleave_depth)
    return _rs_decode_balanced(body_fec, profile.rs_body_nsym)


def _finalize_stream(
    stream_bytes: bytes,
    flags: int,
    total_chunks: int,
    header_errors: int,
    body_errors: int,
    passphrase: str | None = None,
) -> DecodedMessage:
    is_encrypted = bool(flags & FLAG_ENCRYPTED)
    is_compressed = bool(flags & FLAG_COMPRESSED)

    if is_encrypted:
        if passphrase is None:
            raise FramingError("Message is encrypted; a passphrase is required")
        payload = decrypt_bytes(stream_bytes, passphrase)
    else:
        if len(stream_bytes) < CRC32_LEN:
            raise FramingError("Decoded body too short for CRC32")
        payload = stream_bytes[:-CRC32_LEN]
        received_crc = struct.unpack(CRC32_FORMAT, stream_bytes[-CRC32_LEN:])[0]
        calculated_crc = _crc32(payload)
        if received_crc != calculated_crc:
            raise FramingError(
                f"CRC32 mismatch: received {received_crc:08X}, "
                f"calculated {calculated_crc:08X}"
            )

    if is_compressed:
        try:
            envelope = zlib.decompress(payload)
        except zlib.error as exc:
            raise FramingError(f"Decompression failed: {exc}") from exc
    else:
        envelope = payload

    ptype, filename, raw_data, sha256_hex = _unpack_envelope(envelope)
    if ptype in (PAYLOAD_TEXT, PAYLOAD_CHAT):
        try:
            text = raw_data.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise FramingError(f"UTF-8 decoding failed: {exc}") from exc
        is_chat = ptype == PAYLOAD_CHAT
        return DecodedMessage(
            text=text,
            encrypted=is_encrypted,
            compressed=is_compressed,
            header_errors_corrected=header_errors,
            body_errors_corrected=body_errors,
            payload_type="chat" if is_chat else "text",
            data=raw_data,
            filename=None if is_chat else filename,
            sender=filename if is_chat else None,
            sha256=sha256_hex,
            total_chunks=total_chunks,
        )

    display_name = filename or "received.bin"
    return DecodedMessage(
        text=f"[File: {display_name} ({len(raw_data)} bytes)]",
        encrypted=is_encrypted,
        compressed=is_compressed,
        header_errors_corrected=header_errors,
        body_errors_corrected=body_errors,
        payload_type="file",
        data=raw_data,
        filename=display_name,
        sha256=sha256_hex,
        total_chunks=total_chunks,
    )


class _TransferState:
    def __init__(self, flags: int, total_chunks: int) -> None:
        self.flags = flags
        self.total_chunks = total_chunks
        self.chunks: dict[int, bytes] = {}
        self.header_errors = 0
        self.body_errors = 0


class TransferAssembler:
    """Reassembles multi-chunk Protocol v3 transfers with deduplication."""

    def __init__(
        self,
        profile: AudioProfile,
        passphrase: str | None = None,
        max_active: int = 16,
        max_completed: int = 64,
    ) -> None:
        self.profile = profile
        self.passphrase = passphrase
        self._max_active = max_active
        self._max_completed = max_completed
        self._active: OrderedDict[int, _TransferState] = OrderedDict()
        self._completed: OrderedDict[int, None] = OrderedDict()

    def add_chunk(
        self,
        header: FrameHeader,
        chunk_data: bytes,
        body_errors_corrected: int = 0,
    ) -> tuple[ChunkProgress, DecodedMessage | None]:
        """Record a decoded chunk; return `(progress, DecodedMessage | None)`."""
        tid = header.transfer_id

        # Ignore repeated chunks of an already-completed transfer (--repeat N)
        if tid in self._completed:
            return (
                ChunkProgress(
                    transfer_id=tid,
                    chunk_index=header.chunk_index,
                    total_chunks=header.total_chunks,
                    received_count=header.total_chunks,
                    header_errors_corrected=header.header_errors_corrected,
                    body_errors_corrected=body_errors_corrected,
                    duplicate=True,
                ),
                None,
            )

        state = self._active.get(tid)
        if state is None:
            if len(self._active) >= self._max_active:
                self._active.popitem(last=False)
            state = _TransferState(header.flags, header.total_chunks)
            self._active[tid] = state
        else:
            self._active.move_to_end(tid)
            if state.total_chunks != header.total_chunks:
                raise FramingError(
                    f"Inconsistent total_chunks for transfer {tid:04X}: "
                    f"expected {state.total_chunks}, got {header.total_chunks}"
                )

        duplicate = header.chunk_index in state.chunks
        if not duplicate:
            state.chunks[header.chunk_index] = chunk_data
            state.header_errors += header.header_errors_corrected
            state.body_errors += body_errors_corrected

        progress = ChunkProgress(
            transfer_id=tid,
            chunk_index=header.chunk_index,
            total_chunks=state.total_chunks,
            received_count=len(state.chunks),
            header_errors_corrected=header.header_errors_corrected,
            body_errors_corrected=body_errors_corrected,
            duplicate=duplicate,
        )

        if len(state.chunks) < state.total_chunks:
            return progress, None

        # All chunks collected — reassemble & verify
        del self._active[tid]
        assembled = b"".join(state.chunks[i] for i in range(state.total_chunks))
        message = _finalize_stream(
            assembled,
            flags=state.flags,
            total_chunks=state.total_chunks,
            header_errors=state.header_errors,
            body_errors=state.body_errors,
            passphrase=self.passphrase,
        )
        self._completed[tid] = None
        if len(self._completed) > self._max_completed:
            self._completed.popitem(last=False)
        return progress, message

    def missing_chunks(self, transfer_id: int) -> list[int]:
        """Return sorted missing chunk indices for an active incomplete transfer."""
        state = self._active.get(transfer_id)
        if state is None:
            return []
        return [i for i in range(state.total_chunks) if i not in state.chunks]


def decode_body(
    body_bytes: bytes,
    header: FrameHeader,
    profile: AudioProfile,
    passphrase: str | None = None,
) -> DecodedMessage:
    """Decode a single-chunk (`total_chunks == 1`) frame body."""
    if header.total_chunks != 1:
        raise FramingError(
            "Multi-chunk transfer requires TransferAssembler instead of decode_body"
        )
    chunk_plain, body_errors = decode_chunk_body(body_bytes, header, profile)
    return _finalize_stream(
        chunk_plain,
        flags=header.flags,
        total_chunks=1,
        header_errors=header.header_errors_corrected,
        body_errors=body_errors,
        passphrase=passphrase,
    )


def decode_frame(
    frame_bytes: bytes,
    profile: AudioProfile,
    passphrase: str | None = None,
) -> DecodedMessage:
    """Convenience helper to decode a complete single-chunk frame."""
    if len(frame_bytes) < HEADER_ENCODED_LEN:
        raise FramingError("Frame shorter than header")
    header = decode_header(frame_bytes[:HEADER_ENCODED_LEN])
    body = frame_bytes[HEADER_ENCODED_LEN : HEADER_ENCODED_LEN + header.body_len]
    return decode_body(body, header, profile, passphrase=passphrase)
