"""Unit tests for Protocol v4 framing, per-chunk AEAD, fast-path FEC & SQLite checkpoints (Milestone 9B)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import time

import numpy as np
import pytest
from reedsolo import RSCodec

from acoustic_modem.checkpoints import CheckpointStore
from acoustic_modem.crypto import DecryptionError, SessionCipher
from acoustic_modem.dsp import SyncResult
from acoustic_modem.fec import rs_decode_balanced, rs_encode_balanced
from acoustic_modem.framing import PAYLOAD_FILE, PAYLOAD_TEXT, FramingError
from acoustic_modem.framing_v4 import (
    COMP_NONE,
    COMP_ZLIB_PER_CHUNK,
    PKT_ACK,
    PKT_BURST_END,
    PKT_DATA,
    PKT_MANIFEST,
    PKT_NACK_BITMAP,
    V4_HEADER_ENCODED_LEN,
    decode_v4_data_chunk,
    decode_v4_header,
    decode_v4_manifest,
    decode_v4_nack_bitmap,
    encode_v4_ack,
    encode_v4_burst_end,
    encode_v4_data_chunk,
    encode_v4_header,
    encode_v4_manifest,
    encode_v4_nack_bitmap,
    format_chunk_ranges,
    iter_encode_v4_file,
    parse_chunk_ranges,
    prepare_v4_file_transfer,
    should_compress_sample,
)
from acoustic_modem.profiles import get_profile
from acoustic_modem.storage import MessageStore


# =========================================================
# 1. Fast-Path Reed-Solomon FEC (Vectorized GF(256))
# =========================================================


@pytest.mark.parametrize("nsym", [16, 32, 64])
def test_fast_path_rs_matches_reedsolo_clean_and_corrupted(nsym: int):
    rng = np.random.default_rng(100 + nsym)
    data = rng.integers(0, 256, size=8192, dtype=np.uint8).tobytes()
    encoded = rs_encode_balanced(data, nsym)

    # Clean decode via vectorized zero-syndrome fast path
    decoded_clean, errs_clean = rs_decode_balanced(encoded, nsym)
    assert decoded_clean == data
    assert errs_clean == 0

    # Inject random byte errors (within t = nsym // 2 per codeword)
    corrupted = bytearray(encoded)
    # Corrupt 3 bytes in first block and 2 bytes near the end
    for pos in (0, 17, 45, len(corrupted) - 10, len(corrupted) - 1):
        corrupted[pos] ^= 0xA5
    decoded_corr, errs_corr = rs_decode_balanced(bytes(corrupted), nsym)
    assert decoded_corr == data
    assert errs_corr == 5


def test_fast_path_rs_speedup_on_clean_chunks():
    rng = np.random.default_rng(7)
    data = rng.integers(0, 256, size=8192, dtype=np.uint8).tobytes()
    encoded = rs_encode_balanced(data, 16)

    # Warm up caches
    rs_decode_balanced(encoded, 16)
    codec = RSCodec(16)

    t0 = time.perf_counter()
    for _ in range(10):
        dec, errs = rs_decode_balanced(encoded, 16)
        assert errs == 0
    fast_dt = time.perf_counter() - t0

    # Compare against naive per-block RSCodec.decode
    t1 = time.perf_counter()
    for _ in range(10):
        pos = 0
        # 35 blocks for 8192 B with nsym=16
        for i in range(35):
            blen = 234 + (1 if i < 2 else 0) + 16
            codec.decode(encoded[pos : pos + blen])
            pos += blen
    naive_dt = time.perf_counter() - t1

    assert dec == data
    assert fast_dt < naive_dt


# =========================================================
# 2. Smart Compression & Per-Chunk AEAD (`SessionCipher`)
# =========================================================


def test_smart_compression_probe():
    # Incompressible formats skipped immediately
    assert should_compress_sample(b"PK\x03\x04" + b"A" * 4096) is False
    assert should_compress_sample(b"\x89PNG\r\n\x1a\n" + b"A" * 4096) is False
    assert should_compress_sample(b"\xff\xd8\xff\xe0" + b"A" * 4096) is False
    assert should_compress_sample(b"\x1f\x8b\x08\x00" + b"A" * 4096) is False
    assert should_compress_sample(b"\x00\x00\x00\x18ftypmp42" + b"A" * 4096) is False
    assert should_compress_sample(b"\x28\xb5\x2f\xfd" + b"A" * 4096) is False

    # High-entropy random binary skipped
    rng = np.random.default_rng(12)
    assert should_compress_sample(rng.bytes(32_768)) is False

    # Repetitive text/code compressed
    text_sample = ("def acoustic_modem_transfer(chunk_id): return chunk_id * 2\n" * 400).encode()
    assert should_compress_sample(text_sample) is True


def test_session_cipher_aad_and_wrong_passphrase_fails_on_manifest():
    profile = get_profile("ofdm-cable")
    cipher_tx = SessionCipher.create("correct-horse-battery-staple")
    tid = 0xDEADBEEF

    # Per-chunk AEAD binds chunk_index & flags
    ct = cipher_tx.encrypt_chunk(b"hello chunk 7", tid, chunk_index=7, flags=0x01)
    assert cipher_tx.decrypt_chunk(ct, tid, chunk_index=7, flags=0x01) == b"hello chunk 7"
    with pytest.raises(DecryptionError):
        cipher_tx.decrypt_chunk(ct, tid, chunk_index=8, flags=0x01)
    with pytest.raises(DecryptionError):
        cipher_tx.decrypt_chunk(ct, tid, chunk_index=7, flags=0x03)

    # Wrong passphrase fails immediately on PKT_MANIFEST (packet 0)
    from acoustic_modem.framing_v4 import TransferManifest

    manifest = TransferManifest(
        transfer_id=tid,
        payload_type=PAYLOAD_FILE,
        compression_mode=COMP_NONE,
        file_size=12345,
        raw_chunk_size=8192,
        total_chunks=2,
        file_sha256=hashlib.sha256(b"x").hexdigest(),
        filename="secret.bin",
        encrypted=True,
        salt=cipher_tx.salt,
    )
    frame = encode_v4_manifest(manifest, profile, cipher=cipher_tx)
    hdr = decode_v4_header(frame[:V4_HEADER_ENCODED_LEN])
    body = frame[V4_HEADER_ENCODED_LEN:]

    with pytest.raises(DecryptionError):
        decode_v4_manifest(body, hdr, profile, passphrase="wrong-password")

    with pytest.raises(DecryptionError):
        decode_v4_manifest(body, hdr, profile, passphrase=None)

    dec_m, cipher_rx, _ = decode_v4_manifest(
        body, hdr, profile, passphrase="correct-horse-battery-staple"
    )
    assert dec_m.filename == "secret.bin"
    assert dec_m.file_size == 12345
    assert cipher_rx is not None
    assert cipher_rx.decrypt_chunk(ct, tid, 7, 0x01) == b"hello chunk 7"


# =========================================================
# 3. Protocol v4 Header FEC/CRC16 & Control Packets
# =========================================================


def test_v4_header_rs_and_crc16_protection():
    hdr_bytes = encode_v4_header(
        packet_type=PKT_DATA,
        flags=0x03,
        transfer_id=0x12345678,
        seq_index=42,
        total_chunks=1000,
        body_len=8756,
    )
    assert len(hdr_bytes) == V4_HEADER_ENCODED_LEN

    # Up to 6 byte errors recovered cleanly
    corrupted = bytearray(hdr_bytes)
    for idx in (0, 5, 11, 18, 24, 31):
        corrupted[idx] ^= 0xFF
    decoded = decode_v4_header(bytes(corrupted))
    assert decoded.transfer_id == 0x12345678
    assert decoded.seq_index == 42
    assert decoded.total_chunks == 1000
    assert decoded.body_len == 8756
    assert decoded.header_errors_corrected == 6

    # 8 byte errors rejected
    too_broken = bytearray(hdr_bytes)
    for idx in range(8):
        too_broken[idx] ^= 0x55
    with pytest.raises(FramingError):
        decode_v4_header(bytes(too_broken))


def test_v4_ack_burst_end_and_nack_bitmap_roundtrip():
    profile = get_profile("ofdm-cable")
    tid = 0xCAFEBABE

    ack_f = encode_v4_ack(tid, window_start=64, total_chunks=200, final=True)
    assert len(ack_f) == V4_HEADER_ENCODED_LEN
    h_ack = decode_v4_header(ack_f)
    assert h_ack.packet_type == PKT_ACK and h_ack.is_final and h_ack.seq_index == 64

    be_f = encode_v4_burst_end(tid, window_start=64, total_chunks=200, final=False)
    h_be = decode_v4_header(be_f)
    assert h_be.packet_type == PKT_BURST_END and not h_be.is_final

    missing_in = [64, 67, 79, 120, 127]
    nack_f = encode_v4_nack_bitmap(
        tid, window_start=64, window_len=64, missing_chunks=missing_in, profile=profile, total_chunks=200
    )
    h_nack = decode_v4_header(nack_f[:V4_HEADER_ENCODED_LEN])
    assert h_nack.packet_type == PKT_NACK_BITMAP
    missing_out = decode_v4_nack_bitmap(nack_f[V4_HEADER_ENCODED_LEN:], h_nack, profile)
    assert missing_out == missing_in


def test_chunk_range_parse_and_format():
    assert format_chunk_ranges([0, 5, 6, 7, 8, 12, 13, 20]) == "0,5-8,12-13,20"
    assert parse_chunk_ranges("0, 5-8, 12-13, 20") == [0, 5, 6, 7, 8, 12, 13, 20]
    assert parse_chunk_ranges("0-10", total_chunks=4) == [0, 1, 2, 3]


# =========================================================
# 4. SQLite Checkpoints: Crash/Resume & Out-of-Order Manifest
# =========================================================


def test_checkpoint_crash_resume_and_out_of_order_encrypted(tmp_path: Path):
    profile = get_profile("ofdm-air-robust")
    rng = np.random.default_rng(555)
    # 120 KB file (~60 chunks of 2 KB on ofdm-air-robust)
    src_bytes = rng.bytes(120_000)
    src_file = tmp_path / "payload.bin"
    src_file.write_bytes(src_bytes)

    passphrase = "resume-secret-key"
    manifest, manifest_frame, cipher_tx = prepare_v4_file_transfer(
        src_file, profile, passphrase=passphrase, binary=True
    )
    assert manifest.total_chunks == 59
    assert manifest.compression_mode == COMP_NONE  # incompressible random bytes

    all_frames = list(
        iter_encode_v4_file(
            src_file, profile, manifest=manifest, cipher=cipher_tx, include_manifest=False
        )
    )
    assert len(all_frames) == manifest.total_chunks

    inbox_dir = tmp_path / "inbox"
    cp_store = CheckpointStore.for_save_dir(inbox_dir)

    # Step 1: Feed chunks 0..29 BEFORE Manifest arrives (out-of-order encrypted!)
    for idx, frame in all_frames[:30]:
        hdr = decode_v4_header(frame[:V4_HEADER_ENCODED_LEN])
        raw_ct, b_err = decode_v4_raw_body_helper(frame[V4_HEADER_ENCODED_LEN:], hdr, profile)
        cp_store.record_chunk(
            hdr.transfer_id,
            idx,
            hdr.total_chunks,
            hdr.flags,
            raw_ct,
            is_encrypted_raw=True,
            profile_name=profile.name,
            body_errors=b_err,
        )

    tp = cp_store.get_transfer(manifest.transfer_id)
    assert tp is not None
    assert tp.manifest_received is False
    assert tp.pending_encrypted_chunks == 30
    assert tp.received_chunks == 0

    # Step 2: Manifest arrives! Decrypt pending chunks atomically
    m_hdr = decode_v4_header(manifest_frame[:V4_HEADER_ENCODED_LEN])
    rx_manifest, rx_cipher, _ = decode_v4_manifest(
        manifest_frame[V4_HEADER_ENCODED_LEN:], m_hdr, profile, passphrase=passphrase
    )
    assert rx_cipher is not None
    cp_store.record_manifest(rx_manifest, profile.name)
    decrypted_cnt = cp_store.decrypt_pending_chunks(rx_manifest.transfer_id, rx_cipher)
    assert decrypted_cnt == 30

    # Simulate crash / process restart!
    cp_store.close()
    cp_store2 = CheckpointStore.for_save_dir(inbox_dir)

    tp2 = cp_store2.get_transfer(manifest.transfer_id)
    assert tp2 is not None and tp2.received_chunks == 30 and tp2.manifest_received is True
    assert cp_store2.missing_chunks(manifest.transfer_id) == list(range(30, 59))
    assert cp_store2.missing_chunks_spec(manifest.transfer_id) == "30-58"

    # Rebuild SessionCipher from stored salt and feed remaining chunks 30..58
    rx_cipher2 = SessionCipher.from_salt(passphrase, tp2.salt)
    for idx, frame in all_frames[30:]:
        hdr = decode_v4_header(frame[:V4_HEADER_ENCODED_LEN])
        verified, b_err = decode_v4_data_chunk(
            frame[V4_HEADER_ENCODED_LEN:], hdr, profile, cipher=rx_cipher2
        )
        dup, count = cp_store2.record_chunk(
            hdr.transfer_id, idx, hdr.total_chunks, hdr.flags, verified, body_errors=b_err
        )
        assert not dup

    assert cp_store2.is_complete(manifest.transfer_id)

    # Finalize directly to inbox/files in O(1) RAM
    store = MessageStore(inbox_dir)
    finalized = cp_store2.finalize_transfer(manifest.transfer_id, output_files_dir=store.files_dir)
    assert finalized.saved_path is not None
    assert finalized.saved_path.read_bytes() == src_bytes
    assert finalized.size_bytes == len(src_bytes)
    assert finalized.message.sha256 == manifest.file_sha256
    assert finalized.message.data == b""  # not duplicated in RAM!

    # Record in MessageStore without re-reading the file
    stored = store.save(
        finalized.message,
        SyncResult(0, 0, 0.99, 25.0),
        profile.name,
    )
    assert stored.size_bytes == len(src_bytes)
    assert stored.saved_file is not None
    assert (inbox_dir / stored.saved_file).read_bytes() == src_bytes

    # Checkpoint DB cleaned up after completion
    assert cp_store2.get_transfer(manifest.transfer_id) is None
    cp_store2.close()


def decode_v4_raw_body_helper(body: bytes, hdr, profile):
    from acoustic_modem.framing_v4 import decode_v4_raw_body

    return decode_v4_raw_body(body, hdr, profile)


def test_checkpoint_compressible_text_and_prune(tmp_path: Path):
    profile = get_profile("ofdm-cable")
    text_data = ("Acoustic Modem Protocol v4 compressible log line.\n" * 600).encode("utf-8")
    src_file = tmp_path / "notes.txt"
    src_file.write_bytes(text_data)

    manifest, manifest_frame, _ = prepare_v4_file_transfer(src_file, profile)
    assert manifest.payload_type == PAYLOAD_TEXT
    assert manifest.compression_mode == COMP_ZLIB_PER_CHUNK

    cp = CheckpointStore.for_save_dir(tmp_path / "inbox")
    m_hdr = decode_v4_header(manifest_frame[:V4_HEADER_ENCODED_LEN])
    rx_m, _, _ = decode_v4_manifest(manifest_frame[V4_HEADER_ENCODED_LEN:], m_hdr, profile)
    cp.record_manifest(rx_m, profile.name)

    for idx, frame in iter_encode_v4_file(
        src_file, profile, manifest=manifest, include_manifest=False
    ):
        hdr = decode_v4_header(frame[:V4_HEADER_ENCODED_LEN])
        verified, _ = decode_v4_data_chunk(frame[V4_HEADER_ENCODED_LEN:], hdr, profile)
        cp.record_chunk(hdr.transfer_id, idx, hdr.total_chunks, hdr.flags, verified)

    fin = cp.finalize_transfer(manifest.transfer_id)
    assert fin.message.payload_type == "text"
    assert fin.message.text == text_data.decode("utf-8")

    # Add a dummy incomplete transfer and prune with 0 days
    cp.record_chunk(0x99887766, 0, 10, 0, b"abc", profile_name=profile.name)
    assert len(cp.list_transfers()) == 1
    assert cp.prune_stale(older_than_days=0.0) == 1
    assert len(cp.list_transfers()) == 0
    cp.close()
