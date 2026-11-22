"""Unit & integration tests for Phase 6 Protocol v3 chunking and file transfer."""

import hashlib
import os

import numpy as np
import pytest

from acoustic_modem import (
    HEADER_ENCODED_LEN,
    PAYLOAD_FILE,
    MessageStore,
    StreamingReceiver,
    TransferAssembler,
    decode_audio_buffer,
    decode_chunk_body,
    decode_header,
    encode_file_transfer,
    encode_text_transfer,
    encode_transfer,
    get_profile,
    modulate_frame,
    modulate_transfer,
)
from acoustic_modem.cli import main as cli_main


def test_multi_chunk_large_text_roundtrip():
    profile = get_profile("audible-fast")
    # ~1,500 bytes of pseudo-random incompressible text -> spans multiple chunks
    text = "".join(f"line-{i:03d}:{(i * 97 + 13) % 899:03d} " for i in range(110))
    assert len(text.encode("utf-8")) > 1024

    chunks = encode_text_transfer(text, profile, passphrase="chunk-secret")
    assert len(chunks) >= 3

    assembler = TransferAssembler(profile, passphrase="chunk-secret")
    final_msg = None
    for idx, ch in enumerate(chunks):
        hdr = decode_header(ch[:HEADER_ENCODED_LEN])
        assert hdr.chunk_index == idx
        assert hdr.total_chunks == len(chunks)
        plain, errs = decode_chunk_body(ch[HEADER_ENCODED_LEN:], hdr, profile)
        progress, msg = assembler.add_chunk(hdr, plain, body_errors_corrected=errs)
        assert progress.received_count == idx + 1
        if idx < len(chunks) - 1:
            assert msg is None
        else:
            final_msg = msg

    assert final_msg is not None
    assert final_msg.payload_type == "text"
    assert final_msg.text == text
    assert final_msg.total_chunks == len(chunks)
    assert final_msg.encrypted is True


def test_binary_file_transfer_encrypted_filename_and_sanitization():
    profile = get_profile("audible-fast")
    raw_bytes = b"\x89PNG\r\n\x1a\n" + os.urandom(450)
    secret_name = "../../etc/secret_photo.png"

    chunks = encode_transfer(
        raw_bytes,
        profile,
        payload_type=PAYLOAD_FILE,
        filename=secret_name,
        passphrase="file-password",
    )
    assert len(chunks) >= 2

    # Filename must NOT appear in plaintext in any transmitted chunk
    for ch in chunks:
        assert b"secret_photo.png" not in ch

    assembler = TransferAssembler(profile, passphrase="file-password")
    decoded = None
    for ch in chunks:
        hdr = decode_header(ch[:HEADER_ENCODED_LEN])
        plain, errs = decode_chunk_body(ch[HEADER_ENCODED_LEN:], hdr, profile)
        _, decoded = assembler.add_chunk(hdr, plain, body_errors_corrected=errs)

    assert decoded is not None
    assert decoded.payload_type == "file"
    assert decoded.filename == "secret_photo.png"  # path traversal stripped
    assert decoded.data == raw_bytes
    assert decoded.sha256 == hashlib.sha256(raw_bytes).hexdigest()


def test_repeat_transfer_recovers_from_destroyed_chunk_and_deduplicates():
    profile = get_profile("audible-fast")
    rng = np.random.default_rng(606)
    raw_bytes = rng.integers(0, 256, size=320, dtype=np.uint8).tobytes()

    chunks = encode_transfer(
        raw_bytes,
        profile,
        payload_type=PAYLOAD_FILE,
        filename="sample.bin",
    )
    assert len(chunks) >= 2

    # Modulate with repeat=2 (pass 1 + pass 2)
    wave_chunks = [modulate_frame(c, profile) for c in chunks]
    gap = np.zeros(int(0.3 * profile.sample_rate), dtype=np.float32)

    # Completely wipe out chunk 0 in pass 1 with loud white noise!
    destroyed = rng.normal(0.0, 0.8, size=len(wave_chunks[0])).astype(np.float32)
    pass1 = [destroyed] + wave_chunks[1:]
    pass2 = list(wave_chunks)

    parts = []
    for w in pass1 + pass2:
        if parts:
            parts.append(gap)
        parts.append(w)
    stream = np.concatenate(parts)

    # 1) Offline decode_audio_buffer recovers from pass 2
    msg_off, _ = decode_audio_buffer(stream, profile)
    assert msg_off.payload_type == "file"
    assert msg_off.data == raw_bytes
    assert msg_off.filename == "sample.bin"

    # 2) StreamingReceiver emits chunk progress and emits 'message' ONLY ONCE
    rx = StreamingReceiver(profile)
    events = []
    for i in range(0, len(stream), 2048):
        events.extend(rx.feed(stream[i : i + 2048]))
    events.extend(rx.flush())

    chunk_events = [e for e in events if e.kind == "chunk"]
    msg_events = [e for e in events if e.kind == "message"]
    assert len(chunk_events) >= len(chunks)
    assert len(msg_events) == 1
    assert msg_events[0].message.data == raw_bytes


def test_cli_binary_file_encode_decode_wav_and_inbox(tmp_path):
    src_bin = tmp_path / "payload.bin"
    raw = bytes(range(256)) + b"\xde\xad\xbe\xef" * 20
    src_bin.write_bytes(raw)

    wav_path = tmp_path / "transfer.wav"
    out_bin = tmp_path / "restored.bin"
    inbox = tmp_path / "inbox"

    rc1 = cli_main(
        [
            "encode-wav",
            "--file",
            str(src_bin),
            "--profile",
            "audible-fast",
            "--repeat",
            "1",
            "-p",
            "bin-key",
            "-o",
            str(wav_path),
        ]
    )
    assert rc1 == 0

    rc2 = cli_main(
        [
            "decode-wav",
            str(wav_path),
            "--profile",
            "audible-fast",
            "-p",
            "bin-key",
            "-o",
            str(out_bin),
            "--save-dir",
            str(inbox),
        ]
    )
    assert rc2 == 0
    assert out_bin.read_bytes() == raw

    records = MessageStore(inbox).load_all()
    assert len(records) == 1
    assert records[0].payload_type == "file"
    assert records[0].filename == "payload.bin"
    assert records[0].saved_file is not None
    assert (inbox / records[0].saved_file).read_bytes() == raw


def test_web_binary_file_upload_decode_and_download(tmp_path):
    pytest.importorskip("fastapi")
    from fastapi.testclient import TestClient
    from acoustic_modem.web import create_app

    inbox = tmp_path / "inbox"
    client = TestClient(create_app(save_dir=inbox))
    raw = os.urandom(350)

    enc = client.post(
        "/api/encode-file",
        files={"file": ("clip.bin", raw, "application/octet-stream")},
        data={"profile": "audible-fast", "passphrase": "web-bin", "repeat": "1"},
    )
    assert enc.status_code == 200
    assert int(enc.headers["x-total-chunks"]) >= 2

    dec = client.post(
        "/api/decode-wav",
        files={"file": ("clip.wav", enc.content, "audio/wav")},
        data={"profile": "audible-fast", "passphrase": "web-bin", "save": "true"},
    )
    assert dec.status_code == 200
    info = dec.json()
    assert info["payload_type"] == "file"
    assert info["filename"] == "clip.bin"
    assert info["size_bytes"] == len(raw)

    saved_rel = info["stored"]["saved_file"]
    saved_name = saved_rel.split("/")[-1]
    dl = client.get(f"/api/files/{saved_name}")
    assert dl.status_code == 200
    assert dl.content == raw
