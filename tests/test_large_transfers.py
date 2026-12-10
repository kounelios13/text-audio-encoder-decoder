"""End-to-end large-file streaming WAV, crash/resume & superframe ARQ tests (Milestone 9C)."""

from __future__ import annotations

import hashlib
from pathlib import Path
import tracemalloc

import numpy as np
import pytest

from acoustic_modem.audio_io import (
    StreamingReceiver,
    decode_wav_stream,
    iter_modulate_v4,
    write_wav_stream,
)
from acoustic_modem.checkpoints import CheckpointStore
from acoustic_modem.crypto import DecryptionError
from acoustic_modem.file_arq import ArqEvent, FileTransferResponder, FileTransferSession
from acoustic_modem.framing import encode_transfer
from acoustic_modem.framing_v4 import (
    iter_encode_v4_file,
    prepare_v4_file_transfer,
)
from acoustic_modem.profiles import get_profile


def test_5mb_streaming_wav_roundtrip_and_bounded_memory(tmp_path: Path):
    """Full 5.0 MB synthetic binary file round-trips through streaming WAV in bounded RAM."""
    profile = get_profile("ofdm-cable")
    rng = np.random.default_rng(202609)

    # 5 MiB (5,242,880 bytes) incompressible binary payload (640 chunks of 8 KB)
    src_size = 5 * 1024 * 1024
    src_file = tmp_path / "large_5mb.bin"
    expected_hash = hashlib.sha256()
    with src_file.open("wb") as fh:
        remaining = src_size
        while remaining > 0:
            block = rng.bytes(min(262_144, remaining))
            fh.write(block)
            expected_hash.update(block)
            remaining -= len(block)
    expected_sha256 = expected_hash.hexdigest()

    wav_path = tmp_path / "large_5mb.wav"
    inbox_dir = tmp_path / "inbox"
    files_dir = inbox_dir / "files"

    tracemalloc.start()
    try:
        manifest, _, cipher = prepare_v4_file_transfer(
            src_file, profile, binary=True
        )
        assert manifest.total_chunks == 640
        assert manifest.file_sha256 == expected_sha256

        frames_iter = iter_encode_v4_file(
            src_file, profile, manifest=manifest, cipher=cipher
        )
        wave_iter = iter_modulate_v4(frames_iter, profile, amplitude=0.8)
        written_path, total_samples = write_wav_stream(
            wav_path, wave_iter, profile.sample_rate
        )
        assert written_path == wav_path
        assert total_samples > 0

        # Decode WAV in 2.0 s streaming blocks with disk CheckpointStore
        cp_store = CheckpointStore.for_save_dir(inbox_dir)
        chunk_events = 0

        def _on_event(ev):
            nonlocal chunk_events
            if ev.kind == "chunk":
                chunk_events += 1

        try:
            msg, sync = decode_wav_stream(
                wav_path,
                profile,
                checkpoint_store=cp_store,
                output_files_dir=files_dir,
                on_event=_on_event,
            )
        finally:
            cp_store.close()

        _, peak_bytes = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()

    assert msg.payload_type == "file"
    assert msg.filename == "large_5mb.bin"
    assert msg.size_bytes == src_size
    assert msg.sha256 == expected_sha256
    assert msg.total_chunks == 640
    assert msg.saved_path is not None
    assert chunk_events == 640
    assert sync.snr_db > 15.0

    # Verify saved file SHA-256 matches original byte-for-byte
    actual_hash = hashlib.sha256()
    with Path(msg.saved_path).open("rb") as fh:
        while True:
            buf = fh.read(262_144)
            if not buf:
                break
            actual_hash.update(buf)
    assert actual_hash.hexdigest() == expected_sha256

    # Peak traced Python memory must remain far below the monolithic ~110 MB+ float32 waveform!
    assert peak_bytes < 45 * 1024 * 1024, (
        f"Streaming peak memory too high: {peak_bytes / (1024 * 1024):.1f} MiB"
    )


def test_split_wav_crash_resume_encrypted(tmp_path: Path):
    """Feed chunks 0..14 in WAV 1, close CheckpointStore, resume with chunks 15..29 in WAV 2."""
    profile = get_profile("ofdm-cable")
    rng = np.random.default_rng(77)
    raw = rng.bytes(240_000)  # 30 chunks of 8 KB
    src_file = tmp_path / "secret_blob.bin"
    src_file.write_bytes(raw)

    passphrase = "split-wav-passphrase"
    manifest, _, cipher = prepare_v4_file_transfer(
        src_file, profile, passphrase=passphrase, binary=True
    )
    assert manifest.total_chunks == 30

    wav1 = tmp_path / "part1.wav"
    wav2 = tmp_path / "part2.wav"
    write_wav_stream(
        wav1,
        iter_modulate_v4(
            iter_encode_v4_file(
                src_file,
                profile,
                manifest=manifest,
                cipher=cipher,
                chunk_indices=list(range(0, 15)),
                include_manifest=True,
            ),
            profile,
        ),
        profile.sample_rate,
    )
    write_wav_stream(
        wav2,
        iter_modulate_v4(
            iter_encode_v4_file(
                src_file,
                profile,
                manifest=manifest,
                cipher=cipher,
                chunk_indices=list(range(15, 30)),
                include_manifest=False,
            ),
            profile,
        ),
        profile.sample_rate,
    )

    inbox_dir = tmp_path / "inbox"
    files_dir = inbox_dir / "files"

    # First session: wrong passphrase fails immediately on manifest
    cp_bad = CheckpointStore.for_save_dir(tmp_path / "inbox_bad")
    with pytest.raises(DecryptionError):
        decode_wav_stream(
            wav1, profile, passphrase="wrong", checkpoint_store=cp_bad
        )
    cp_bad.close()

    # First session: correct passphrase receives chunks 0..14 then stops
    cp1 = CheckpointStore.for_save_dir(inbox_dir)
    with pytest.raises(Exception):  # Incomplete transfer after WAV 1
        decode_wav_stream(
            wav1,
            profile,
            passphrase=passphrase,
            checkpoint_store=cp1,
            output_files_dir=files_dir,
        )
    tp = cp1.get_transfer(manifest.transfer_id)
    assert tp is not None and tp.received_chunks == 15 and tp.manifest_received
    cp1.close()

    # Fresh session / fresh CheckpointStore + StreamingReceiver resumes with WAV 2!
    cp2 = CheckpointStore.for_save_dir(inbox_dir)
    msg, _ = decode_wav_stream(
        wav2,
        profile,
        passphrase=passphrase,
        checkpoint_store=cp2,
        output_files_dir=files_dir,
    )
    assert msg.saved_path is not None
    assert Path(msg.saved_path).read_bytes() == raw
    assert msg.encrypted is True
    assert cp2.get_transfer(manifest.transfer_id) is None
    cp2.close()


def test_superframe_windowed_arq_selective_retransmission(tmp_path: Path):
    """Destroying 3 chunks in a window triggers PKT_NACK_BITMAP & selective retransmit of only those 3."""
    profile = get_profile("ofdm-cable")
    rng = np.random.default_rng(9001)
    raw = rng.bytes(160_000)  # 20 chunks of 8 KB
    src_file = tmp_path / "arq_doc.bin"
    src_file.write_bytes(raw)

    inbox_dir = tmp_path / "inbox"
    cp_store = CheckpointStore.for_save_dir(inbox_dir)

    sender = FileTransferSession(
        src_file,
        profile,
        passphrase="arq-password",
        window_size=10,
        max_window_retries=3,
        binary=True,
    )
    responder = FileTransferResponder(
        profile,
        passphrase="arq-password",
        checkpoint_store=cp_store,
        output_files_dir=inbox_dir / "files",
        window_size=10,
    )

    dropped_once = {2, 5, 8}  # 3 chunks to destroy inside window 0!
    actually_dropped: set[int] = set()
    nack_seen: list[tuple[int, ...]] = []
    pending_feedback: list[np.ndarray] = []
    completed_msgs = []

    def _transmit_burst(burst_iter):
        pending_feedback.clear()
        for chunk_idx, wave in burst_iter:
            if chunk_idx in dropped_once and chunk_idx not in actually_dropped:
                actually_dropped.add(chunk_idx)
                # Destroy this chunk in transit (silence / burst wipeout)
                wave = np.zeros_like(wave)
            rx_evs = responder.feed_audio(wave)
            for ev in rx_evs:
                if ev.kind == "complete" and ev.message is not None:
                    completed_msgs.append(ev.message)
                elif ev.kind == "tx_audio" and ev.waveform is not None:
                    if ev.tx_reason == "nack_bitmap":
                        nack_seen.append(ev.missing_chunks)
                    pending_feedback.append(ev.waveform)

        # Flush responder at end of burst
        for ev in responder.flush():
            if ev.kind == "complete" and ev.message is not None:
                completed_msgs.append(ev.message)
            elif ev.kind == "tx_audio" and ev.waveform is not None:
                if ev.tx_reason == "nack_bitmap":
                    nack_seen.append(ev.missing_chunks)
                pending_feedback.append(ev.waveform)

    def _receive_feedback() -> list[ArqEvent]:
        out: list[ArqEvent] = []
        for fb_wave in pending_feedback:
            out.extend(sender.decode_feedback_events(fb_wave))
        return out

    result = sender.run_arq_transfer(_transmit_burst, _receive_feedback)
    cp_store.close()

    assert result.delivered is True
    assert result.final_ack_received is True
    assert result.total_chunks == 20
    # Exactly the 3 destroyed chunks were requested and retransmitted!
    assert nack_seen == [(2, 5, 8)]
    assert result.retransmitted_chunks == 3
    assert len(completed_msgs) == 1
    assert completed_msgs[0].saved_path is not None
    assert Path(completed_msgs[0].saved_path).read_bytes() == raw


def test_profile_dependent_transfer_size_caps(tmp_path: Path):
    """FSK profiles still reject > 64 KB by default; OFDM profiles accept >= 10 MB up to 32 MB."""
    fsk_robust = get_profile("audible-robust")
    fsk_turbo = get_profile("audible-turbo")
    ofdm_cable = get_profile("ofdm-cable")
    ofdm_fast = get_profile("ofdm-air-fast")

    assert fsk_robust.max_transfer_bytes == 65_536
    assert fsk_turbo.max_transfer_bytes == 65_536
    assert ofdm_cable.max_transfer_bytes == 32 * 1024 * 1024
    assert ofdm_fast.max_transfer_bytes == 32 * 1024 * 1024

    # FSK rejects 65,537 bytes by default
    with pytest.raises(ValueError, match="too large"):
        encode_transfer(b"x" * 65_537, fsk_robust)

    # OFDM accepts a 10 MB sparse file cleanly
    big_10mb = tmp_path / "ten_mb.bin"
    with big_10mb.open("wb") as fh:
        fh.truncate(10 * 1024 * 1024)
    manifest, _, _ = prepare_v4_file_transfer(big_10mb, ofdm_cable, binary=True)
    assert manifest.file_size == 10 * 1024 * 1024
    assert manifest.total_chunks == 1280

    # OFDM rejects > 32 MB by default
    too_big = tmp_path / "too_big.bin"
    with too_big.open("wb") as fh:
        fh.truncate(32 * 1024 * 1024 + 1)
    with pytest.raises(ValueError, match="too large"):
        prepare_v4_file_transfer(too_big, ofdm_cable, binary=True)
