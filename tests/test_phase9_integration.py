"""Full-stack CLI, Web API, and headless TUI integration tests for Phase 9 OFDM profiles."""

from __future__ import annotations

import asyncio
import hashlib
from pathlib import Path
import time

import numpy as np
import pytest

from acoustic_modem.audio_io import AudioDevice
from acoustic_modem.checkpoints import CheckpointStore
from acoustic_modem.cli import main as cli_main
from acoustic_modem.dsp import decode_audio_buffer
from acoustic_modem.profiles import get_profile
from acoustic_modem.storage import MessageStore


def test_cli_ofdm_large_file_and_transfers_manual_resume(tmp_path: Path, capsys):
    """CLI encode-wav/decode-wav with >64 KB file + transfers list/resume/delete."""
    rng = np.random.default_rng(1234)
    # 100 KB (> 64 KB FSK cap!) binary payload = 13 chunks on ofdm-cable
    raw = rng.bytes(100_000)
    src = tmp_path / "archive.bin"
    src.write_bytes(raw)

    wav_full = tmp_path / "full.wav"
    out_file = tmp_path / "decoded.bin"
    inbox = tmp_path / "inbox"

    rc = cli_main(
        [
            "encode-wav",
            "--file",
            str(src),
            "--binary",
            "--profile",
            "ofdm-cable",
            "-p",
            "cli-secret",
            "-o",
            str(wav_full),
        ]
    )
    assert rc == 0
    assert wav_full.exists()

    rc = cli_main(
        [
            "decode-wav",
            str(wav_full),
            "--profile",
            "ofdm-cable",
            "-p",
            "cli-secret",
            "-o",
            str(out_file),
            "--save-dir",
            str(inbox),
        ]
    )
    assert rc == 0
    assert out_file.read_bytes() == raw
    stored = MessageStore(inbox).load_all()
    assert len(stored) == 1
    assert stored[0].size_bytes == 100_000

    # Now test partial WAV -> transfers listing -> manual resume with --transfer-id & --chunks
    inbox2 = tmp_path / "inbox_resume"
    wav_p1 = tmp_path / "p1.wav"
    wav_p2 = tmp_path / "p2.wav"
    tid_hex = "A1B2C3D4"

    assert (
        cli_main(
            [
                "encode-wav",
                "--file",
                str(src),
                "--binary",
                "--profile",
                "ofdm-cable",
                "--transfer-id",
                tid_hex,
                "--chunks",
                "0-6",
                "-o",
                str(wav_p1),
            ]
        )
        == 0
    )
    # Partial decode returns non-zero (incomplete) but persists checkpoint!
    rc_part = cli_main(
        [
            "decode-wav",
            str(wav_p1),
            "--profile",
            "ofdm-cable",
            "--save-dir",
            str(inbox2),
        ]
    )
    assert rc_part == 1
    capsys.readouterr()

    # `transfers` subcommand lists the incomplete checkpoint and missing range 7-12
    assert cli_main(["transfers", "--save-dir", str(inbox2)]) == 0
    out_text = capsys.readouterr().out
    assert tid_hex in out_text
    assert "7-12" in out_text

    # Encode remaining chunks 7-12 with the same transfer ID and resume!
    assert (
        cli_main(
            [
                "encode-wav",
                "--file",
                str(src),
                "--binary",
                "--profile",
                "ofdm-cable",
                "--transfer-id",
                tid_hex,
                "--chunks",
                "7-12",
                "-o",
                str(wav_p2),
            ]
        )
        == 0
    )
    resumed_out = tmp_path / "resumed.bin"
    assert (
        cli_main(
            [
                "decode-wav",
                str(wav_p2),
                "--profile",
                "ofdm-cable",
                "--save-dir",
                str(inbox2),
                "-o",
                str(resumed_out),
            ]
        )
        == 0
    )
    assert resumed_out.read_bytes() == raw

    # Verify `transfers --delete` and `--prune`
    cp = CheckpointStore.for_save_dir(inbox2)
    cp.record_chunk(0x11223344, 0, 5, 0, b"xyz", profile_name="ofdm-cable")
    cp.close()
    assert cli_main(["transfers", "--save-dir", str(inbox2), "--delete", "11223344"]) == 0
    assert cli_main(["transfers", "--save-dir", str(inbox2), "--prune", "--older-than-days", "0"]) == 0


def test_web_api_ofdm_streaming_encode_decode_and_transfers(tmp_path: Path):
    fastapi = pytest.importorskip("fastapi")  # noqa: F841
    from fastapi.testclient import TestClient
    from acoustic_modem.web import create_app

    inbox = tmp_path / "web_inbox"
    client = TestClient(create_app(save_dir=inbox))

    # Verify /api/profiles includes OFDM metadata
    prof_res = client.get("/api/profiles")
    assert prof_res.status_code == 200
    by_name = {p["name"]: p for p in prof_res.json()["profiles"]}
    assert by_name["ofdm-cable"]["phy"] == "ofdm"
    assert by_name["ofdm-cable"]["max_transfer_bytes"] == 32 * 1024 * 1024
    assert by_name["ofdm-cable"]["estimated_kbps"] > 50.0
    assert by_name["audible-robust"]["phy"] == "fsk"
    assert by_name["audible-robust"]["max_transfer_bytes"] == 65_536

    # Encode a 100 KB binary file (> 64 KB!) via streaming /api/encode-file
    rng = np.random.default_rng(777)
    raw = rng.bytes(100_000)
    expected_sha = hashlib.sha256(raw).hexdigest()

    enc = client.post(
        "/api/encode-file",
        files={"file": ("big_sample.bin", raw, "application/octet-stream")},
        data={"profile": "ofdm-cable", "passphrase": "web-ofdm-key"},
    )
    assert enc.status_code == 200
    assert enc.headers["content-type"] == "audio/wav"
    assert "x-transfer-id" in enc.headers
    assert int(enc.headers["x-total-chunks"]) == 13
    assert enc.content[:4] == b"RIFF"

    # Decode uploaded streaming WAV via /api/decode-wav
    dec = client.post(
        "/api/decode-wav",
        files={"file": ("sample.wav", enc.content, "audio/wav")},
        data={"profile": "ofdm-cable", "passphrase": "web-ofdm-key", "save": "true"},
    )
    assert dec.status_code == 200
    body = dec.json()
    assert body["payload_type"] == "file"
    assert body["filename"] == "big_sample.bin"
    assert body["size_bytes"] == 100_000
    assert body["sha256"] == expected_sha
    assert body["encrypted"] is True

    # Download saved file and verify exact match
    saved_rel = body["stored"]["saved_file"]
    dl = client.get(f"/api/files/{Path(saved_rel).name}")
    assert dl.status_code == 200
    assert dl.content == raw

    # Verify /api/transfers GET and DELETE
    cp = CheckpointStore.for_save_dir(inbox)
    cp.record_chunk(0x55667788, 0, 10, 0, b"data", profile_name="ofdm-cable")
    cp.close()

    tr_res = client.get("/api/transfers")
    assert tr_res.status_code == 200
    tlist = tr_res.json()["transfers"]
    assert len(tlist) == 1
    assert tlist[0]["transfer_id"] == "55667788"

    del_res = client.delete("/api/transfers/55667788")
    assert del_res.status_code == 200
    assert client.get("/api/transfers").json()["transfers"] == []


def test_tui_ofdm_large_file_streaming_and_transfers_cmd(tmp_path: Path):
    pytest.importorskip("textual")
    from acoustic_modem.tui import AcousticModemApp, MessageCard, TuiConfig

    class _MockHandle:
        def close(self) -> None:
            pass

    class _MockBackend:
        def __init__(self) -> None:
            self.played: list[np.ndarray] = []
            self._on_chunk = None

        def list_devices(self):
            return [
                AudioDevice(0, "Mic", 1, 0, 48000.0, True, False),
                AudioDevice(1, "Spk", 0, 2, 48000.0, False, True),
            ]

        def play(self, samples, sample_rate, device=None):  # noqa: ARG002
            self.played.append(np.asarray(samples, dtype=np.float32).copy())

        def open_input_stream(self, sample_rate, device, on_chunk):  # noqa: ARG002
            self._on_chunk = on_chunk
            return _MockHandle()

    rng = np.random.default_rng(4242)
    raw = rng.bytes(80_000)  # > 64 KB FSK cap
    src = tmp_path / "tui_80kb.bin"
    src.write_bytes(raw)
    inbox = tmp_path / "tui_inbox"

    # Seed an incomplete checkpoint to verify `/transfers` command
    cp = CheckpointStore.for_save_dir(inbox)
    cp.record_chunk(0xAABBCCDD, 0, 4, 0, b"chunk0", profile_name="ofdm-cable")
    cp.close()

    backend = _MockBackend()
    cfg = TuiConfig(
        profile_name="ofdm-cable",
        mode="simplex",
        save_dir=str(inbox),
        warmup_s=0.0,
        tx_cooldown_s=0.0,
        turnaround_delay_s=0.0,
    )
    app = AcousticModemApp(config=cfg, audio_backend=backend)

    async def _run():
        async with app.run_test() as pilot:
            # Test /transfers command
            inp = app.query_one("#compose-input")
            inp.value = "/transfers"
            await pilot.press("enter")
            await pilot.pause(0.1)
            cards_text = "\n".join(str(c.render()) for c in app.query(MessageCard))
            assert "AABBCCDD" in cards_text

            # Send 80 KB binary file via /file <path>
            inp.value = f"/file {src}"
            await pilot.press("enter")

            deadline = time.monotonic() + 15.0
            while time.monotonic() < deadline:
                cards = "\n".join(str(c.render()) for c in app.query(MessageCard))
                if "✓ File Sent" in cards:
                    break
                await asyncio.sleep(0.05)
            else:
                raise AssertionError("Timed out waiting for OFDM file send in TUI")

            # Verify streamed waveform decodes back byte-for-byte!
            assert len(backend.played) >= 10
            full_wave = np.concatenate(backend.played)
            decoded, _ = decode_audio_buffer(full_wave, get_profile("ofdm-cable"))
            assert decoded.payload_type == "file"
            assert decoded.filename == "tui_80kb.bin"
            assert decoded.data == raw

    asyncio.run(_run())
