"""Headless automated tests for the Phase 8 Textual TUI dashboard."""

from __future__ import annotations

import asyncio
import threading
import time
from typing import Callable

import numpy as np
from textual.widgets import Input, Select

from acoustic_modem.audio_io import AudioDevice, StreamingReceiver
from acoustic_modem.chat import ChatSession
from acoustic_modem.cli import build_parser
from acoustic_modem.dsp import SyncResult, decode_audio_buffer, modulate_transfer
from acoustic_modem.framing import DecodedMessage, encode_chat_transfer
from acoustic_modem.profiles import get_profile
from acoustic_modem.storage import MessageStore
from acoustic_modem.tui import (
    AcousticModemApp,
    MessageCard,
    NoiseFloorTracker,
    SendFileModal,
    TuiConfig,
)


class _MockStreamHandle:
    def __init__(self, on_close: Callable[[], None]) -> None:
        self._on_close = on_close
        self.closed = False

    def close(self) -> None:
        if not self.closed:
            self.closed = True
            self._on_close()


class MockAudioBackend:
    """In-memory AudioBackend for deterministic headless TUI testing."""

    def __init__(
        self,
        on_play: Callable[[np.ndarray, int], None] | None = None,
    ) -> None:
        self.devices = [
            AudioDevice(0, "Mock Mic", 1, 0, 48000.0, True, False),
            AudioDevice(1, "Mock Speaker", 0, 2, 48000.0, False, True),
        ]
        self.played: list[tuple[np.ndarray, int, int | str | None]] = []
        self.play_event = threading.Event()
        self.stream_open_count = 0
        self._on_play = on_play
        self._on_chunk: Callable[[np.ndarray], None] | None = None

    def list_devices(self) -> list[AudioDevice]:
        return list(self.devices)

    def play(
        self,
        samples: np.ndarray,
        sample_rate: int,
        device: int | str | None = None,
    ) -> None:
        arr = np.asarray(samples, dtype=np.float32).copy()
        self.played.append((arr, sample_rate, device))
        self.play_event.set()
        if self._on_play is not None:
            self._on_play(arr, sample_rate)

    def open_input_stream(
        self,
        sample_rate: int,  # noqa: ARG002
        device: int | str | None,  # noqa: ARG002
        on_chunk: Callable[[np.ndarray], None],
    ) -> _MockStreamHandle:
        self.stream_open_count += 1
        self._on_chunk = on_chunk

        def _clear() -> None:
            if self._on_chunk is on_chunk:
                self._on_chunk = None

        return _MockStreamHandle(_clear)

    def inject_waveform(self, waveform: np.ndarray, chunk_size: int = 4096) -> None:
        """Feed a waveform in realistic audio blocks plus trailing silence."""
        cb = self._on_chunk
        assert cb is not None, "Input stream is not open"
        pad = np.zeros(24000, dtype=np.float32)
        full = np.concatenate([np.asarray(waveform, dtype=np.float32), pad])
        for i in range(0, len(full), chunk_size):
            cb(full[i : i + chunk_size])


async def _wait_until(predicate: Callable[[], bool], timeout_s: float = 8.0) -> None:
    deadline = time.monotonic() + timeout_s
    while time.monotonic() < deadline:
        if predicate():
            return
        await asyncio.sleep(0.05)
    raise AssertionError("Timed out waiting for condition")


def _fast_config(save_dir, **overrides) -> TuiConfig:
    defaults = dict(
        profile_name="audible-fast",
        mode="chat",
        sender_name="Alice",
        save_dir=str(save_dir),
        warmup_s=0.0,
        tx_cooldown_s=0.0,
        turnaround_delay_s=0.0,
        ack_timeout=5.0,
        retry_backoff_range=(0.0, 0.0),
    )
    defaults.update(overrides)
    return TuiConfig(**defaults)


def test_noise_floor_tracker():
    tracker = NoiseFloorTracker(window_size=10)
    for val in [-50.0, -48.0, -52.0, -49.0, -20.0, -15.0]:
        cur, floor, peak = tracker.update(val)
    assert cur == -15.0
    assert peak == -15.0
    assert -52.0 <= floor <= -48.0
    assert NoiseFloorTracker.dbfs_to_percent(-60.0) == 0.0
    assert NoiseFloorTracker.dbfs_to_percent(0.0) == 100.0
    assert 49.0 <= NoiseFloorTracker.dbfs_to_percent(-30.0) <= 51.0


def test_cli_tui_parser_args():
    parser = build_parser()
    args = parser.parse_args(
        [
            "tui",
            "--mode",
            "simplex",
            "--name",
            "Alice",
            "--profile",
            "audible-fast",
            "-p",
            "secret",
            "--save-dir",
            "/tmp/inbox",
            "--max-retries",
            "3",
        ]
    )
    assert args.command == "tui"
    assert args.mode == "simplex"
    assert args.name == "Alice"
    assert args.profile == "audible-fast"
    assert args.passphrase == "secret"
    assert args.max_retries == 3


def test_tui_loads_inbox_and_toggles_ui(tmp_path):
    store = MessageStore(tmp_path)
    store.save(
        DecodedMessage(
            text="Persisted hello",
            encrypted=True,
            compressed=False,
            header_errors_corrected=0,
            body_errors_corrected=2,
            payload_type="chat",
            sender="Bob",
        ),
        SyncResult(0, 100, 0.9, 22.5),
        "audible-fast",
    )

    backend = MockAudioBackend()
    app = AcousticModemApp(config=_fast_config(tmp_path), audio_backend=backend)

    async def _run():
        async with app.run_test() as pilot:
            await pilot.pause()
            assert app.modem_state == "LISTENING"
            assert backend.stream_open_count == 1

            cards = list(app.query(MessageCard))
            assert any("Persisted hello" in str(c.render()) for c in cards)

            # Toggle sidebar (Ctrl+B)
            sidebar = app.query_one("#sidebar")
            assert not sidebar.has_class("collapsed")
            await pilot.press("ctrl+b")
            assert sidebar.has_class("collapsed")
            await pilot.press("ctrl+b")
            assert not sidebar.has_class("collapsed")

            # Toggle verbose link events (Ctrl+L)
            feed = app.query_one("#message-feed")
            assert not feed.has_class("hide-verbose")
            await pilot.press("ctrl+l")
            assert feed.has_class("hide-verbose")

            # Toggle listening (Ctrl+R)
            await pilot.press("ctrl+r")
            assert app.modem_state == "STOPPED"
            await pilot.press("ctrl+r")
            assert app.modem_state == "LISTENING"
            assert backend.stream_open_count == 2

            # Open and cancel Send File modal (Ctrl+F -> Escape)
            await pilot.press("ctrl+f")
            await pilot.pause()
            assert isinstance(app.screen, SendFileModal)
            await pilot.press("escape")
            await pilot.pause()
            assert not isinstance(app.screen, SendFileModal)

    asyncio.run(_run())


def test_tui_chat_receive_and_auto_ack(tmp_path):
    profile = get_profile("audible-fast")
    backend = MockAudioBackend()
    app = AcousticModemApp(config=_fast_config(tmp_path), audio_backend=backend)

    tid, chunks = encode_chat_transfer("Hello TUI from Bob!", "Bob", profile)
    waveform = modulate_transfer(chunks, profile)

    async def _run():
        async with app.run_test() as pilot:
            await pilot.pause()
            backend.inject_waveform(waveform)

            await _wait_until(lambda: len(backend.played) >= 1)
            await pilot.pause()

            # Verify automatic ACK frame matches Bob's transfer_id
            ack_wave, ack_sr, _ = backend.played[0]
            assert ack_sr == profile.sample_rate
            rx = StreamingReceiver(profile)
            events = rx.feed(ack_wave) + rx.flush()
            ack_events = [e for e in events if e.kind == "ack"]
            assert len(ack_events) == 1
            assert ack_events[0].header is not None
            assert ack_events[0].header.transfer_id == tid

            # Verify message saved to MessageStore and telemetry SNR updated
            saved = MessageStore(tmp_path).load_all()
            assert len(saved) == 1
            assert saved[0].text == "Hello TUI from Bob!"
            assert saved[0].sender == "Bob"
            assert app.last_sync_snr_db is not None

            cards = list(app.query(MessageCard))
            assert any("Hello TUI from Bob!" in str(c.render()) for c in cards)

    asyncio.run(_run())


def test_tui_chat_send_and_receive_ack(tmp_path):
    profile = get_profile("audible-fast")
    bob = ChatSession(profile=profile, sender_name="Bob")

    def _peer_bridge(wave: np.ndarray, _sr: int) -> None:
        # Simulated peer Bob decodes Alice's TX and sends ACK after Alice's TX finishes
        # (so Alice's half-duplex tx_mute has cleared, just like real over-air turnaround).
        events = bob.feed_audio(wave) + bob.flush()
        for ev in events:
            if ev.kind == "tx_audio" and ev.waveform is not None:
                threading.Timer(0.1, backend.inject_waveform, args=(ev.waveform,)).start()

    backend = MockAudioBackend(on_play=_peer_bridge)
    app = AcousticModemApp(config=_fast_config(tmp_path), audio_backend=backend)

    async def _run():
        async with app.run_test() as pilot:
            await pilot.pause()
            inp = app.query_one("#compose-input", Input)
            inp.value = "Ping from Alice TUI"
            await pilot.press("enter")

            def _is_delivered() -> bool:
                return any(
                    "✓ Delivered" in str(c.render())
                    for c in app.query(MessageCard)
                )

            await _wait_until(_is_delivered)
            assert len(backend.played) == 1

    asyncio.run(_run())


def test_tui_simplex_send_text_file_and_hot_reload(tmp_path):
    sample_file = tmp_path / "payload.bin"
    sample_bytes = b"\x00\x01\x02acoustic-tui-file\xff"
    sample_file.write_bytes(sample_bytes)

    backend = MockAudioBackend()
    app = AcousticModemApp(
        config=_fast_config(tmp_path, profile_name="audible-robust", mode="chat"),
        audio_backend=backend,
    )

    async def _run():
        async with app.run_test() as pilot:
            await pilot.pause()

            # Hot-reload mode -> simplex and profile -> audible-fast
            app.query_one("#mode-select", Select).value = "simplex"
            app.query_one("#profile-select", Select).value = "audible-fast"
            await pilot.pause()

            assert app.config.mode == "simplex"
            assert app.profile.name == "audible-fast"
            assert app._simplex_receiver is not None
            assert app._chat_session is None

            # Send simplex text
            inp = app.query_one("#compose-input", Input)
            inp.value = "Simplex broadcast test"
            await pilot.press("enter")
            await _wait_until(lambda: len(backend.played) >= 1)

            msg, _ = decode_audio_buffer(
                backend.played[0][0], get_profile("audible-fast")
            )
            assert msg.text == "Simplex broadcast test"

            # Send binary file via /file command
            inp.value = f"/file {sample_file}"
            await pilot.press("enter")
            await _wait_until(lambda: len(backend.played) >= 2)

            file_msg, _ = decode_audio_buffer(
                backend.played[1][0], get_profile("audible-fast")
            )
            assert file_msg.payload_type == "file"
            assert file_msg.filename == "payload.bin"
            assert file_msg.data == sample_bytes

    asyncio.run(_run())
