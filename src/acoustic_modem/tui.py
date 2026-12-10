"""Interactive Textual Terminal UI (TUI) dashboard for Acoustic Modem."""

from __future__ import annotations

from collections import deque
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
import queue
import random
import socket
import threading
import time
from typing import Any, Callable, Literal, Protocol

import numpy as np
from rich.markup import escape
from textual.app import App, ComposeResult
from textual.binding import Binding
from textual.containers import Horizontal, Vertical, VerticalScroll
from textual.screen import ModalScreen
from textual.widgets import Button, Footer, Header, Input, Label, ProgressBar, Select, Static

from .audio_io import (
    AudioDevice,
    AudioIOError,
    ReceiverEvent,
    StreamingReceiver,
    _import_sounddevice,
    iter_modulate_v4,
    list_audio_devices,
    play_audio,
    play_audio_stream,
)
from .chat import ChatEvent, ChatSession
from .checkpoints import CheckpointStore
from .dsp import SyncResult, modulate_transfer
from .file_arq import ArqEvent, FileTransferResponder
from .framing import (
    PAYLOAD_TEXT,
    ChunkProgress,
    DecodedMessage,
    FramingError,
    encode_file_transfer,
    encode_text_transfer,
)
from .framing_v4 import (
    encode_v4_bytes_transfer,
    iter_encode_v4_file,
    prepare_v4_file_transfer,
)
from .profiles import DEFAULT_PROFILE, PROFILES, AudioProfile, get_profile
from .storage import MessageStore, StoredMessage

TuiMode = Literal["chat", "simplex"]


@dataclass
class TuiConfig:
    """Initial and runtime configuration for the Acoustic Modem TUI."""

    profile_name: str = DEFAULT_PROFILE
    mode: TuiMode = "chat"
    sender_name: str | None = None
    passphrase: str | None = None
    input_device: int | str | None = None
    output_device: int | str | None = None
    save_dir: str = "./inbox"
    no_save: bool = False
    amplitude: float = 0.8
    max_retries: int = 2
    ack_timeout: float | None = None
    sync_threshold: float = 0.16
    auto_listen: bool = True
    warmup_s: float = 0.25
    tx_cooldown_s: float = 0.40
    turnaround_delay_s: float = 0.35
    retry_backoff_range: tuple[float, float] = (1.0, 2.5)
    history_limit: int = 50

    def resolved_sender_name(self) -> str:
        raw = (self.sender_name or socket.gethostname()).strip()
        return raw[:64] or "Node"

    def resolved_ack_timeout(self) -> float:
        if self.ack_timeout is not None:
            return self.ack_timeout
        return get_profile(self.profile_name).ack_timeout_s


class AudioStreamHandle(Protocol):
    """Minimal closeable microphone capture handle."""

    def close(self) -> None: ...


class AudioBackend(Protocol):
    """Hardware-independent audio I/O boundary for live use and headless testing."""

    def list_devices(self) -> list[AudioDevice]: ...

    def play(
        self,
        samples: np.ndarray,
        sample_rate: int,
        device: int | str | None = None,
    ) -> None: ...

    def open_input_stream(
        self,
        sample_rate: int,
        device: int | str | None,
        on_chunk: Callable[[np.ndarray], None],
    ) -> AudioStreamHandle: ...


class _SoundDeviceStreamHandle:
    def __init__(self, stream: Any) -> None:
        self._stream = stream

    def close(self) -> None:
        try:
            self._stream.stop()
        except Exception:
            pass
        try:
            self._stream.close()
        except Exception:
            pass


class DefaultAudioBackend:
    """Production audio backend powered by sounddevice / PortAudio."""

    def list_devices(self) -> list[AudioDevice]:
        return list_audio_devices()

    def play(
        self,
        samples: np.ndarray,
        sample_rate: int,
        device: int | str | None = None,
    ) -> None:
        play_audio(samples, sample_rate, device=device)

    def open_input_stream(
        self,
        sample_rate: int,
        device: int | str | None,
        on_chunk: Callable[[np.ndarray], None],
    ) -> AudioStreamHandle:
        sd = _import_sounddevice()

        def _cb(indata, frames, time_info, status):  # noqa: ARG001
            on_chunk(indata[:, 0].copy())

        try:
            stream = sd.InputStream(
                samplerate=sample_rate,
                channels=1,
                dtype="float32",
                device=device,
                blocksize=0,
                latency="high",
                callback=_cb,
            )
            stream.start()
        except Exception as exc:
            raise AudioIOError(f"Failed to open microphone stream: {exc}") from exc
        return _SoundDeviceStreamHandle(stream)


class NoiseFloorTracker:
    """Tracks live input dBFS, peak hold, and rolling ambient noise floor."""

    def __init__(self, window_size: int = 60) -> None:
        self._samples: deque[float] = deque(maxlen=window_size)
        self.current_dbfs: float = -90.0
        self.peak_dbfs: float = -90.0
        self.noise_floor_dbfs: float = -90.0

    def update(self, dbfs: float) -> tuple[float, float, float]:
        clamped = max(-90.0, min(0.0, float(dbfs)))
        self.current_dbfs = clamped
        if clamped >= self.peak_dbfs:
            self.peak_dbfs = clamped
        else:
            self.peak_dbfs = max(clamped, self.peak_dbfs - 1.5)
        self._samples.append(clamped)
        if self._samples:
            self.noise_floor_dbfs = float(np.percentile(list(self._samples), 20))
        return self.current_dbfs, self.noise_floor_dbfs, self.peak_dbfs

    @staticmethod
    def dbfs_to_percent(dbfs: float) -> float:
        return max(0.0, min(100.0, ((dbfs + 60.0) / 60.0) * 100.0))

    def reset(self) -> None:
        self._samples.clear()
        self.current_dbfs = -90.0
        self.peak_dbfs = -90.0
        self.noise_floor_dbfs = -90.0


def _format_utc_hhmmss(iso_ts: str | None = None) -> str:
    if iso_ts:
        try:
            dt = datetime.fromisoformat(iso_ts)
            return dt.strftime("%H:%M:%S")
        except ValueError:
            pass
    return datetime.now(timezone.utc).strftime("%H:%M:%S")


def _format_size(n: int) -> str:
    if n < 1024:
        return f"{n} B"
    if n < 1024 * 1024:
        return f"{n / 1024:.1f} KB"
    return f"{n / (1024 * 1024):.1f} MB"


def _format_eta(seconds: float | None) -> str:
    if seconds is None or seconds < 0:
        return "--:--"
    total = int(round(seconds))
    mins, secs = divmod(total, 60)
    hrs, mins = divmod(mins, 60)
    return f"{hrs:02d}:{mins:02d}:{secs:02d}" if hrs > 0 else f"{mins:02d}:{secs:02d}"


class SendFileModal(ModalScreen[str | None]):
    """Modal dialog for selecting/entering a file path to transmit."""

    CSS = """
    SendFileModal {
        align: center middle;
    }
    #file-modal-box {
        width: 72;
        height: auto;
        border: thick $accent;
        background: $surface;
        padding: 1 2;
    }
    #file-modal-title {
        text-style: bold;
        margin-bottom: 1;
    }
    #file-modal-hint, #file-modal-estimate {
        color: $text-muted;
        margin-bottom: 1;
    }
    #file-modal-buttons {
        height: auto;
        margin-top: 1;
        align-horizontal: right;
    }
    #file-modal-buttons Button {
        margin-left: 1;
    }
    """

    BINDINGS = [Binding("escape", "cancel", "Cancel")]

    def __init__(self, profile: AudioProfile | None = None) -> None:
        super().__init__()
        self._profile = profile

    def compose(self) -> ComposeResult:
        cap_bytes = (
            self._profile.max_transfer_bytes if self._profile is not None else 65_536
        )
        cap_str = _format_size(cap_bytes)
        with Vertical(id="file-modal-box"):
            yield Static(f"Send File Over Audio (<= {cap_str})", id="file-modal-title")
            yield Static(
                "Enter a path to a text or binary file to encode and transmit:",
                id="file-modal-hint",
            )
            yield Input(placeholder="/path/to/file.bin", id="file-path-input")
            yield Static("", id="file-modal-estimate")
            with Horizontal(id="file-modal-buttons"):
                yield Button("Cancel", id="file-cancel")
                yield Button("Send File", variant="primary", id="file-confirm")

    def on_mount(self) -> None:
        self.query_one("#file-path-input", Input).focus()

    def on_input_changed(self, event: Input.Changed) -> None:
        if event.input.id != "file-path-input":
            return
        est_lbl = self.query_one("#file-modal-estimate", Static)
        raw = event.value.strip()
        if not raw:
            est_lbl.update("")
            return
        p = Path(raw).expanduser()
        if p.is_file():
            sz = p.stat().st_size
            if self._profile is not None:
                est_s = self._profile.estimate_transfer_duration_s(sz)
                warn = " (>30 min!)" if est_s > 1800 else ""
                over = " [EXCEEDS CAP]" if sz > self._profile.max_transfer_bytes else ""
                est_lbl.update(
                    f"Size: {_format_size(sz)} | Est. duration: ~{_format_eta(est_s)}{warn}{over}"
                )
            else:
                est_lbl.update(f"Size: {_format_size(sz)}")
        else:
            est_lbl.update("")

    def action_cancel(self) -> None:
        self.dismiss(None)

    def _submit(self) -> None:
        raw = self.query_one("#file-path-input", Input).value.strip()
        self.dismiss(raw if raw else None)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "file-path-input":
            self._submit()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        if event.button.id == "file-confirm":
            self._submit()
        elif event.button.id == "file-cancel":
            self.dismiss(None)


class MessageCard(Static):
    """A styled incoming, outgoing, or system entry in the message feed."""

    def __init__(
        self,
        markup_text: str,
        *,
        classes: str = "",
        card_id: str | None = None,
    ) -> None:
        super().__init__(markup_text, classes=classes, id=card_id)


class AcousticModemApp(App[None]):
    """Interactive 3-zone Textual dashboard for Acoustic Modem."""

    TITLE = "Acoustic Modem"
    SUB_TITLE = "Offline Audio Communicator (Protocol v3)"

    CSS = """
    Screen {
        layout: vertical;
    }

    #telemetry-bar {
        height: 5;
        dock: top;
        background: $panel;
        border-bottom: solid $primary-darken-2;
        padding: 0 1;
        layout: vertical;
    }

    #telemetry-top-row {
        height: 2;
        align-vertical: middle;
    }

    #state-badge {
        width: 16;
        content-align: center middle;
        text-style: bold;
        background: $surface-darken-1;
        color: $text;
        margin-right: 1;
    }

    #state-badge.state-listening {
        background: $success-darken-2;
        color: $text;
    }
    #state-badge.state-rx {
        background: $primary;
        color: $text;
    }
    #state-badge.state-tx {
        background: $warning-darken-1;
        color: $text;
    }
    #state-badge.state-stopped {
        background: $error-darken-2;
        color: $text;
    }

    #level-label {
        width: 24;
        margin-right: 1;
    }

    #level-bar {
        width: 1fr;
        margin-right: 1;
    }

    #snr-label {
        width: 34;
        content-align: right middle;
    }

    #telemetry-bottom-row {
        height: 2;
        align-vertical: middle;
    }

    #chunk-label {
        width: 28;
        color: $text-muted;
        margin-right: 1;
    }

    #chunk-bar {
        width: 1fr;
    }

    #body-split {
        height: 1fr;
        layout: horizontal;
    }

    #sidebar {
        width: 34;
        background: $panel;
        border-right: solid $primary-darken-2;
        padding: 1 1;
        overflow-y: auto;
    }

    #sidebar.collapsed {
        display: none;
    }

    .sidebar-heading {
        text-style: bold;
        color: $accent;
        margin-bottom: 1;
    }

    .field-label {
        color: $text-muted;
        margin-top: 1;
    }

    #sidebar Select, #sidebar Input {
        width: 100%;
    }

    #sidebar-actions {
        height: auto;
        margin-top: 1;
    }

    #apply-btn {
        width: 100%;
        margin-top: 1;
    }

    #listen-toggle-btn {
        width: 100%;
        margin-top: 1;
    }

    #main-pane {
        width: 1fr;
        height: 1fr;
        layout: vertical;
    }

    #message-feed {
        height: 1fr;
        padding: 1 2;
        background: $surface;
    }

    #message-feed.hide-verbose .verbose-event {
        display: none;
    }

    .msg-incoming {
        background: $panel;
        border-left: thick $success;
        padding: 0 1;
        margin-bottom: 1;
    }

    .msg-outgoing {
        background: $panel;
        border-left: thick $primary;
        padding: 0 1;
        margin-bottom: 1;
    }

    .msg-history {
        background: $surface-darken-1;
        border-left: thick $secondary;
        padding: 0 1;
        margin-bottom: 1;
    }

    .msg-system {
        color: $text-muted;
        padding: 0 1;
        margin-bottom: 0;
    }

    .msg-error {
        color: $error;
        padding: 0 1;
        margin-bottom: 1;
    }

    #compose-bar {
        height: 3;
        dock: bottom;
        background: $panel;
        border-top: solid $primary-darken-2;
        padding: 0 1;
        align-vertical: middle;
    }

    #compose-input {
        width: 1fr;
        margin-right: 1;
    }

    #send-btn {
        width: 10;
        margin-right: 1;
    }

    #send-file-btn {
        width: 13;
    }
    """

    BINDINGS = [
        Binding("ctrl+b", "toggle_sidebar", "Sidebar"),
        Binding("ctrl+l", "toggle_verbose", "Link Log"),
        Binding("ctrl+f", "open_file_modal", "Send File"),
        Binding("ctrl+x", "cancel_tx", "Cancel TX"),
        Binding("ctrl+r", "toggle_listening", "Listen"),
        Binding("ctrl+q", "quit", "Quit"),
    ]

    def __init__(
        self,
        config: TuiConfig | None = None,
        audio_backend: AudioBackend | None = None,
    ) -> None:
        super().__init__()
        self.config = config or TuiConfig()
        self.audio_backend: AudioBackend = audio_backend or DefaultAudioBackend()
        self.profile: AudioProfile = get_profile(self.config.profile_name)
        self.store: MessageStore | None = (
            None if self.config.no_save else MessageStore(self.config.save_dir)
        )
        self.noise_tracker = NoiseFloorTracker()
        self.last_sync_snr_db: float | None = None
        self.modem_state: str = "STOPPED"
        self.verbose_events: bool = True

        self._devices: list[AudioDevice] = []
        self._suppress_select_events: bool = True

        # Active modem session (ChatSession, FileTransferResponder, or StreamingReceiver)
        self._session_lock = threading.Lock()
        self._chat_session: ChatSession | None = None
        self._simplex_receiver: StreamingReceiver | None = None
        self._arq_responder: FileTransferResponder | None = None
        self._checkpoint_store: CheckpointStore | None = None

        # Audio capture & TX threading state
        self._listening: bool = False
        self._rx_stop_event = threading.Event()
        self._rx_thread: threading.Thread | None = None
        self._input_stream: AudioStreamHandle | None = None
        self._audio_queue: queue.Queue[np.ndarray] = queue.Queue()
        self._tx_mute = threading.Event()
        self._tx_cancel_event = threading.Event()
        self._tx_lock = threading.Lock()
        self._ack_events: dict[int, threading.Event] = {}
        self._outgoing_cards: dict[int, tuple[MessageCard, str, str, int, bool]] = {}
        self._last_level_ui_update: float = 0.0

    # ------------------------------------------------------------------
    # UI Composition & Lifecycle
    # ------------------------------------------------------------------

    def compose(self) -> ComposeResult:
        yield Header(show_clock=True)

        with Vertical(id="telemetry-bar"):
            with Horizontal(id="telemetry-top-row"):
                yield Static("STOPPED", id="state-badge", classes="state-stopped")
                yield Static("Mic: -90.0 dBFS", id="level-label")
                yield ProgressBar(total=100, show_eta=False, show_percentage=False, id="level-bar")
                yield Static("Floor: -- dB | Sync SNR: -- dB", id="snr-label")
            with Horizontal(id="telemetry-bottom-row"):
                yield Static("Chunks: idle", id="chunk-label")
                yield ProgressBar(total=100, show_eta=False, show_percentage=True, id="chunk-bar")

        with Horizontal(id="body-split"):
            with Vertical(id="sidebar"):
                yield Static("Modem Settings", classes="sidebar-heading")

                yield Label("Mode", classes="field-label")
                yield Select(
                    [("Two-Way Chat (ACK/NACK)", "chat"), ("Simplex (One-Way)", "simplex")],
                    value=self.config.mode,
                    allow_blank=False,
                    id="mode-select",
                )

                yield Label("Audio Profile", classes="field-label")
                profile_opts = []
                for name in sorted(PROFILES):
                    p = PROFILES[name]
                    thr = p.estimated_throughput_bps
                    if thr >= 1024:
                        rate_lbl = f"~{thr / 1024:.1f} KB/s"
                    elif thr >= 10:
                        rate_lbl = f"~{thr:.0f} B/s"
                    else:
                        rate_lbl = f"~{thr:.1f} B/s"
                    profile_opts.append((f"{name} ({rate_lbl})", name))
                yield Select(
                    profile_opts,
                    value=self.config.profile_name,
                    allow_blank=False,
                    id="profile-select",
                )

                yield Label("Input Microphone", classes="field-label")
                yield Select(
                    [("System Default", "__default__")],
                    value="__default__",
                    allow_blank=False,
                    id="input-device-select",
                )

                yield Label("Output Speaker", classes="field-label")
                yield Select(
                    [("System Default", "__default__")],
                    value="__default__",
                    allow_blank=False,
                    id="output-device-select",
                )

                yield Label("Nickname (Chat)", classes="field-label")
                yield Input(
                    value=self.config.resolved_sender_name(),
                    placeholder="Your nickname",
                    id="nickname-input",
                )

                yield Label("Passphrase (AES-256-GCM)", classes="field-label")
                yield Input(
                    value=self.config.passphrase or "",
                    placeholder="Leave blank for plaintext",
                    password=True,
                    id="passphrase-input",
                )

                yield Button("Apply Identity & Key", variant="primary", id="apply-btn")
                yield Button("Stop Listening", variant="warning", id="listen-toggle-btn")

            with Vertical(id="main-pane"):
                yield VerticalScroll(id="message-feed")
                with Horizontal(id="compose-bar"):
                    yield Input(
                        placeholder="Type message, or /file <path>, /clear, /quit...",
                        id="compose-input",
                    )
                    yield Button("Send", variant="primary", id="send-btn")
                    yield Button("Send File", id="send-file-btn")

        yield Footer()

    def on_mount(self) -> None:
        self._populate_device_selectors()
        self._rebuild_session()
        self._load_inbox_history()
        self._suppress_select_events = False
        self._update_subtitle()

        if self.config.auto_listen:
            self.start_listening()
        else:
            self._set_modem_state("STOPPED")
            self._update_listen_button()

        self.query_one("#compose-input", Input).focus()

    def on_unmount(self) -> None:
        self._tx_cancel_event.set()
        self.stop_listening()
        if self._checkpoint_store is not None:
            self._checkpoint_store.close()
            self._checkpoint_store = None

    # ------------------------------------------------------------------
    # Device Enumeration & Session Management
    # ------------------------------------------------------------------

    def _populate_device_selectors(self) -> None:
        try:
            self._devices = self.audio_backend.list_devices()
        except Exception as exc:
            self._devices = []
            self._append_error(f"Could not enumerate audio devices: {exc}")

        in_opts: list[tuple[str, str]] = [("System Default", "__default__")]
        out_opts: list[tuple[str, str]] = [("System Default", "__default__")]
        for dev in self._devices:
            if dev.max_input_channels > 0:
                tag = " *" if dev.is_default_input else ""
                in_opts.append((f"[{dev.index}] {dev.name[:24]}{tag}", str(dev.index)))
            if dev.max_output_channels > 0:
                tag = " *" if dev.is_default_output else ""
                out_opts.append((f"[{dev.index}] {dev.name[:24]}{tag}", str(dev.index)))

        in_val = self._match_device_option(self.config.input_device, in_opts)
        out_val = self._match_device_option(self.config.output_device, out_opts)

        in_select = self.query_one("#input-device-select", Select)
        out_select = self.query_one("#output-device-select", Select)
        in_select.set_options(in_opts)
        in_select.value = in_val
        out_select.set_options(out_opts)
        out_select.value = out_val

    def _match_device_option(
        self,
        configured: int | str | None,
        options: list[tuple[str, str]],
    ) -> str:
        if configured is None:
            return "__default__"
        target = str(configured)
        for _, val in options:
            if val == target:
                return val
        for dev in self._devices:
            if target.lower() in dev.name.lower():
                if any(val == str(dev.index) for _, val in options):
                    return str(dev.index)
        return "__default__"

    def _rebuild_session(self) -> None:
        self.profile = get_profile(self.config.profile_name)
        passphrase = self.config.passphrase or None
        with self._session_lock:
            if self._checkpoint_store is not None:
                self._checkpoint_store.close()
                self._checkpoint_store = None

            if self.profile.phy == "ofdm":
                if not self.config.no_save:
                    self._checkpoint_store = CheckpointStore.for_save_dir(
                        self.config.save_dir
                    )
                files_dir = self.store.files_dir if self.store is not None else None
                self._chat_session = None
                if self.config.mode == "chat":
                    self._arq_responder = FileTransferResponder(
                        profile=self.profile,
                        passphrase=passphrase,
                        checkpoint_store=self._checkpoint_store,
                        output_files_dir=files_dir,
                        amplitude=self.config.amplitude,
                        sync_threshold=self.config.sync_threshold,
                    )
                    self._simplex_receiver = None
                else:
                    self._arq_responder = None
                    self._simplex_receiver = StreamingReceiver(
                        profile=self.profile,
                        passphrase=passphrase,
                        sync_threshold=self.config.sync_threshold,
                        checkpoint_store=self._checkpoint_store,
                        output_files_dir=files_dir,
                    )
            elif self.config.mode == "chat":
                self._arq_responder = None
                self._chat_session = ChatSession(
                    profile=self.profile,
                    sender_name=self.config.resolved_sender_name(),
                    passphrase=passphrase,
                    amplitude=self.config.amplitude,
                    max_retries=self.config.max_retries,
                    sync_threshold=self.config.sync_threshold,
                )
                self._simplex_receiver = None
            else:
                self._arq_responder = None
                self._chat_session = None
                self._simplex_receiver = StreamingReceiver(
                    profile=self.profile,
                    passphrase=passphrase,
                    sync_threshold=self.config.sync_threshold,
                )
        self._update_subtitle()

    def _update_subtitle(self) -> None:
        enc = "AES-256" if self.config.passphrase else "Plaintext"
        mode_lbl = "Chat" if self.config.mode == "chat" else "Simplex"
        self.sub_title = f"{mode_lbl} | {self.profile.name} | {enc}"

    def _load_inbox_history(self) -> None:
        if self.store is None:
            return
        try:
            records = self.store.load_all()
        except Exception as exc:
            self._append_error(f"Failed to read inbox history: {exc}")
            return
        if not records:
            return
        recent = records[-self.config.history_limit :]
        self._append_system(
            f"Loaded {len(recent)} persisted message(s) from {self.store.save_dir}",
            verbose=False,
        )
        for rec in recent:
            self._append_stored_record(rec)

    # ------------------------------------------------------------------
    # Audio Capture Lifecycle
    # ------------------------------------------------------------------

    def start_listening(self) -> None:
        if self._listening:
            return
        self._rx_stop_event.clear()
        self._audio_queue = queue.Queue()
        self.noise_tracker.reset()

        def _on_chunk(chunk: np.ndarray) -> None:
            if self._tx_mute.is_set():
                return
            self._audio_queue.put(chunk)

        try:
            self._input_stream = self.audio_backend.open_input_stream(
                sample_rate=self.profile.sample_rate,
                device=self.config.input_device,
                on_chunk=_on_chunk,
            )
        except Exception as exc:
            self._listening = False
            self._set_modem_state("STOPPED")
            self._update_listen_button()
            self._append_error(f"Microphone unavailable: {exc}")
            return

        self._listening = True
        self._set_modem_state("LISTENING")
        self._update_listen_button()
        self._rx_thread = threading.Thread(target=self._rx_worker, daemon=True)
        self._rx_thread.start()
        self._append_system(
            f"Listening ({self.config.mode}, profile={self.profile.name})",
            verbose=True,
        )

    def stop_listening(self) -> None:
        was_listening = self._listening
        self._listening = False
        self._rx_stop_event.set()
        if self._input_stream is not None:
            self._input_stream.close()
            self._input_stream = None
        if self._rx_thread is not None and self._rx_thread.is_alive():
            self._rx_thread.join(timeout=2.0)
        self._rx_thread = None
        if was_listening and self.is_running:
            self._set_modem_state("STOPPED")
            self._update_listen_button()
            self._append_system("Listener stopped.", verbose=True)

    def _restart_pipeline(self, reason: str) -> None:
        was_listening = self._listening
        if was_listening:
            self.stop_listening()
        self._rebuild_session()
        self._append_system(f"Reconfigured: {reason}", verbose=False)
        if was_listening:
            self.start_listening()

    def _rx_worker(self) -> None:
        warmup = int(round(self.config.warmup_s * self.profile.sample_rate))
        while not self._rx_stop_event.is_set():
            try:
                chunk = self._audio_queue.get(timeout=0.1)
            except queue.Empty:
                self._poll_stalled_transfers()
                continue

            if warmup > 0:
                if len(chunk) <= warmup:
                    warmup -= len(chunk)
                    continue
                chunk = chunk[warmup:]
                warmup = 0

            self._process_rx_chunk(chunk)

    def _poll_stalled_transfers(self) -> None:
        with self._session_lock:
            session = self._chat_session
            if session is None:
                return
            events = session.check_stalled_transfers()
        for ev in events:
            if ev.kind == "tx_audio" and ev.waveform is not None:
                self._post_ui(
                    self._append_system,
                    f"NACK -> requesting missing chunks {list(ev.missing_chunks)}",
                    True,
                )
                self._transmit_waveform(ev.waveform)

    def _process_rx_chunk(self, chunk: np.ndarray) -> None:
        with self._session_lock:
            chat_session = self._chat_session
            arq_responder = self._arq_responder
            simplex_rx = self._simplex_receiver

        if chat_session is not None:
            events = chat_session.feed_audio(chunk)
            dbfs = chat_session.last_rms_dbfs
            rx_state = chat_session.receiver.state
            self._maybe_push_level(dbfs, rx_state)
            for ev in events:
                self._handle_chat_event(ev)
        elif arq_responder is not None:
            arq_events = arq_responder.feed_audio(chunk)
            dbfs = arq_responder.receiver.last_rms_dbfs
            rx_state = arq_responder.receiver.state
            self._maybe_push_level(dbfs, rx_state)
            for aev in arq_events:
                self._handle_arq_event(aev)
        elif simplex_rx is not None:
            rx_events = simplex_rx.feed(chunk)
            dbfs = simplex_rx.last_rms_dbfs
            rx_state = simplex_rx.state
            self._maybe_push_level(dbfs, rx_state)
            for ev in rx_events:
                self._handle_simplex_event(ev)

    def _maybe_push_level(self, dbfs: float, rx_state: str) -> None:
        now = time.monotonic()
        if now - self._last_level_ui_update < 0.08:
            return
        self._last_level_ui_update = now
        self._post_ui(self._update_telemetry_level, dbfs, rx_state)

    def _post_ui(self, func: Callable[..., Any], *args: Any) -> None:
        if not self.is_running:
            return
        try:
            self.call_from_thread(func, *args)
        except Exception:
            pass

    # ------------------------------------------------------------------
    # Receiver Event Handling
    # ------------------------------------------------------------------

    def _handle_chat_event(self, ev: ChatEvent) -> None:
        if ev.kind == "incoming" and ev.message is not None and ev.sync is not None:
            saved_rel: str | None = None
            if self.store is not None:
                saved = self.store.save(ev.message, ev.sync, self.profile.name)
                saved_rel = saved.saved_file
            self._post_ui(
                self._on_incoming_message,
                ev.message,
                ev.sync,
                ev.sender or "Peer",
                saved_rel,
            )
        elif ev.kind == "chunk" and ev.chunk is not None:
            self._post_ui(self._on_chunk_progress, ev.chunk, ev.sync)
        elif ev.kind == "ack" and ev.transfer_id is not None:
            evt = self._ack_events.get(ev.transfer_id)
            if evt is not None:
                evt.set()
            if ev.sync is not None:
                self._post_ui(self._update_sync_snr, ev.sync.snr_db)
            self._post_ui(
                self._append_system,
                f"ACK received for transfer 0x{ev.transfer_id:04X}",
                True,
            )
        elif ev.kind == "nack" and ev.transfer_id is not None:
            self._post_ui(
                self._append_system,
                f"NACK received for 0x{ev.transfer_id:04X}: missing {list(ev.missing_chunks)}",
                True,
            )
        elif ev.kind == "tx_audio" and ev.waveform is not None:
            if self.config.turnaround_delay_s > 0:
                time.sleep(self.config.turnaround_delay_s)
            self._post_ui(
                self._append_system,
                f"TX control frame ({ev.tx_reason or 'ctrl'})",
                True,
            )
            self._transmit_waveform(ev.waveform)
        elif ev.kind == "error" and ev.error:
            self._post_ui(self._append_error, f"RX error: {ev.error}")

    def _handle_arq_event(self, ev: ArqEvent) -> None:
        if ev.kind == "manifest" and ev.manifest is not None:
            m = ev.manifest
            self._post_ui(
                self._append_system,
                f"Manifest: {m.filename or 'text'} ({_format_size(m.file_size)}, "
                f"{m.total_chunks} chunks, tid=0x{m.transfer_id:08X})",
                False,
            )
        elif ev.kind == "chunk" and ev.chunk is not None:
            self._post_ui(self._on_chunk_progress, ev.chunk, ev.sync)
        elif ev.kind == "complete" and ev.message is not None and ev.sync is not None:
            saved_rel: str | None = None
            if self.store is not None:
                saved = self.store.save(ev.message, ev.sync, self.profile.name)
                saved_rel = saved.saved_file
            self._post_ui(
                self._on_incoming_message,
                ev.message,
                ev.sync,
                ev.message.sender or "Peer",
                saved_rel,
            )
        elif ev.kind == "tx_audio" and ev.waveform is not None:
            if self.config.turnaround_delay_s > 0:
                time.sleep(self.config.turnaround_delay_s)
            self._post_ui(
                self._append_system,
                f"ARQ TX ({ev.tx_reason or 'arq'})",
                True,
            )
            self._transmit_waveform(ev.waveform)
        elif ev.kind == "error" and ev.error:
            self._post_ui(self._append_error, f"RX error: {ev.error}")

    def _handle_simplex_event(self, ev: ReceiverEvent) -> None:
        if ev.kind == "sync" and ev.sync is not None:
            self._post_ui(self._update_sync_snr, ev.sync.snr_db)
            self._post_ui(
                self._append_system,
                f"Chirp sync (SNR={ev.sync.snr_db:.1f} dB, score={ev.sync.correlation_score:.2f})",
                True,
            )
        elif ev.kind == "header" and ev.header is not None:
            h = ev.header
            self._post_ui(
                self._append_system,
                f"Header: {h.body_len} B, chunk {h.chunk_index + 1}/{h.total_chunks} (FEC={h.header_errors_corrected})",
                True,
            )
        elif ev.kind == "chunk" and ev.chunk is not None:
            self._post_ui(self._on_chunk_progress, ev.chunk, ev.sync)
        elif ev.kind == "message" and ev.message is not None and ev.sync is not None:
            saved_rel: str | None = None
            if self.store is not None:
                saved = self.store.save(ev.message, ev.sync, self.profile.name)
                saved_rel = saved.saved_file
            self._post_ui(
                self._on_incoming_message,
                ev.message,
                ev.sync,
                ev.message.sender or "Peer",
                saved_rel,
            )
        elif ev.kind == "error" and ev.error:
            self._post_ui(self._append_error, f"RX error: {ev.error}")

    # ------------------------------------------------------------------
    # Transmission (Text & File)
    # ------------------------------------------------------------------

    def _transmit_waveform(self, waveform: np.ndarray) -> None:
        with self._tx_lock:
            self._tx_mute.set()
            self._post_ui(self._set_modem_state, "TX")
            try:
                self.audio_backend.play(
                    waveform,
                    self.profile.sample_rate,
                    device=self.config.output_device,
                )
                if self.config.tx_cooldown_s > 0:
                    self._post_ui(self._set_modem_state, "COOLDOWN")
                    time.sleep(self.config.tx_cooldown_s)
            finally:
                self._tx_mute.clear()
                self._post_ui(
                    self._set_modem_state,
                    "LISTENING" if self._listening else "STOPPED",
                )

    def send_text_message(self, text: str) -> None:
        clean = text.strip()
        if not clean:
            return
        if self.config.mode == "chat" and self.profile.phy != "ofdm":
            threading.Thread(
                target=self._send_chat_worker,
                args=(clean,),
                daemon=True,
            ).start()
        else:
            threading.Thread(
                target=self._send_simplex_text_worker,
                args=(clean,),
                daemon=True,
            ).start()

    def send_file_path(self, path_str: str) -> None:
        threading.Thread(
            target=self._send_file_worker,
            args=(path_str,),
            daemon=True,
        ).start()

    def _send_chat_worker(self, text: str) -> None:
        with self._session_lock:
            session = self._chat_session
        if session is None:
            return

        # Carrier-sense: wait briefly if an incoming frame is mid-flight
        wait_start = time.monotonic()
        while session.is_channel_busy and time.monotonic() - wait_start < 10.0:
            time.sleep(0.05)

        try:
            tid, chunks, waveform = session.prepare_send(text)
        except Exception as exc:
            self._post_ui(self._append_error, f"Encode failed: {exc}")
            return

        ev_ack = threading.Event()
        self._ack_events[tid] = ev_ack
        ack_timeout = self.config.resolved_ack_timeout()
        encrypted = bool(self.config.passphrase)

        self._post_ui(
            self._create_outgoing_card,
            tid,
            session.sender_name,
            text,
            len(chunks),
            encrypted,
            "Sending…",
        )

        attempt = 1
        delivered = False
        try:
            while not self._rx_stop_event.is_set():
                dur = len(waveform) / self.profile.sample_rate
                self._post_ui(
                    self._update_outgoing_card_status,
                    tid,
                    f"Sending (attempt {attempt}/{self.config.max_retries + 1}, {dur:.1f}s)…",
                )
                self._transmit_waveform(waveform)
                self._post_ui(
                    self._update_outgoing_card_status,
                    tid,
                    "Waiting ACK…",
                )
                if ev_ack.wait(timeout=ack_timeout) or session.is_delivered(tid):
                    delivered = True
                    break
                retry_wave = session.build_retry_waveform(tid)
                if retry_wave is None:
                    break
                attempt += 1
                lo, hi = self.config.retry_backoff_range
                backoff = random.uniform(lo, hi) if hi > 0 else 0.0
                self._post_ui(
                    self._update_outgoing_card_status,
                    tid,
                    f"Retrying ({attempt}/{self.config.max_retries + 1})…",
                )
                if backoff > 0:
                    time.sleep(backoff)
                waveform = retry_wave
        except Exception as exc:
            self._post_ui(self._append_error, f"Transmit failed: {exc}")
            self._post_ui(self._update_outgoing_card_status, tid, "✗ TX Error")
            return
        finally:
            self._ack_events.pop(tid, None)

        final_status = "✓ Delivered" if delivered else "✗ Unconfirmed"
        self._post_ui(self._update_outgoing_card_status, tid, final_status)

    def _send_simplex_text_worker(self, text: str) -> None:
        try:
            if self.profile.phy == "ofdm":
                manifest, frames = encode_v4_bytes_transfer(
                    text.encode("utf-8"),
                    self.profile,
                    payload_type=PAYLOAD_TEXT,
                    passphrase=self.config.passphrase or None,
                )
                waves = [
                    w
                    for _, w in iter_modulate_v4(
                        list(enumerate(frames)),
                        self.profile,
                        amplitude=self.config.amplitude,
                    )
                ]
                waveform = np.concatenate(waves) if waves else np.empty(0, dtype=np.float32)
                n_chunks = manifest.total_chunks
                tid = manifest.transfer_id
            else:
                chunks = encode_text_transfer(
                    text, self.profile, passphrase=self.config.passphrase or None
                )
                waveform = modulate_transfer(
                    chunks, self.profile, amplitude=self.config.amplitude, repeat=1
                )
                n_chunks = len(chunks)
                tid = random.randint(0x10000, 0xFFFFF)
        except Exception as exc:
            self._post_ui(self._append_error, f"Encode failed: {exc}")
            return

        self._post_ui(
            self._create_outgoing_card,
            tid,
            "You",
            text,
            n_chunks,
            bool(self.config.passphrase),
            "Broadcasting…",
        )
        try:
            self._transmit_waveform(waveform)
        except Exception as exc:
            self._post_ui(self._append_error, f"Transmit failed: {exc}")
            self._post_ui(self._update_outgoing_card_status, tid, "✗ TX Error")
            return
        self._post_ui(self._update_outgoing_card_status, tid, "✓ Broadcast")

    def _send_file_worker(self, path_str: str) -> None:
        file_path = Path(path_str).expanduser()
        if self.profile.phy == "ofdm":
            try:
                manifest, _, cipher = prepare_v4_file_transfer(
                    file_path,
                    self.profile,
                    passphrase=self.config.passphrase or None,
                    binary=True,
                    max_bytes=self.profile.max_transfer_bytes,
                )
            except (FileNotFoundError, ValueError, FramingError, OSError) as exc:
                self._post_ui(self._append_error, f"File send failed: {exc}")
                return

            tid = manifest.transfer_id
            size_bytes = manifest.file_size
            total_chunks = manifest.total_chunks
            label = f"[File: {file_path.name} ({_format_size(size_bytes)}, tid={tid:08X})]"
            self._post_ui(
                self._create_outgoing_card,
                tid,
                self.config.resolved_sender_name(),
                label,
                total_chunks,
                bool(self.config.passphrase),
                "Streaming file…",
            )
            self._tx_cancel_event.clear()
            t0 = time.monotonic()
            sent_chunks = 0

            def _on_tx_chunk(c_idx: int, _nsamp: int) -> None:
                nonlocal sent_chunks
                if c_idx < 0:
                    return
                sent_chunks += 1
                elapsed = max(1e-3, time.monotonic() - t0)
                bytes_done = min(size_bytes, sent_chunks * manifest.raw_chunk_size)
                rate = bytes_done / elapsed
                eta = max(0.0, (size_bytes - bytes_done) / rate) if rate > 0 else None
                pct = (sent_chunks / max(1, total_chunks)) * 100.0
                self._post_ui(
                    self._update_tx_telemetry,
                    f"TX {sent_chunks}/{total_chunks} ({rate / 1024:.1f} KB/s | ETA {_format_eta(eta)} | {tid:08X})",
                    pct,
                )

            wave_iter = iter_modulate_v4(
                iter_encode_v4_file(
                    file_path,
                    self.profile,
                    manifest=manifest,
                    cipher=cipher,
                    include_manifest=True,
                ),
                self.profile,
                amplitude=self.config.amplitude,
            )
            cancelled = False
            try:
                with self._tx_lock:
                    self._tx_mute.set()
                    self._post_ui(self._set_modem_state, "TX")
                    try:
                        if isinstance(self.audio_backend, DefaultAudioBackend):
                            play_audio_stream(
                                wave_iter,
                                self.profile.sample_rate,
                                device=self.config.output_device,
                                on_chunk_played=_on_tx_chunk,
                                stop_event=self._tx_cancel_event,
                            )
                        else:
                            for c_idx, chunk_wave in wave_iter:
                                if self._tx_cancel_event.is_set():
                                    break
                                self.audio_backend.play(
                                    chunk_wave,
                                    self.profile.sample_rate,
                                    device=self.config.output_device,
                                )
                                _on_tx_chunk(c_idx, len(chunk_wave))
                        cancelled = self._tx_cancel_event.is_set()
                        if not cancelled and self.config.tx_cooldown_s > 0:
                            self._post_ui(self._set_modem_state, "COOLDOWN")
                            time.sleep(self.config.tx_cooldown_s)
                    finally:
                        self._tx_mute.clear()
                        self._post_ui(
                            self._set_modem_state,
                            "LISTENING" if self._listening else "STOPPED",
                        )
            except Exception as exc:
                self._post_ui(self._append_error, f"File transmit failed: {exc}")
                self._post_ui(self._update_outgoing_card_status, tid, "✗ TX Error")
                return

            status = "✗ Cancelled" if cancelled else "✓ File Sent"
            self._post_ui(self._update_outgoing_card_status, tid, status)
            return

        try:
            chunks = encode_file_transfer(
                file_path,
                self.profile,
                passphrase=self.config.passphrase or None,
                max_bytes=self.profile.max_transfer_bytes,
            )
            waveform = modulate_transfer(
                chunks, self.profile, amplitude=self.config.amplitude, repeat=1
            )
            size_bytes = file_path.stat().st_size
        except (FileNotFoundError, ValueError, FramingError, OSError) as exc:
            self._post_ui(self._append_error, f"File send failed: {exc}")
            return

        tid = random.randint(0x10000, 0xFFFFF)
        label = f"[File: {file_path.name} ({size_bytes} bytes)]"
        self._post_ui(
            self._create_outgoing_card,
            tid,
            self.config.resolved_sender_name(),
            label,
            len(chunks),
            bool(self.config.passphrase),
            "Sending file…",
        )
        try:
            self._transmit_waveform(waveform)
        except Exception as exc:
            self._post_ui(self._append_error, f"File transmit failed: {exc}")
            self._post_ui(self._update_outgoing_card_status, tid, "✗ TX Error")
            return
        self._post_ui(self._update_outgoing_card_status, tid, "✓ File Sent")

    # ------------------------------------------------------------------
    # UI Updaters (Main Event Loop)
    # ------------------------------------------------------------------

    def _set_modem_state(self, state: str) -> None:
        self.modem_state = state
        badge = self.query_one("#state-badge", Static)
        badge.update(state)
        badge.remove_class("state-listening", "state-rx", "state-tx", "state-stopped")
        if state == "LISTENING":
            badge.add_class("state-listening")
        elif state in ("SYNC", "HEADER", "BODY"):
            badge.add_class("state-rx")
        elif state in ("TX", "COOLDOWN"):
            badge.add_class("state-tx")
        else:
            badge.add_class("state-stopped")

    def _update_listen_button(self) -> None:
        btn = self.query_one("#listen-toggle-btn", Button)
        if self._listening:
            btn.label = "Stop Listening"
            btn.variant = "warning"
        else:
            btn.label = "Start Listening"
            btn.variant = "success"

    def _update_telemetry_level(self, dbfs: float, rx_state: str) -> None:
        cur, floor, _ = self.noise_tracker.update(dbfs)
        self.query_one("#level-label", Static).update(f"Mic: {cur:5.1f} dBFS")
        self.query_one("#level-bar", ProgressBar).update(
            progress=self.noise_tracker.dbfs_to_percent(cur)
        )
        snr_str = (
            f"{self.last_sync_snr_db:.1f} dB"
            if self.last_sync_snr_db is not None
            else "-- dB"
        )
        self.query_one("#snr-label", Static).update(
            f"Floor: {floor:5.1f} dB | Sync SNR: {snr_str}"
        )
        if self._listening and not self._tx_mute.is_set():
            mapped = {
                "LISTENING": "LISTENING",
                "HEADER_WAIT": "HEADER",
                "BODY_WAIT": "BODY",
            }.get(rx_state, "LISTENING")
            if mapped != self.modem_state:
                self._set_modem_state(mapped)

    def _update_sync_snr(self, snr_db: float) -> None:
        self.last_sync_snr_db = snr_db
        floor = self.noise_tracker.noise_floor_dbfs
        self.query_one("#snr-label", Static).update(
            f"Floor: {floor:5.1f} dB | Sync SNR: {snr_db:.1f} dB"
        )

    def _update_tx_telemetry(self, label: str, pct: float) -> None:
        self.query_one("#chunk-label", Static).update(label)
        self.query_one("#chunk-bar", ProgressBar).update(progress=pct)

    def _on_chunk_progress(
        self,
        progress: ChunkProgress,
        sync: SyncResult | None,
    ) -> None:
        if sync is not None:
            self._update_sync_snr(sync.snr_db)
        pct = (progress.received_count / max(1, progress.total_chunks)) * 100.0
        tid_str = (
            f"0x{progress.transfer_id:08X}"
            if self.profile.phy == "ofdm"
            else f"0x{progress.transfer_id:04X}"
        )
        if progress.throughput_bps > 0:
            rate_eta = (
                f" | {progress.throughput_bps / 1024:.1f} KB/s | "
                f"ETA {_format_eta(progress.eta_seconds)}"
            )
        else:
            rate_eta = ""
        self.query_one("#chunk-label", Static).update(
            f"Chunks: {progress.received_count}/{progress.total_chunks} ({tid_str}){rate_eta}"
        )
        self.query_one("#chunk-bar", ProgressBar).update(progress=pct)
        dup = " [dup]" if progress.duplicate else ""
        res = " [resumed]" if progress.resumed else ""
        self._append_system(
            f"Chunk {progress.received_count}/{progress.total_chunks} "
            f"(idx={progress.chunk_index}, FEC={progress.body_errors_corrected} B){rate_eta}{res}{dup}",
            verbose=True,
        )

    def _on_incoming_message(
        self,
        msg: DecodedMessage,
        sync: SyncResult,
        sender: str,
        saved_rel: str | None,
    ) -> None:
        self._update_sync_snr(sync.snr_db)
        self.query_one("#chunk-label", Static).update("Chunks: complete")
        self.query_one("#chunk-bar", ProgressBar).update(progress=100.0)

        fec_total = msg.header_errors_corrected + msg.body_errors_corrected
        badges = [
            f"[cyan]SNR {sync.snr_db:.1f} dB[/]",
            f"[magenta]FEC {fec_total} B[/]",
        ]
        if msg.encrypted:
            badges.append("[green]🔒 AES[/]")
        if msg.total_chunks > 1:
            badges.append(f"[yellow]{msg.total_chunks} chunks[/]")

        ts = _format_utc_hhmmss()
        header = f"[bold green]{escape(sender)}[/] [dim]{ts}[/]  " + " ".join(badges)
        body = escape(msg.text)
        extra = f"\n[dim]Saved -> {escape(saved_rel)}[/]" if saved_rel else ""
        self._mount_card(MessageCard(f"{header}\n{body}{extra}", classes="msg-incoming"))

    def _append_stored_record(self, rec: StoredMessage) -> None:
        fec_total = rec.header_errors_corrected + rec.body_errors_corrected
        badges = [
            f"[dim]{escape(rec.profile)}[/]",
            f"[cyan]SNR {rec.snr_db:.1f} dB[/]",
            f"[magenta]FEC {fec_total} B[/]",
        ]
        if rec.encrypted:
            badges.append("[green]🔒 AES[/]")
        if rec.total_chunks > 1:
            badges.append(f"[yellow]{rec.total_chunks} chunks[/]")

        who = rec.sender or "Inbox"
        ts = _format_utc_hhmmss(rec.timestamp_utc)
        header = f"[bold]{escape(who)}[/] [dim]{ts} (saved)[/]  " + " ".join(badges)
        body = escape(rec.text)
        extra = f"\n[dim]File: {escape(rec.saved_file)}[/]" if rec.saved_file else ""
        self._mount_card(MessageCard(f"{header}\n{body}{extra}", classes="msg-history"))

    def _format_outgoing_markup(
        self,
        sender: str,
        text: str,
        chunks: int,
        encrypted: bool,
        status: str,
    ) -> str:
        badges = []
        if encrypted:
            badges.append("[green]🔒 AES[/]")
        if chunks > 1:
            badges.append(f"[yellow]{chunks} chunks[/]")
        status_color = "green" if status.startswith("✓") else (
            "red" if status.startswith("✗") else "yellow"
        )
        badges.append(f"[{status_color}]{escape(status)}[/]")
        ts = _format_utc_hhmmss()
        header = f"[bold cyan]{escape(sender)} (you)[/] [dim]{ts}[/]  " + " ".join(badges)
        return f"{header}\n{escape(text)}"

    def _create_outgoing_card(
        self,
        tid: int,
        sender: str,
        text: str,
        chunks: int,
        encrypted: bool,
        status: str,
    ) -> None:
        markup = self._format_outgoing_markup(sender, text, chunks, encrypted, status)
        card = MessageCard(markup, classes="msg-outgoing")
        self._outgoing_cards[tid] = (card, sender, text, chunks, encrypted)
        self._mount_card(card)

    def _update_outgoing_card_status(self, tid: int, status: str) -> None:
        entry = self._outgoing_cards.get(tid)
        if entry is None:
            return
        card, sender, text, chunks, encrypted = entry
        card.update(self._format_outgoing_markup(sender, text, chunks, encrypted, status))

    def _append_system(self, message: str, verbose: bool = True) -> None:
        ts = _format_utc_hhmmss()
        cls = "msg-system verbose-event" if verbose else "msg-system"
        self._mount_card(
            MessageCard(f"[dim][{ts}] • {escape(message)}[/]", classes=cls)
        )

    def _append_error(self, message: str) -> None:
        ts = _format_utc_hhmmss()
        self._mount_card(
            MessageCard(f"[bold red][{ts}] ⚠ {escape(message)}[/]", classes="msg-error")
        )

    def _mount_card(self, card: MessageCard) -> None:
        feed = self.query_one("#message-feed", VerticalScroll)
        feed.mount(card)
        feed.scroll_end(animate=False)

    # ------------------------------------------------------------------
    # Actions & Widget Event Handlers
    # ------------------------------------------------------------------

    def action_toggle_sidebar(self) -> None:
        sidebar = self.query_one("#sidebar", Vertical)
        sidebar.toggle_class("collapsed")

    def action_toggle_verbose(self) -> None:
        self.verbose_events = not self.verbose_events
        feed = self.query_one("#message-feed", VerticalScroll)
        feed.set_class(not self.verbose_events, "hide-verbose")

    def action_toggle_listening(self) -> None:
        if self._listening:
            self.stop_listening()
        else:
            self.start_listening()

    def action_cancel_tx(self) -> None:
        self._tx_cancel_event.set()
        self._append_system("Requested cancellation of active transmission.", verbose=False)

    def action_open_file_modal(self) -> None:
        def _on_result(path_str: str | None) -> None:
            if path_str:
                self.send_file_path(path_str)

        self.push_screen(SendFileModal(profile=self.profile), _on_result)

    def _show_transfers(self) -> None:
        cp_store = CheckpointStore.for_save_dir(self.config.save_dir)
        try:
            items = cp_store.list_transfers()
            if not items:
                self._append_system("No incomplete resumable transfers.", verbose=False)
                return
            for t in items:
                spec = cp_store.missing_chunks_spec(t.transfer_id)
                self._append_system(
                    f"Checkpoint 0x{t.transfer_id:08X}: {t.filename or '(no manifest)'} "
                    f"{t.received_chunks}/{t.total_chunks} ({t.percent_complete:.1f}%) "
                    f"missing=[{spec}]",
                    verbose=False,
                )
        finally:
            cp_store.close()

    def _handle_compose_submit(self) -> None:
        inp = self.query_one("#compose-input", Input)
        raw = inp.value.strip()
        inp.value = ""
        if not raw:
            return
        if raw in ("/quit", "/exit"):
            self.exit()
            return
        if raw == "/cancel":
            self.action_cancel_tx()
            return
        if raw == "/transfers":
            self._show_transfers()
            return
        if raw == "/clear":
            feed = self.query_one("#message-feed", VerticalScroll)
            feed.remove_children()
            self._outgoing_cards.clear()
            return
        if raw.startswith("/file "):
            path_arg = raw[6:].strip()
            if path_arg:
                self.send_file_path(path_arg)
            else:
                self.action_open_file_modal()
            return
        if raw == "/file":
            self.action_open_file_modal()
            return

        self.send_text_message(raw)

    def on_input_submitted(self, event: Input.Submitted) -> None:
        if event.input.id == "compose-input":
            self._handle_compose_submit()
        elif event.input.id in ("nickname-input", "passphrase-input"):
            self._apply_identity_and_key()

    def on_button_pressed(self, event: Button.Pressed) -> None:
        btn_id = event.button.id
        if btn_id == "send-btn":
            self._handle_compose_submit()
        elif btn_id == "send-file-btn":
            self.action_open_file_modal()
        elif btn_id == "apply-btn":
            self._apply_identity_and_key()
        elif btn_id == "listen-toggle-btn":
            self.action_toggle_listening()

    def _apply_identity_and_key(self) -> None:
        nick = self.query_one("#nickname-input", Input).value.strip()
        pw = self.query_one("#passphrase-input", Input).value
        self.config.sender_name = nick or None
        self.config.passphrase = pw if pw else None
        enc = "encrypted" if self.config.passphrase else "plaintext"
        self._restart_pipeline(f"name={self.config.resolved_sender_name()}, {enc}")

    def on_select_changed(self, event: Select.Changed) -> None:
        if self._suppress_select_events or event.value is Select.BLANK:
            return
        val = str(event.value)
        sel_id = event.select.id
        if sel_id == "profile-select" and val != self.config.profile_name:
            self.config.profile_name = val
            self._restart_pipeline(f"profile={val}")
        elif sel_id == "mode-select" and val != self.config.mode:
            self.config.mode = "chat" if val == "chat" else "simplex"
            self._restart_pipeline(f"mode={self.config.mode}")
        elif sel_id == "input-device-select":
            new_dev: int | str | None = None if val == "__default__" else int(val)
            if new_dev != self.config.input_device:
                self.config.input_device = new_dev
                self._restart_pipeline(f"input_device={val}")
        elif sel_id == "output-device-select":
            new_out: int | str | None = None if val == "__default__" else int(val)
            if new_out != self.config.output_device:
                self.config.output_device = new_out
                self._append_system(f"Output device set to {val}", verbose=False)


def run_tui(config: TuiConfig) -> None:
    """Launch the interactive Acoustic Modem Textual TUI."""
    app = AcousticModemApp(config=config)
    app.run()
