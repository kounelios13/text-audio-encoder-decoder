"""Half-duplex interactive two-way chat state machine with ACK/NACK ARQ."""

from dataclasses import dataclass
import socket
import time
from typing import Literal

import numpy as np

from .audio_io import ReceiverEvent, StreamingReceiver
from .dsp import SyncResult, modulate_frame, modulate_transfer
from .framing import (
    PAYLOAD_CHAT,
    ChunkProgress,
    DecodedMessage,
    encode_ack_frame,
    encode_chat_transfer,
    encode_nack_frame,
)
from .framing_v4 import (
    encode_v4_ack,
    encode_v4_bytes_transfer,
    encode_v4_nack_bitmap,
)
from .profiles import AudioProfile

ChatEventKind = Literal[
    "incoming",
    "ack",
    "nack",
    "chunk",
    "status",
    "tx_audio",
    "error",
]


@dataclass(frozen=True)
class ChatEvent:
    """Event produced by ChatSession for CLI, Web App, or TUI consumers."""

    kind: ChatEventKind
    transfer_id: int | None = None
    sender: str | None = None
    text: str | None = None
    status: str | None = None
    attempt: int = 0
    message: DecodedMessage | None = None
    sync: SyncResult | None = None
    chunk: ChunkProgress | None = None
    missing_chunks: tuple[int, ...] = ()
    waveform: np.ndarray | None = None
    tx_reason: str | None = None
    error: str | None = None


@dataclass
class _PendingOutgoing:
    transfer_id: int
    text: str
    chunks: list[bytes]
    data_chunks: list[bytes]
    manifest_frame: bytes | None = None
    attempt: int = 1
    delivered: bool = False


class ChatSession:
    """Hardware-independent half-duplex chat & Stop-and-Wait ARQ engine."""

    def __init__(
        self,
        profile: AudioProfile,
        sender_name: str | None = None,
        passphrase: str | None = None,
        amplitude: float = 0.8,
        max_retries: int = 2,
        sync_threshold: float = 0.16,
    ) -> None:
        self.profile = profile
        self.sender_name = (sender_name or socket.gethostname()).strip()[:64]
        self.passphrase = passphrase
        self.amplitude = amplitude
        self.max_retries = max(0, max_retries)
        self.receiver = StreamingReceiver(
            profile=profile,
            passphrase=passphrase,
            sync_threshold=sync_threshold,
        )
        self._own_transfer_ids: set[int] = set()
        self._pending: dict[int, _PendingOutgoing] = {}
        self._incomplete_last_seen: dict[int, float] = {}

    @property
    def is_channel_busy(self) -> bool:
        """True while the receiver is actively demodulating an incoming frame."""
        return self.receiver.state != "LISTENING"

    @property
    def last_rms_dbfs(self) -> float:
        return self.receiver.last_rms_dbfs

    def prepare_send(
        self,
        text: str,
        transfer_id: int | None = None,
    ) -> tuple[int, list[bytes], np.ndarray]:
        """Encode and modulate an outgoing chat message, registering it for ARQ."""
        if self.profile.protocol_version == 4:
            manifest, chunks = encode_v4_bytes_transfer(
                text.encode("utf-8"),
                self.profile,
                payload_type=PAYLOAD_CHAT,
                filename=self.sender_name,
                passphrase=self.passphrase,
                transfer_id=transfer_id,
            )
            tid = manifest.transfer_id
            manifest_frame: bytes | None = chunks[0]
            data_chunks = [c for c in chunks if c != manifest_frame]
        else:
            tid, chunks = encode_chat_transfer(
                text=text,
                sender=self.sender_name,
                profile=self.profile,
                passphrase=self.passphrase,
                transfer_id=transfer_id,
            )
            manifest_frame = None
            data_chunks = chunks

        self._own_transfer_ids.add(tid)
        self._pending[tid] = _PendingOutgoing(
            transfer_id=tid,
            text=text,
            chunks=chunks,
            data_chunks=data_chunks,
            manifest_frame=manifest_frame,
            attempt=1,
        )
        waveform = modulate_transfer(
            chunks, self.profile, amplitude=self.amplitude, repeat=1
        )
        return tid, chunks, waveform

    def build_retry_waveform(
        self,
        transfer_id: int,
        missing_chunks: list[int] | None = None,
    ) -> np.ndarray | None:
        """Build a full or selective retry waveform for a pending transfer."""
        pending = self._pending.get(transfer_id)
        if pending is None or pending.delivered:
            return None
        if pending.attempt > self.max_retries:
            return None

        pending.attempt += 1
        if missing_chunks:
            selected_data = [
                pending.data_chunks[idx]
                for idx in sorted(set(missing_chunks))
                if 0 <= idx < len(pending.data_chunks)
            ]
            if not selected_data:
                selected = pending.chunks
            elif pending.manifest_frame is not None:
                selected = [pending.manifest_frame, *selected_data]
            else:
                selected = selected_data
        else:
            selected = pending.chunks

        return modulate_transfer(
            selected, self.profile, amplitude=self.amplitude, repeat=1
        )

    def build_ack_waveform(self, transfer_id: int) -> np.ndarray:
        """Build a compact header-only audio ACK waveform."""
        frame = (
            encode_v4_ack(transfer_id, final=True)
            if self.profile.protocol_version == 4
            else encode_ack_frame(transfer_id)
        )
        return modulate_frame(
            frame,
            self.profile,
            amplitude=self.amplitude,
        )

    def build_nack_waveform(
        self, transfer_id: int, missing_chunks: list[int]
    ) -> np.ndarray:
        """Build a selective NACK waveform requesting specific missing chunks."""
        if self.profile.protocol_version == 4:
            window_start = min(missing_chunks) if missing_chunks else 0
            window_end = max(missing_chunks) + 1 if missing_chunks else 1
            window_len = max(1, window_end - window_start)
            frame = encode_v4_nack_bitmap(
                transfer_id,
                window_start,
                window_len,
                missing_chunks,
                self.profile,
            )
        else:
            frame = encode_nack_frame(transfer_id, missing_chunks, self.profile)
        return modulate_frame(
            frame,
            self.profile,
            amplitude=self.amplitude,
        )

    def is_delivered(self, transfer_id: int) -> bool:
        pending = self._pending.get(transfer_id)
        return bool(pending and pending.delivered)

    def mark_unconfirmed(self, transfer_id: int) -> ChatEvent:
        pending = self._pending.get(transfer_id)
        attempt = pending.attempt if pending else 1
        return ChatEvent(
            kind="status",
            transfer_id=transfer_id,
            status="unconfirmed",
            attempt=attempt,
        )

    def _handle_receiver_events(self, rx_events: list[ReceiverEvent]) -> list[ChatEvent]:
        out: list[ChatEvent] = []
        now = time.monotonic()

        for ev in rx_events:
            if ev.kind == "ack" and ev.header is not None:
                tid = ev.header.transfer_id
                pending = self._pending.get(tid)
                if pending is not None and not pending.delivered:
                    pending.delivered = True
                    out.append(
                        ChatEvent(
                            kind="ack",
                            transfer_id=tid,
                            status="delivered",
                            attempt=pending.attempt,
                            sync=ev.sync,
                        )
                    )

            elif ev.kind == "nack" and ev.header is not None:
                tid = ev.header.transfer_id
                pending = self._pending.get(tid)
                if pending is not None and not pending.delivered:
                    out.append(
                        ChatEvent(
                            kind="nack",
                            transfer_id=tid,
                            missing_chunks=ev.missing_chunks,
                            attempt=pending.attempt,
                            sync=ev.sync,
                        )
                    )
                    retry_wave = self.build_retry_waveform(
                        tid, list(ev.missing_chunks)
                    )
                    if retry_wave is not None:
                        out.append(
                            ChatEvent(
                                kind="tx_audio",
                                transfer_id=tid,
                                waveform=retry_wave,
                                tx_reason="nack_retry",
                                attempt=pending.attempt,
                                missing_chunks=ev.missing_chunks,
                            )
                        )

            elif ev.kind == "chunk" and ev.chunk is not None:
                tid = ev.chunk.transfer_id
                if tid in self._own_transfer_ids:
                    continue
                if ev.chunk.received_count < ev.chunk.total_chunks:
                    self._incomplete_last_seen[tid] = now
                else:
                    self._incomplete_last_seen.pop(tid, None)
                out.append(
                    ChatEvent(
                        kind="chunk",
                        transfer_id=tid,
                        chunk=ev.chunk,
                        sync=ev.sync,
                    )
                )

            elif ev.kind == "message" and ev.message is not None and ev.header is not None:
                tid = ev.header.transfer_id
                self._incomplete_last_seen.pop(tid, None)
                # Ignore leaked self-echoes of our own outgoing transmissions
                if tid in self._own_transfer_ids:
                    continue

                out.append(
                    ChatEvent(
                        kind="incoming",
                        transfer_id=tid,
                        sender=ev.message.sender or "Peer",
                        text=ev.message.text,
                        message=ev.message,
                        sync=ev.sync,
                    )
                )
                # Schedule automatic audio ACK back to sender
                out.append(
                    ChatEvent(
                        kind="tx_audio",
                        transfer_id=tid,
                        waveform=self.build_ack_waveform(tid),
                        tx_reason="ack",
                    )
                )

            elif ev.kind == "error":
                out.append(ChatEvent(kind="error", error=ev.error))

        return out

    def feed_audio(self, chunk: np.ndarray) -> list[ChatEvent]:
        """Feed incoming raw float32 audio samples into the chat receiver."""
        return self._handle_receiver_events(self.receiver.feed(chunk))

    def flush(self) -> list[ChatEvent]:
        """Flush any buffered audio at end of stream (useful in tests)."""
        return self._handle_receiver_events(self.receiver.flush())

    def check_stalled_transfers(self, stall_timeout_s: float = 6.0) -> list[ChatEvent]:
        """Emit NACK `tx_audio` events for incomplete transfers stalled > timeout."""
        now = time.monotonic()
        out: list[ChatEvent] = []
        for tid, last_ts in list(self._incomplete_last_seen.items()):
            if now - last_ts < stall_timeout_s:
                continue
            missing = (
                self.receiver._checkpoints.missing_chunks(tid)
                if self.profile.protocol_version == 4 and self.receiver._checkpoints is not None
                else self.receiver._assembler.missing_chunks(tid)
            )
            if not missing:
                self._incomplete_last_seen.pop(tid, None)
                continue
            self._incomplete_last_seen[tid] = now
            out.append(
                ChatEvent(
                    kind="tx_audio",
                    transfer_id=tid,
                    waveform=self.build_nack_waveform(tid, missing),
                    tx_reason="nack",
                    missing_chunks=tuple(missing),
                )
            )
        return out
