"""Hardware-independent Superframe Windowed ARQ engine for Protocol v4 transfers."""

from __future__ import annotations

from collections import OrderedDict
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import numpy as np

from .audio_io import ReceiverEvent, StreamingReceiver, iter_modulate_v4
from .checkpoints import CheckpointStore
from .dsp import SyncResult, modulate_frame
from .framing import ChunkProgress, DecodedMessage
from .framing_v4 import (
    PacketHeaderV4,
    TransferManifest,
    encode_v4_ack,
    encode_v4_burst_end,
    encode_v4_nack_bitmap,
    iter_encode_v4_file,
    prepare_v4_file_transfer,
)
from .profiles import AudioProfile

ArqEventKind = Literal[
    "manifest",
    "chunk",
    "complete",
    "window_ack",
    "window_nack",
    "tx_audio",
    "error",
]


@dataclass(frozen=True)
class ArqEvent:
    """Event emitted by `FileTransferResponder` or `FileTransferSender`."""

    kind: ArqEventKind
    transfer_id: int | None = None
    window_start: int = 0
    is_final: bool = False
    missing_chunks: tuple[int, ...] = ()
    waveform: np.ndarray | None = None
    tx_reason: str | None = None
    manifest: TransferManifest | None = None
    chunk: ChunkProgress | None = None
    message: DecodedMessage | None = None
    sync: SyncResult | None = None
    error: str | None = None


@dataclass(frozen=True)
class ArqTransferResult:
    """Summary returned when a windowed ARQ send completes."""

    delivered: bool
    transfer_id: int
    total_chunks: int
    file_size: int
    retransmitted_chunks: int
    windows_acked: int
    final_ack_received: bool


class FileTransferResponder:
    """Receiver-side Protocol v4 Superframe ARQ responder.

    Wraps `StreamingReceiver` + `CheckpointStore` and emits `tx_audio` ACK or
    windowed `PKT_NACK_BITMAP` reply waveforms whenever a `PKT_BURST_END` arrives.
    """

    def __init__(
        self,
        profile: AudioProfile,
        *,
        passphrase: str | None = None,
        checkpoint_store: CheckpointStore | None = None,
        output_files_dir: str | Path | None = None,
        amplitude: float = 0.8,
        sync_threshold: float = 0.16,
        window_size: int | None = None,
    ) -> None:
        if profile.phy != "ofdm" or profile.ofdm is None:
            raise ValueError(
                f"FileTransferResponder requires an OFDM profile, got '{profile.name}'"
            )
        self.profile = profile
        self.amplitude = amplitude
        self.window_size = window_size or profile.ofdm.superframe_chunks
        self.receiver = StreamingReceiver(
            profile=profile,
            passphrase=passphrase,
            sync_threshold=sync_threshold,
            checkpoint_store=checkpoint_store,
            output_files_dir=output_files_dir,
        )
        self._completed: OrderedDict[int, int] = OrderedDict()  # tid -> total_chunks

    def _build_ack_wave(
        self, tid: int, window_start: int, total_chunks: int, *, final: bool
    ) -> np.ndarray:
        frame = encode_v4_ack(
            tid, window_start=window_start, total_chunks=total_chunks, final=final
        )
        return modulate_frame(frame, self.profile, amplitude=self.amplitude)

    def _build_nack_wave(
        self,
        tid: int,
        window_start: int,
        window_len: int,
        missing: list[int],
        total_chunks: int,
    ) -> np.ndarray:
        frame = encode_v4_nack_bitmap(
            tid,
            window_start=window_start,
            window_len=window_len,
            missing_chunks=missing,
            profile=self.profile,
            total_chunks=total_chunks,
        )
        return modulate_frame(frame, self.profile, amplitude=self.amplitude)

    def _handle_events(self, rx_events: list[ReceiverEvent]) -> list[ArqEvent]:
        out: list[ArqEvent] = []
        cp_store = self.receiver.checkpoint_store
        assert cp_store is not None

        for ev in rx_events:
            if ev.kind == "manifest" and ev.manifest is not None:
                out.append(
                    ArqEvent(
                        kind="manifest",
                        transfer_id=ev.manifest.transfer_id,
                        manifest=ev.manifest,
                        sync=ev.sync,
                    )
                )
            elif ev.kind == "chunk" and ev.chunk is not None:
                out.append(
                    ArqEvent(
                        kind="chunk",
                        transfer_id=ev.chunk.transfer_id,
                        chunk=ev.chunk,
                        sync=ev.sync,
                    )
                )
            elif ev.kind == "message" and ev.message is not None:
                tid = ev.header.transfer_id if ev.header is not None else None
                if tid is not None:
                    self._completed[tid] = ev.message.total_chunks
                    while len(self._completed) > 64:
                        self._completed.popitem(last=False)
                out.append(
                    ArqEvent(
                        kind="complete",
                        transfer_id=tid,
                        message=ev.message,
                        sync=ev.sync,
                        chunk=ev.chunk,
                    )
                )
            elif ev.kind == "burst_end" and isinstance(ev.header, PacketHeaderV4):
                hdr = ev.header
                tid = hdr.transfer_id
                w_start = hdr.seq_index
                total = hdr.total_chunks

                # Already verified & finalized -> send FINAL ACK immediately
                if tid in self._completed:
                    out.append(
                        ArqEvent(
                            kind="tx_audio",
                            transfer_id=tid,
                            window_start=w_start,
                            is_final=True,
                            waveform=self._build_ack_wave(
                                tid, w_start, self._completed[tid], final=True
                            ),
                            tx_reason="ack_final",
                        )
                    )
                    continue

                cp = cp_store.get_transfer(tid)
                if hdr.is_final:
                    if cp is None or not cp.manifest_received:
                        # Manifest never arrived; request chunk 0 window so sender resends manifest
                        w_len = max(1, min(self.window_size, total or self.window_size))
                        missing = list(range(0, w_len))
                        out.append(
                            ArqEvent(
                                kind="tx_audio",
                                transfer_id=tid,
                                window_start=0,
                                missing_chunks=tuple(missing),
                                waveform=self._build_nack_wave(
                                    tid, 0, w_len, missing, total
                                ),
                                tx_reason="nack_bitmap",
                            )
                        )
                        continue
                    missing_all = cp_store.missing_chunks(tid)
                    if not missing_all:
                        out.append(
                            ArqEvent(
                                kind="tx_audio",
                                transfer_id=tid,
                                window_start=0,
                                is_final=True,
                                waveform=self._build_ack_wave(tid, 0, total, final=True),
                                tx_reason="ack_final",
                            )
                        )
                    else:
                        first_m = missing_all[0]
                        n_start = (first_m // self.window_size) * self.window_size
                        n_end = min(cp.total_chunks, n_start + self.window_size)
                        w_miss = [m for m in missing_all if n_start <= m < n_end]
                        out.append(
                            ArqEvent(
                                kind="tx_audio",
                                transfer_id=tid,
                                window_start=n_start,
                                missing_chunks=tuple(w_miss),
                                waveform=self._build_nack_wave(
                                    tid, n_start, n_end - n_start, w_miss, cp.total_chunks
                                ),
                                tx_reason="nack_bitmap",
                            )
                        )
                else:
                    # Regular superframe window check
                    w_end = min(total, w_start + self.window_size) if total > 0 else w_start + self.window_size
                    w_len = max(1, w_end - w_start)
                    if cp is None:
                        missing = list(range(w_start, w_end))
                    else:
                        missing = cp_store.missing_in_range(tid, w_start, w_end)
                    if not missing and (cp is not None and cp.manifest_received):
                        out.append(
                            ArqEvent(
                                kind="tx_audio",
                                transfer_id=tid,
                                window_start=w_start,
                                is_final=False,
                                waveform=self._build_ack_wave(
                                    tid, w_start, total, final=False
                                ),
                                tx_reason="ack_window",
                            )
                        )
                    else:
                        if not missing:
                            # Manifest missing; ask for first chunk in window to trigger manifest resend
                            missing = [w_start]
                        out.append(
                            ArqEvent(
                                kind="tx_audio",
                                transfer_id=tid,
                                window_start=w_start,
                                missing_chunks=tuple(missing),
                                waveform=self._build_nack_wave(
                                    tid, w_start, w_len, missing, total
                                ),
                                tx_reason="nack_bitmap",
                            )
                        )
            elif ev.kind == "error":
                out.append(ArqEvent(kind="error", error=ev.error))

        return out

    def feed_audio(self, chunk: np.ndarray) -> list[ArqEvent]:
        return self._handle_events(self.receiver.feed(chunk))

    def flush(self) -> list[ArqEvent]:
        return self._handle_events(self.receiver.flush())


class FileTransferSession:
    """Sender-side Superframe Windowed ARQ state machine for Protocol v4 file transfers."""

    def __init__(
        self,
        file_path: str | Path,
        profile: AudioProfile,
        *,
        passphrase: str | None = None,
        amplitude: float = 0.8,
        window_size: int | None = None,
        max_window_retries: int = 4,
        sync_threshold: float = 0.16,
        binary: bool | None = None,
        max_bytes: int | None = None,
        transfer_id: int | None = None,
    ) -> None:
        if profile.phy != "ofdm" or profile.ofdm is None:
            raise ValueError(
                f"FileTransferSession requires an OFDM profile, got '{profile.name}'"
            )
        self.file_path = Path(file_path)
        self.profile = profile
        self.amplitude = amplitude
        self.window_size = window_size or profile.ofdm.superframe_chunks
        self.max_window_retries = max(0, max_window_retries)

        self.manifest, self.manifest_frame, self.cipher = prepare_v4_file_transfer(
            self.file_path,
            profile,
            passphrase=passphrase,
            binary=binary,
            max_bytes=max_bytes,
            transfer_id=transfer_id,
        )
        self._rx = StreamingReceiver(
            profile=profile,
            passphrase=passphrase,
            sync_threshold=sync_threshold,
        )

    @property
    def transfer_id(self) -> int:
        return self.manifest.transfer_id

    @property
    def total_chunks(self) -> int:
        return self.manifest.total_chunks

    def iter_burst_waveforms(
        self,
        chunk_indices: list[int],
        *,
        window_start: int,
        include_manifest: bool = False,
        final_burst: bool = False,
    ) -> Iterator[tuple[int, np.ndarray]]:
        """Yield `(chunk_index, float32_waveform)` for a selective burst + `PKT_BURST_END`."""

        def _frames() -> Iterator[tuple[int, bytes]]:
            if chunk_indices:
                yield from iter_encode_v4_file(
                    self.file_path,
                    self.profile,
                    manifest=self.manifest,
                    cipher=self.cipher,
                    chunk_indices=chunk_indices,
                    include_manifest=include_manifest,
                    repeat_manifest_every=0,
                )
            elif include_manifest:
                yield -1, self.manifest_frame
            yield (
                -3,
                encode_v4_burst_end(
                    self.manifest.transfer_id,
                    window_start=window_start,
                    total_chunks=self.manifest.total_chunks,
                    final=final_burst,
                ),
            )

        return iter_modulate_v4(_frames(), self.profile, amplitude=self.amplitude)

    def decode_feedback_events(self, rx_audio: np.ndarray) -> list[ArqEvent]:
        """Feed receiver reply audio (ACK / NACK_BITMAP) and return parsed `ArqEvent`s."""
        events: list[ArqEvent] = []
        raw_evs = self._rx.feed(rx_audio) + self._rx.flush()
        for ev in raw_evs:
            if not isinstance(ev.header, PacketHeaderV4):
                continue
            if ev.header.transfer_id != self.transfer_id:
                continue
            if ev.kind == "ack":
                events.append(
                    ArqEvent(
                        kind="window_ack",
                        transfer_id=self.transfer_id,
                        window_start=ev.header.seq_index,
                        is_final=ev.header.is_final,
                        sync=ev.sync,
                    )
                )
            elif ev.kind == "nack":
                events.append(
                    ArqEvent(
                        kind="window_nack",
                        transfer_id=self.transfer_id,
                        window_start=ev.header.seq_index,
                        missing_chunks=ev.missing_chunks,
                        sync=ev.sync,
                    )
                )
        return events

    def run_arq_transfer(
        self,
        transmit_burst: Callable[[Iterator[tuple[int, np.ndarray]]], None],
        receive_feedback: Callable[[], list[ArqEvent]],
        on_status: Callable[[str], None] | None = None,
    ) -> ArqTransferResult:
        """Execute full superframe windowed ARQ + final cleanup pass."""
        total = self.manifest.total_chunks
        w = self.window_size
        retransmitted = 0
        windows_acked = 0
        final_acked = False

        for w_start in range(0, total, w):
            w_end = min(total, w_start + w)
            to_send = list(range(w_start, w_end))
            include_manifest = True
            is_last_window = w_end >= total

            for attempt in range(self.max_window_retries + 1):
                if on_status is not None:
                    on_status(
                        f"Window [{w_start}..{w_end - 1}] attempt {attempt + 1}: "
                        f"sending {len(to_send)} chunk(s)"
                    )
                burst = self.iter_burst_waveforms(
                    to_send,
                    window_start=w_start,
                    include_manifest=include_manifest,
                    final_burst=False,
                )
                transmit_burst(burst)

                feedback = receive_feedback()
                ack_ev = next((e for e in feedback if e.kind == "window_ack"), None)
                if ack_ev is not None:
                    windows_acked += 1
                    if ack_ev.is_final:
                        final_acked = True
                    break

                nack_ev = next((e for e in feedback if e.kind == "window_nack"), None)
                if nack_ev is not None and nack_ev.missing_chunks:
                    to_send = list(nack_ev.missing_chunks)
                    retransmitted += len(to_send)
                    include_manifest = (0 in to_send) or (w_start == 0)
                    if on_status is not None:
                        on_status(
                            f"NACK received for window {w_start}: "
                            f"retransmitting {len(to_send)} missing chunk(s)"
                        )
                    continue

                # Timeout without feedback: resend manifest + current selection
                if attempt < self.max_window_retries:
                    retransmitted += len(to_send)
                    include_manifest = True

            if final_acked:
                break

        # Final end-of-transfer cleanup pass until PKT_ACK(FLAG_FINAL)
        if not final_acked:
            to_send = []
            for cleanup_round in range(self.max_window_retries + 1):
                burst = self.iter_burst_waveforms(
                    to_send,
                    window_start=0,
                    include_manifest=(cleanup_round > 0 and bool(to_send)),
                    final_burst=True,
                )
                transmit_burst(burst)
                feedback = receive_feedback()
                ack_ev = next(
                    (e for e in feedback if e.kind == "window_ack" and e.is_final),
                    None,
                )
                if ack_ev is not None:
                    final_acked = True
                    break
                nack_ev = next((e for e in feedback if e.kind == "window_nack"), None)
                if nack_ev is not None and nack_ev.missing_chunks:
                    to_send = list(nack_ev.missing_chunks)
                    retransmitted += len(to_send)
                else:
                    to_send = []

        return ArqTransferResult(
            delivered=final_acked,
            transfer_id=self.transfer_id,
            total_chunks=total,
            file_size=self.manifest.file_size,
            retransmitted_chunks=retransmitted,
            windows_acked=windows_acked,
            final_ack_received=final_acked,
        )
