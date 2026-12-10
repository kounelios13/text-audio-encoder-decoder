"""Persistent inbox storage for decoded acoustic messages and files."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

from .dsp import SyncResult
from .framing import DecodedMessage


@dataclass(frozen=True)
class StoredMessage:
    """A decoded text message or binary file persisted with link diagnostics."""

    timestamp_utc: str
    text: str
    profile: str
    encrypted: bool
    compressed: bool
    snr_db: float
    header_errors_corrected: int
    body_errors_corrected: int
    payload_type: str = "text"
    filename: str | None = None
    sender: str | None = None
    saved_file: str | None = None
    size_bytes: int = 0
    sha256: str = ""
    total_chunks: int = 1


class MessageStore:
    """Append-only storage writing JSONL, TXT logs, and received binary files."""

    def __init__(self, save_dir: str | Path) -> None:
        self.save_dir = Path(save_dir)
        self.jsonl_path = self.save_dir / "messages.jsonl"
        self.txt_path = self.save_dir / "messages.txt"
        self.files_dir = self.save_dir / "files"

    def save(
        self,
        message: DecodedMessage,
        sync: SyncResult,
        profile_name: str,
    ) -> StoredMessage:
        """Persist a decoded message or file to inbox storage."""
        self.save_dir.mkdir(parents=True, exist_ok=True)
        now = datetime.now(timezone.utc)
        ts_iso = now.isoformat()

        saved_rel: str | None = None
        if message.payload_type == "file":
            self.files_dir.mkdir(parents=True, exist_ok=True)
            if message.saved_path:
                src_path = Path(message.saved_path)
                files_root = self.files_dir.resolve()
                src_resolved = src_path.resolve()
                if src_resolved.parent == files_root:
                    saved_rel = f"files/{src_resolved.name}"
                else:
                    safe_name = Path(message.filename or src_path.name or "received.bin").name
                    ts_prefix = now.strftime("%Y%m%dT%H%M%S_%fZ")
                    unique_name = f"{ts_prefix}_{safe_name}"
                    dest_path = self.files_dir / unique_name
                    import shutil
                    shutil.copyfile(src_path, dest_path)
                    saved_rel = f"files/{unique_name}"
            else:
                safe_name = Path(message.filename or "received.bin").name
                ts_prefix = now.strftime("%Y%m%dT%H%M%S_%fZ")
                unique_name = f"{ts_prefix}_{safe_name}"
                file_path = self.files_dir / unique_name
                file_path.write_bytes(message.data)
                saved_rel = f"files/{unique_name}"

        if message.size_bytes is not None:
            size_bytes = message.size_bytes
        else:
            size_bytes = (
                len(message.data) if message.data else len(message.text.encode("utf-8"))
            )

        record = StoredMessage(
            timestamp_utc=ts_iso,
            text=message.text,
            profile=profile_name,
            encrypted=message.encrypted,
            compressed=message.compressed,
            snr_db=round(sync.snr_db, 2),
            header_errors_corrected=message.header_errors_corrected,
            body_errors_corrected=message.body_errors_corrected,
            payload_type=message.payload_type,
            filename=message.filename,
            sender=message.sender,
            saved_file=saved_rel,
            size_bytes=size_bytes,
            sha256=message.sha256,
            total_chunks=message.total_chunks,
        )

        with self.jsonl_path.open("a", encoding="utf-8") as jf:
            jf.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

        flags = []
        if record.sender:
            flags.append(f"from={record.sender}")
        if record.encrypted:
            flags.append("encrypted")
        if record.compressed:
            flags.append("compressed")
        if record.total_chunks > 1:
            flags.append(f"{record.total_chunks} chunks")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        fec_total = record.header_errors_corrected + record.body_errors_corrected
        extra = f"\nSaved file: {saved_rel}" if saved_rel else ""

        with self.txt_path.open("a", encoding="utf-8") as tf:
            tf.write(
                f"[{record.timestamp_utc}] ({record.profile}, "
                f"SNR={record.snr_db:.1f} dB, FEC={fec_total}){flag_str}\n"
                f"{record.text}{extra}\n"
                f"{'-' * 60}\n"
            )

        return record

    def load_all(self) -> list[StoredMessage]:
        """Load all persisted messages from messages.jsonl."""
        if not self.jsonl_path.exists():
            return []
        records: list[StoredMessage] = []
        with self.jsonl_path.open("r", encoding="utf-8") as jf:
            for line in jf:
                line = line.strip()
                if not line:
                    continue
                data = json.loads(line)
                records.append(StoredMessage(**data))
        return records
