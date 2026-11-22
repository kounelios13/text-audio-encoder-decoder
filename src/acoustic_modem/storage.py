"""Persistent inbox storage for decoded acoustic messages (JSONL + TXT)."""

from dataclasses import asdict, dataclass
from datetime import datetime, timezone
import json
from pathlib import Path

from .dsp import SyncResult
from .framing import DecodedMessage


@dataclass(frozen=True)
class StoredMessage:
    """A decoded message persisted with timestamp and link diagnostics."""

    timestamp_utc: str
    text: str
    profile: str
    encrypted: bool
    compressed: bool
    snr_db: float
    header_errors_corrected: int
    body_errors_corrected: int


class MessageStore:
    """Append-only storage writing both JSONL and human-readable TXT logs."""

    def __init__(self, save_dir: str | Path) -> None:
        self.save_dir = Path(save_dir)
        self.jsonl_path = self.save_dir / "messages.jsonl"
        self.txt_path = self.save_dir / "messages.txt"

    def save(
        self,
        message: DecodedMessage,
        sync: SyncResult,
        profile_name: str,
    ) -> StoredMessage:
        """Persist a decoded message to messages.jsonl and messages.txt."""
        self.save_dir.mkdir(parents=True, exist_ok=True)
        record = StoredMessage(
            timestamp_utc=datetime.now(timezone.utc).isoformat(),
            text=message.text,
            profile=profile_name,
            encrypted=message.encrypted,
            compressed=message.compressed,
            snr_db=round(sync.snr_db, 2),
            header_errors_corrected=message.header_errors_corrected,
            body_errors_corrected=message.body_errors_corrected,
        )

        with self.jsonl_path.open("a", encoding="utf-8") as jf:
            jf.write(json.dumps(asdict(record), ensure_ascii=False) + "\n")

        flags = []
        if record.encrypted:
            flags.append("encrypted")
        if record.compressed:
            flags.append("compressed")
        flag_str = f" [{', '.join(flags)}]" if flags else ""
        fec_total = record.header_errors_corrected + record.body_errors_corrected

        with self.txt_path.open("a", encoding="utf-8") as tf:
            tf.write(
                f"[{record.timestamp_utc}] ({record.profile}, "
                f"SNR={record.snr_db:.1f} dB, FEC={fec_total}){flag_str}\n"
                f"{record.text}\n"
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
