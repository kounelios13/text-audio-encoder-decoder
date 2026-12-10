"""Crash-safe SQLite WAL checkpoint store for resumable Protocol v4 transfers."""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
import hashlib
import os
from pathlib import Path
import sqlite3
import threading

from .crypto import DecryptionError, SessionCipher
from .framing import PAYLOAD_CHAT, PAYLOAD_FILE, PAYLOAD_TEXT, DecodedMessage, FramingError, _sanitize_filename
from .framing_v4 import (
    COMP_ZLIB_PER_CHUNK,
    TransferManifest,
    decompress_chunk_payload,
    format_chunk_ranges,
)


@dataclass(frozen=True)
class TransferCheckpoint:
    """Summary of an in-progress resumable Protocol v4 transfer on disk."""

    transfer_id: int
    profile: str
    payload_type: int
    filename: str | None
    file_size: int
    raw_chunk_size: int
    total_chunks: int
    received_chunks: int
    pending_encrypted_chunks: int
    file_sha256: str
    flags: int
    compression_mode: int
    salt: bytes
    manifest_nonce: bytes
    manifest_received: bool
    created_utc: str
    updated_utc: str
    header_errors: int
    body_errors: int

    @property
    def percent_complete(self) -> float:
        if self.total_chunks <= 0:
            return 0.0
        return min(100.0, (self.received_chunks / self.total_chunks) * 100.0)


@dataclass(frozen=True)
class FinalizedTransfer:
    """Result of constant-memory streaming finalization from SQLite to disk/memory."""

    transfer_id: int
    message: DecodedMessage
    saved_path: Path | None
    size_bytes: int


class CheckpointStore:
    """SQLite WAL-backed disk checkpoint store for Protocol v4 transfers."""

    def __init__(self, db_or_dir: str | Path) -> None:
        p = Path(db_or_dir)
        if p.suffix == ".db" or str(p) == ":memory:":
            self.db_path = p
        else:
            self.db_path = p / "checkpoints.db"

        if str(self.db_path) != ":memory:":
            self.db_path.parent.mkdir(parents=True, exist_ok=True)

        self._lock = threading.RLock()
        self._conn = sqlite3.connect(
            str(self.db_path),
            check_same_thread=False,
            isolation_level=None,  # explicit transaction control
        )
        self._conn.row_factory = sqlite3.Row
        self._init_schema()

    @classmethod
    def for_save_dir(cls, save_dir: str | Path) -> CheckpointStore:
        """Open `<save_dir>/.transfers/checkpoints.db`."""
        return cls(Path(save_dir) / ".transfers" / "checkpoints.db")

    def _init_schema(self) -> None:
        with self._lock:
            self._conn.execute("PRAGMA journal_mode=WAL")
            self._conn.execute("PRAGMA synchronous=NORMAL")
            self._conn.execute("PRAGMA foreign_keys=ON")
            self._conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS transfers (
                    transfer_id       INTEGER PRIMARY KEY,
                    profile           TEXT NOT NULL DEFAULT '',
                    payload_type      INTEGER NOT NULL DEFAULT 1,
                    filename          TEXT,
                    file_size         INTEGER NOT NULL DEFAULT 0,
                    raw_chunk_size    INTEGER NOT NULL DEFAULT 0,
                    total_chunks      INTEGER NOT NULL DEFAULT 0,
                    file_sha256       TEXT NOT NULL DEFAULT '',
                    flags             INTEGER NOT NULL DEFAULT 0,
                    compression_mode  INTEGER NOT NULL DEFAULT 0,
                    salt              BLOB NOT NULL DEFAULT X'',
                    manifest_nonce    BLOB NOT NULL DEFAULT X'',
                    manifest_received INTEGER NOT NULL DEFAULT 0,
                    created_utc       TEXT NOT NULL,
                    updated_utc       TEXT NOT NULL,
                    header_errors     INTEGER NOT NULL DEFAULT 0,
                    body_errors       INTEGER NOT NULL DEFAULT 0
                );

                CREATE TABLE IF NOT EXISTS chunks (
                    transfer_id      INTEGER NOT NULL,
                    chunk_index      INTEGER NOT NULL,
                    data             BLOB NOT NULL,
                    is_encrypted_raw INTEGER NOT NULL DEFAULT 0,
                    flags            INTEGER NOT NULL DEFAULT 0,
                    PRIMARY KEY (transfer_id, chunk_index),
                    FOREIGN KEY (transfer_id) REFERENCES transfers(transfer_id) ON DELETE CASCADE
                );

                CREATE INDEX IF NOT EXISTS idx_chunks_tid_raw
                    ON chunks(transfer_id, is_encrypted_raw);
                """
            )

    def close(self) -> None:
        with self._lock:
            self._conn.close()

    def _now_iso(self) -> str:
        return datetime.now(timezone.utc).isoformat()

    def record_manifest(
        self,
        manifest: TransferManifest,
        profile_name: str,
        *,
        header_errors: int = 0,
        body_errors: int = 0,
    ) -> bool:
        """Insert or update a transfer's Manifest. Returns True if newly recorded."""
        now = self._now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                row = self._conn.execute(
                    "SELECT manifest_received FROM transfers WHERE transfer_id = ?",
                    (manifest.transfer_id,),
                ).fetchone()
                if row is None:
                    self._conn.execute(
                        """
                        INSERT INTO transfers (
                            transfer_id, profile, payload_type, filename, file_size,
                            raw_chunk_size, total_chunks, file_sha256, flags,
                            compression_mode, salt, manifest_nonce, manifest_received,
                            created_utc, updated_utc, header_errors, body_errors
                        ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 1, ?, ?, ?, ?)
                        """,
                        (
                            manifest.transfer_id,
                            profile_name,
                            manifest.payload_type,
                            manifest.filename,
                            manifest.file_size,
                            manifest.raw_chunk_size,
                            manifest.total_chunks,
                            manifest.file_sha256,
                            manifest.flags,
                            manifest.compression_mode,
                            manifest.salt,
                            manifest.manifest_nonce,
                            now,
                            now,
                            header_errors,
                            body_errors,
                        ),
                    )
                    newly = True
                else:
                    newly = not bool(row["manifest_received"])
                    self._conn.execute(
                        """
                        UPDATE transfers SET
                            profile = ?, payload_type = ?, filename = ?, file_size = ?,
                            raw_chunk_size = ?, total_chunks = ?, file_sha256 = ?,
                            flags = ?, compression_mode = ?, salt = ?, manifest_nonce = ?,
                            manifest_received = 1, updated_utc = ?,
                            header_errors = header_errors + ?,
                            body_errors = body_errors + ?
                        WHERE transfer_id = ?
                        """,
                        (
                            profile_name,
                            manifest.payload_type,
                            manifest.filename,
                            manifest.file_size,
                            manifest.raw_chunk_size,
                            manifest.total_chunks,
                            manifest.file_sha256,
                            manifest.flags,
                            manifest.compression_mode,
                            manifest.salt,
                            manifest.manifest_nonce,
                            now,
                            header_errors if newly else 0,
                            body_errors if newly else 0,
                            manifest.transfer_id,
                        ),
                    )
                self._conn.execute("COMMIT")
                return newly
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def record_chunk(
        self,
        transfer_id: int,
        chunk_index: int,
        total_chunks: int,
        flags: int,
        chunk_data: bytes,
        *,
        is_encrypted_raw: bool = False,
        profile_name: str = "",
        header_errors: int = 0,
        body_errors: int = 0,
    ) -> tuple[bool, int]:
        """Atomically persist one chunk. Returns `(is_duplicate, verified_chunk_count)`."""
        now = self._now_iso()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                trow = self._conn.execute(
                    "SELECT total_chunks FROM transfers WHERE transfer_id = ?",
                    (transfer_id,),
                ).fetchone()
                if trow is None:
                    self._conn.execute(
                        """
                        INSERT INTO transfers (
                            transfer_id, profile, total_chunks, flags,
                            manifest_received, created_utc, updated_utc
                        ) VALUES (?, ?, ?, ?, 0, ?, ?)
                        """,
                        (transfer_id, profile_name, total_chunks, flags, now, now),
                    )
                elif trow["total_chunks"] and trow["total_chunks"] != total_chunks:
                    raise FramingError(
                        f"Inconsistent total_chunks for transfer {transfer_id:08X}: "
                        f"expected {trow['total_chunks']}, got {total_chunks}"
                    )

                existing = self._conn.execute(
                    "SELECT is_encrypted_raw FROM chunks WHERE transfer_id = ? AND chunk_index = ?",
                    (transfer_id, chunk_index),
                ).fetchone()
                if existing is not None and not (
                    existing["is_encrypted_raw"] and not is_encrypted_raw
                ):
                    duplicate = True
                else:
                    duplicate = False
                    self._conn.execute(
                        """
                        INSERT OR REPLACE INTO chunks
                            (transfer_id, chunk_index, data, is_encrypted_raw, flags)
                        VALUES (?, ?, ?, ?, ?)
                        """,
                        (
                            transfer_id,
                            chunk_index,
                            sqlite3.Binary(chunk_data),
                            1 if is_encrypted_raw else 0,
                            flags,
                        ),
                    )
                    self._conn.execute(
                        """
                        UPDATE transfers SET
                            updated_utc = ?,
                            header_errors = header_errors + ?,
                            body_errors = body_errors + ?
                        WHERE transfer_id = ?
                        """,
                        (now, header_errors, body_errors, transfer_id),
                    )

                cnt_row = self._conn.execute(
                    "SELECT COUNT(*) AS c FROM chunks WHERE transfer_id = ? AND is_encrypted_raw = 0",
                    (transfer_id,),
                ).fetchone()
                verified_count = int(cnt_row["c"]) if cnt_row is not None else 0
                self._conn.execute("COMMIT")
                return duplicate, verified_count
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def decrypt_pending_chunks(
        self,
        transfer_id: int,
        cipher: SessionCipher,
    ) -> int:
        """Decrypt any out-of-order encrypted chunks buffered before the Manifest arrived.

        Corrupted pending chunks are dropped cleanly so they can be retransmitted.
        Returns the number of pending chunks successfully verified & committed.
        """
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                rows = self._conn.execute(
                    """
                    SELECT chunk_index, data, flags
                    FROM chunks
                    WHERE transfer_id = ? AND is_encrypted_raw = 1
                    """,
                    (transfer_id,),
                ).fetchall()
                ok_count = 0
                for row in rows:
                    idx = int(row["chunk_index"])
                    raw_ct = bytes(row["data"])
                    c_flags = int(row["flags"])
                    try:
                        plain = cipher.decrypt_chunk(raw_ct, transfer_id, idx, c_flags)
                    except DecryptionError:
                        self._conn.execute(
                            "DELETE FROM chunks WHERE transfer_id = ? AND chunk_index = ?",
                            (transfer_id, idx),
                        )
                        continue
                    self._conn.execute(
                        """
                        UPDATE chunks SET data = ?, is_encrypted_raw = 0
                        WHERE transfer_id = ? AND chunk_index = ?
                        """,
                        (sqlite3.Binary(plain), transfer_id, idx),
                    )
                    ok_count += 1
                self._conn.execute("COMMIT")
                return ok_count
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def _row_to_checkpoint(self, row: sqlite3.Row) -> TransferCheckpoint:
        tid = int(row["transfer_id"])
        cnt_ok = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE transfer_id = ? AND is_encrypted_raw = 0",
                (tid,),
            ).fetchone()[0]
        )
        cnt_pend = int(
            self._conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE transfer_id = ? AND is_encrypted_raw = 1",
                (tid,),
            ).fetchone()[0]
        )
        return TransferCheckpoint(
            transfer_id=tid,
            profile=str(row["profile"]),
            payload_type=int(row["payload_type"]),
            filename=row["filename"],
            file_size=int(row["file_size"]),
            raw_chunk_size=int(row["raw_chunk_size"]),
            total_chunks=int(row["total_chunks"]),
            received_chunks=cnt_ok,
            pending_encrypted_chunks=cnt_pend,
            file_sha256=str(row["file_sha256"]),
            flags=int(row["flags"]),
            compression_mode=int(row["compression_mode"]),
            salt=bytes(row["salt"]),
            manifest_nonce=bytes(row["manifest_nonce"]),
            manifest_received=bool(row["manifest_received"]),
            created_utc=str(row["created_utc"]),
            updated_utc=str(row["updated_utc"]),
            header_errors=int(row["header_errors"]),
            body_errors=int(row["body_errors"]),
        )

    def get_transfer(self, transfer_id: int) -> TransferCheckpoint | None:
        with self._lock:
            row = self._conn.execute(
                "SELECT * FROM transfers WHERE transfer_id = ?",
                (transfer_id,),
            ).fetchone()
            if row is None:
                return None
            return self._row_to_checkpoint(row)

    def list_transfers(self) -> list[TransferCheckpoint]:
        with self._lock:
            rows = self._conn.execute(
                "SELECT * FROM transfers ORDER BY updated_utc DESC"
            ).fetchall()
            return [self._row_to_checkpoint(r) for r in rows]

    def missing_in_range(
        self, transfer_id: int, start: int, end: int
    ) -> list[int]:
        """Return sorted missing verified chunk indices in `[start, end)`."""
        if end <= start:
            return []
        with self._lock:
            rows = self._conn.execute(
                """
                SELECT chunk_index FROM chunks
                WHERE transfer_id = ? AND is_encrypted_raw = 0
                  AND chunk_index >= ? AND chunk_index < ?
                """,
                (transfer_id, start, end),
            ).fetchall()
            present = {int(r["chunk_index"]) for r in rows}
            return [i for i in range(start, end) if i not in present]

    def missing_chunks(self, transfer_id: int) -> list[int]:
        """Return all sorted missing verified chunk indices across `[0, total_chunks)`."""
        cp = self.get_transfer(transfer_id)
        if cp is None or cp.total_chunks <= 0:
            return []
        return self.missing_in_range(transfer_id, 0, cp.total_chunks)

    def missing_chunks_spec(self, transfer_id: int) -> str:
        """Return missing chunks formatted for `send --chunks <spec>`."""
        return format_chunk_ranges(self.missing_chunks(transfer_id))

    def is_complete(self, transfer_id: int) -> bool:
        cp = self.get_transfer(transfer_id)
        if cp is None:
            return False
        return (
            cp.manifest_received
            and cp.total_chunks > 0
            and cp.received_chunks == cp.total_chunks
        )

    def delete_transfer(self, transfer_id: int) -> bool:
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                cur = self._conn.execute(
                    "DELETE FROM transfers WHERE transfer_id = ?", (transfer_id,)
                )
                self._conn.execute(
                    "DELETE FROM chunks WHERE transfer_id = ?", (transfer_id,)
                )
                self._conn.execute("COMMIT")
                return cur.rowcount > 0
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def prune_stale(self, older_than_days: float = 7.0) -> int:
        """Remove incomplete transfers whose `updated_utc` is older than `older_than_days`."""
        cutoff = (
            datetime.now(timezone.utc) - timedelta(days=older_than_days)
        ).isoformat()
        with self._lock:
            self._conn.execute("BEGIN IMMEDIATE")
            try:
                stale_ids = [
                    int(r["transfer_id"])
                    for r in self._conn.execute(
                        "SELECT transfer_id FROM transfers WHERE updated_utc < ?",
                        (cutoff,),
                    ).fetchall()
                ]
                for tid in stale_ids:
                    self._conn.execute("DELETE FROM chunks WHERE transfer_id = ?", (tid,))
                    self._conn.execute("DELETE FROM transfers WHERE transfer_id = ?", (tid,))
                self._conn.execute("COMMIT")
                return len(stale_ids)
            except Exception:
                self._conn.execute("ROLLBACK")
                raise

    def finalize_transfer(
        self,
        transfer_id: int,
        output_files_dir: str | Path | None = None,
    ) -> FinalizedTransfer:
        """Stream chunks 0..N-1 in O(1) RAM, verify SHA-256, commit file, and clear DB."""
        cp = self.get_transfer(transfer_id)
        if cp is None or not cp.manifest_received:
            raise FramingError(f"Cannot finalize transfer {transfer_id:08X}: missing manifest")
        if cp.received_chunks != cp.total_chunks:
            raise FramingError(
                f"Cannot finalize transfer {transfer_id:08X}: "
                f"received {cp.received_chunks}/{cp.total_chunks} chunks"
            )

        is_file = cp.payload_type == PAYLOAD_FILE
        is_compressed = cp.compression_mode == COMP_ZLIB_PER_CHUNK
        is_encrypted = bool(cp.flags & 0x01)
        safe_name = _sanitize_filename(cp.filename) if cp.filename else "received.bin"

        hasher = hashlib.sha256()
        total_written = 0
        saved_path: Path | None = None
        part_path: Path | None = None
        mem_buf: bytearray | None = None

        if is_file and output_files_dir is not None:
            out_dir = Path(output_files_dir)
            out_dir.mkdir(parents=True, exist_ok=True)
            ts_prefix = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S_%fZ")
            final_path = out_dir / f"{ts_prefix}_{safe_name}"
            part_path = out_dir / f"{ts_prefix}_{safe_name}.part"
        else:
            final_path = None
            mem_buf = bytearray()

        try:
            fh = part_path.open("wb") if part_path is not None else None
            try:
                with self._lock:
                    cur = self._conn.execute(
                        """
                        SELECT chunk_index, data FROM chunks
                        WHERE transfer_id = ? AND is_encrypted_raw = 0
                        ORDER BY chunk_index ASC
                        """,
                        (transfer_id,),
                    )
                    expected_idx = 0
                    for row in cur:
                        idx = int(row["chunk_index"])
                        if idx != expected_idx:
                            raise FramingError(
                                f"Missing chunk {expected_idx} during finalization of {transfer_id:08X}"
                            )
                        stored = bytes(row["data"])
                        raw = (
                            decompress_chunk_payload(stored)
                            if is_compressed
                            else stored
                        )
                        hasher.update(raw)
                        total_written += len(raw)
                        if fh is not None:
                            fh.write(raw)
                        else:
                            assert mem_buf is not None
                            mem_buf.extend(raw)
                        expected_idx += 1

                    if expected_idx != cp.total_chunks:
                        raise FramingError(
                            f"Expected {cp.total_chunks} chunks during finalization, got {expected_idx}"
                        )
            finally:
                if fh is not None:
                    fh.close()

            actual_sha256 = hasher.hexdigest()
            if actual_sha256 != cp.file_sha256:
                raise FramingError(
                    f"SHA-256 mismatch on finalized transfer {transfer_id:08X}: "
                    f"expected {cp.file_sha256[:16]}..., got {actual_sha256[:16]}..."
                )

            if part_path is not None and final_path is not None:
                os.replace(part_path, final_path)
                saved_path = final_path
        except Exception:
            if part_path is not None:
                part_path.unlink(missing_ok=True)
            raise

        # Clean up checkpoint rows once verified & atomically committed
        self.delete_transfer(transfer_id)

        if cp.payload_type in (PAYLOAD_TEXT, PAYLOAD_CHAT):
            raw_bytes = bytes(mem_buf or b"")
            try:
                text = raw_bytes.decode("utf-8")
            except UnicodeDecodeError as exc:
                raise FramingError(f"UTF-8 decoding failed: {exc}") from exc
            is_chat = cp.payload_type == PAYLOAD_CHAT
            msg = DecodedMessage(
                text=text,
                encrypted=is_encrypted,
                compressed=is_compressed,
                header_errors_corrected=cp.header_errors,
                body_errors_corrected=cp.body_errors,
                payload_type="chat" if is_chat else "text",
                data=raw_bytes,
                filename=None if is_chat else cp.filename,
                sender=cp.filename if is_chat else None,
                sha256=actual_sha256,
                total_chunks=cp.total_chunks,
            )
        else:
            # For large files saved directly to disk, keep DecodedMessage.data empty
            # (or populate for small in-memory transfers when output_files_dir is None)
            data_bytes = bytes(mem_buf) if mem_buf is not None else b""
            msg = DecodedMessage(
                text=f"[File: {safe_name} ({total_written} bytes)]",
                encrypted=is_encrypted,
                compressed=is_compressed,
                header_errors_corrected=cp.header_errors,
                body_errors_corrected=cp.body_errors,
                payload_type="file",
                data=data_bytes,
                filename=safe_name,
                sha256=actual_sha256,
                total_chunks=cp.total_chunks,
                saved_path=str(saved_path) if saved_path is not None else None,
                size_bytes=total_written,
            )

        return FinalizedTransfer(
            transfer_id=transfer_id,
            message=msg,
            saved_path=saved_path,
            size_bytes=total_written,
        )
