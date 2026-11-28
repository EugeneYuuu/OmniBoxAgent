"""索引失败重试队列（§3.3「embedding 部分失败」/ §3.5「进程重启」行）。

为什么是 SQLite 而不是文档写的 MySQL 表：本项目的 RAG 服务对 `omnihub`
库是**只读账号**（业务表归 OmniHub_server 所有），写不进去。队列是"本进程
自己的失败账本"，跟 `data/video_tasks.db` 同一类东西，用本地 SQLite 反而
更合适——`INSERT OR REPLACE` 幂等、重启续跑、零依赖。

状态机（与文档一致）：
    pending --(失败，attempts<3)--> pending(next_at 退避 1/2/4min)
    pending --(第 3 次失败)------> dead（不再自动重试，留在库里可查）
    pending --(成功)-------------> 删除（不留成功记录，避免表无限长）

`note_id` 主键保证同一篇笔记不会因为多个批次失败而排成多行——重试的粒度
本来就是"整篇重灌"（切分是纯函数，重灌即可）。
"""

from __future__ import annotations

import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "ingest_queue.db"

BACKOFF_S = (60, 120, 240)
MAX_ATTEMPTS = 3


class IngestRetryQueue:
    """笔记级失败队列：谁失败谁入队，后台按退避重灌。"""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._db_path = Path(db_path or _DEFAULT_DB_PATH)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()
        self._init_db()

    def _conn(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        return conn

    def _init_db(self) -> None:
        with self._lock:
            conn = self._conn()
            try:
                conn.execute("""
                    CREATE TABLE IF NOT EXISTS ingest_retry (
                        note_id    TEXT PRIMARY KEY,
                        attempts   INTEGER NOT NULL DEFAULT 0,
                        next_at    REAL NOT NULL DEFAULT 0,
                        reason     TEXT DEFAULT '',
                        status     TEXT NOT NULL DEFAULT 'pending',
                        updated_at REAL NOT NULL DEFAULT 0
                    )
                """)
                conn.execute(
                    "CREATE INDEX IF NOT EXISTS idx_ingest_retry_due "
                    "ON ingest_retry(status, next_at)"
                )
                conn.commit()
            finally:
                conn.close()


    def record_failure(self, note_id: str, reason: str = "") -> str:
        """记一次失败，返回该笔记的新状态（pending / dead）。"""
        nid = str(note_id or "").strip()
        if not nid:
            return "skipped"
        now = time.time()
        with self._lock:
            conn = self._conn()
            try:
                row = conn.execute(
                    "SELECT attempts FROM ingest_retry WHERE note_id = ?", (nid,)
                ).fetchone()
                attempts = int(row["attempts"]) + 1 if row else 1
                status = "dead" if attempts >= MAX_ATTEMPTS else "pending"
                delay = BACKOFF_S[min(attempts, len(BACKOFF_S)) - 1]
                conn.execute(
                    """INSERT INTO ingest_retry
                           (note_id, attempts, next_at, reason, status, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?)
                       ON CONFLICT(note_id) DO UPDATE SET
                           attempts=excluded.attempts,
                           next_at=excluded.next_at,
                           reason=excluded.reason,
                           status=excluded.status,
                           updated_at=excluded.updated_at""",
                    (nid, attempts, now + (0 if status == "dead" else delay),
                     str(reason or "")[:300], status, now),
                )
                conn.commit()
                log.warning("ingest retry: note %s attempt %d → %s（%s）",
                            nid, attempts, status, reason or "-")
                return status
            finally:
                conn.close()

    def mark_done(self, note_id: str) -> None:
        """索引成功 → 从队列移除（不留成功行）。"""
        nid = str(note_id or "").strip()
        if not nid:
            return
        with self._lock:
            conn = self._conn()
            try:
                conn.execute("DELETE FROM ingest_retry WHERE note_id = ?", (nid,))
                conn.commit()
            finally:
                conn.close()


    def due(self, limit: int = 20) -> list[dict[str, Any]]:
        """到期待重试的笔记（按 next_at 升序）。"""
        conn = self._conn()
        try:
            rows = conn.execute(
                """SELECT note_id, attempts, next_at, reason, updated_at
                   FROM ingest_retry
                   WHERE status = 'pending' AND next_at <= ?
                   ORDER BY next_at ASC LIMIT ?""",
                (time.time(), max(1, int(limit))),
            ).fetchall()
            return [dict(r) for r in rows]
        finally:
            conn.close()

    def stats(self) -> dict[str, int]:
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT status, COUNT(*) n FROM ingest_retry GROUP BY status"
            ).fetchall()
            out = {str(r["status"]): int(r["n"]) for r in rows}
            out["due"] = len(self.due(limit=1))
            return out
        finally:
            conn.close()


_queue: IngestRetryQueue | None = None
_queue_lock = threading.Lock()


def get_ingest_queue() -> IngestRetryQueue:
    global _queue
    if _queue is None:
        with _queue_lock:
            if _queue is None:
                _queue = IngestRetryQueue()
    return _queue
