"""Persistent lexical retrieval index backed by SQLite FTS5.

This follows the local-first retrieval shape used by SurfSense: note/chunk
texts live in a small SQLite database, FTS5 owns lexical ranking, and vectors
stay in the existing Chroma collection. The important property is that a
query no longer needs to scan and tokenize the tenant's entire corpus.

The index is derived data. Chroma/MySQL remain the authoritative stores; a
failed sparse write is logged and can be rebuilt idempotently.
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

log = logging.getLogger(__name__)

_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "retrieval_fts.db"
_FAILED_MARKERS = (
    "[IMAGE_DOWNLOAD_FAILED]", "下载图片失败", "图片下载失败", "分析图片时出错",
    "解析图片时出错", "图片解析失败", "视频解析失败", "下载视频失败",
)


def _content_id(value: Any) -> int | str:
    text = str(value or "").strip()
    return int(text) if text.lstrip("-").isdigit() else text


def _collected_ts(value: Any) -> int:
    if isinstance(value, datetime):
        return int(value.timestamp())
    text = str(value or "").strip()
    if not text:
        return 0
    try:
        return int(datetime.fromisoformat(text.replace("T", " ")).timestamp())
    except (TypeError, ValueError, OSError):
        return 0


def _is_failed_doc(text: str) -> bool:
    value = (text or "").strip()
    return not value or any(marker in value for marker in _FAILED_MARKERS)


class SparseIndex:
    """SQLite FTS5 index for tenant-scoped note retrieval."""

    def __init__(self, db_path: Path | str | None = None) -> None:
        self._db_path = Path(db_path or _DEFAULT_DB_PATH)
        self._db_path.parent.mkdir(parents=True, exist_ok=True)
        self._ensure_schema()

    @property
    def db_path(self) -> Path:
        return self._db_path

    def _connect(self) -> sqlite3.Connection:
        conn = sqlite3.connect(str(self._db_path), timeout=10.0)
        conn.row_factory = sqlite3.Row
        conn.execute("PRAGMA journal_mode=WAL")
        conn.execute("PRAGMA synchronous=NORMAL")
        conn.execute("PRAGMA foreign_keys=ON")
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS sparse_notes (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    note_id TEXT NOT NULL,
                    account_ids TEXT NOT NULL DEFAULT '',
                    platform TEXT NOT NULL DEFAULT '',
                    platform_name TEXT NOT NULL DEFAULT '',
                    author_name TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    body TEXT NOT NULL DEFAULT '',
                    tags TEXT NOT NULL DEFAULT '',
                    collected_at TEXT NOT NULL DEFAULT '',
                    collected_ts INTEGER NOT NULL DEFAULT 0,
                    has_image INTEGER NOT NULL DEFAULT 0,
                    has_video INTEGER NOT NULL DEFAULT 0,
                    content_kind TEXT NOT NULL DEFAULT 'text',
                    doc_hash TEXT NOT NULL DEFAULT '',
                    UNIQUE(user_id, note_id)
                );

                CREATE INDEX IF NOT EXISTS idx_sparse_notes_user
                    ON sparse_notes(user_id);
                CREATE INDEX IF NOT EXISTS idx_sparse_notes_user_time
                    ON sparse_notes(user_id, collected_ts);
                CREATE INDEX IF NOT EXISTS idx_sparse_notes_platform
                    ON sparse_notes(user_id, platform);

                CREATE VIRTUAL TABLE IF NOT EXISTS sparse_notes_fts USING fts5(
                    title,
                    body,
                    tags,
                    tokenize='unicode61 remove_diacritics 2'
                );

                CREATE TABLE IF NOT EXISTS sparse_index_meta (
                    key TEXT PRIMARY KEY,
                    value TEXT NOT NULL
                );
                """
            )
            conn.execute(
                "INSERT OR IGNORE INTO sparse_index_meta(key, value) "
                "VALUES ('schema_version', '1')"
            )

    def _tokenized(self, text: str) -> str:
        from omnibox_agent.services.bm25_search import tokenize

        return " ".join(tokenize(text or ""))

    def upsert_note(self, note: Any, result: Any | None = None) -> None:
        """Insert/replace one note from its current authoritative content."""
        body_parts: list[str] = []
        if result is not None:
            for chunk in getattr(result, "chunks", None) or []:
                if str(getattr(chunk, "source_kind", "")) not in ("body", "media"):
                    continue
                text = str(getattr(chunk, "text", "") or "").strip()
                if not _is_failed_doc(text) and text not in body_parts:
                    body_parts.append(text)
            if not body_parts:
                canonical = str(getattr(result, "canonical_text", "") or "").strip()
                if canonical:
                    body_parts.append(canonical)

        if not body_parts:
            for key in ("content", "summary"):
                text = str(getattr(note, key, "") or "").strip()
                if text:
                    body_parts.append(text)
                    break

        title = str(getattr(note, "title", "") or "").strip()
        body = "\n".join(body_parts).strip()
        tags = str(getattr(note, "tags", "") or "").strip()
        if not (title or body or tags):
            self.delete_notes(getattr(note, "user_id", ""), [getattr(note, "id", "")])
            return

        user_id = str(getattr(note, "user_id", "") or "")
        note_id = str(getattr(note, "id", "") or "")
        if not user_id or not note_id:
            return

        has_image = (
            note.has_content_images()
            if callable(getattr(note, "has_content_images", None))
            else bool(getattr(note, "images", None))
        )
        has_video = bool(getattr(note, "videos", None))
        content_kind = (
            "mixed" if has_image and has_video
            else "video" if has_video
            else "image" if has_image
            else "text"
        )
        collected_at = str(getattr(note, "collected_at", "") or "")
        digest = hashlib.sha256(
            "\x1f".join((title, body, tags, content_kind)).encode("utf-8")
        ).hexdigest()
        account_ids = ",".join(
            str(value) for value in (getattr(note, "account_ids", []) or []) if str(value)
        )

        tokenized_title = self._tokenized(title)
        tokenized_body = self._tokenized(body)
        tokenized_tags = self._tokenized(tags)

        with self._connect() as conn:
            row = conn.execute(
                "SELECT rowid FROM sparse_notes WHERE user_id=? AND note_id=?",
                (user_id, note_id),
            ).fetchone()
            values = (
                account_ids,
                str(getattr(note, "platform", "") or ""),
                str(getattr(note, "platform_name", "") or ""),
                str(getattr(note, "author_name", "") or ""),
                title,
                body,
                tags,
                collected_at,
                _collected_ts(collected_at),
                int(has_image),
                int(has_video),
                content_kind,
                digest,
            )
            if row is None:
                cur = conn.execute(
                    """
                    INSERT INTO sparse_notes(
                        user_id, note_id, account_ids, platform, platform_name,
                        author_name, title, body, tags, collected_at, collected_ts,
                        has_image, has_video, content_kind, doc_hash
                    ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (user_id, note_id, *values),
                )
                rowid = int(cur.lastrowid)
            else:
                rowid = int(row["rowid"])
                conn.execute(
                    """
                    UPDATE sparse_notes SET
                        account_ids=?, platform=?, platform_name=?, author_name=?,
                        title=?, body=?, tags=?, collected_at=?, collected_ts=?,
                        has_image=?, has_video=?, content_kind=?, doc_hash=?
                    WHERE rowid=?
                    """,
                    (*values, rowid),
                )
            conn.execute("DELETE FROM sparse_notes_fts WHERE rowid=?", (rowid,))
            conn.execute(
                "INSERT INTO sparse_notes_fts(rowid, title, body, tags) VALUES (?, ?, ?, ?)",
                (rowid, tokenized_title, tokenized_body, tokenized_tags),
            )

    def delete_notes(self, user_id: str, note_ids: Iterable[Any]) -> int:
        ids = [str(value) for value in note_ids if str(value or "").strip()]
        if not user_id or not ids:
            return 0
        deleted = 0
        with self._connect() as conn:
            for start in range(0, len(ids), 500):
                part = ids[start:start + 500]
                placeholders = ",".join("?" for _ in part)
                rows = conn.execute(
                    f"SELECT rowid FROM sparse_notes "
                    f"WHERE user_id=? AND note_id IN ({placeholders})",
                    (user_id, *part),
                ).fetchall()
                rowids = [int(row["rowid"]) for row in rows]
                if not rowids:
                    continue
                marks = ",".join("?" for _ in rowids)
                conn.execute(
                    f"DELETE FROM sparse_notes_fts WHERE rowid IN ({marks})",
                    tuple(rowids),
                )
                conn.execute(
                    f"DELETE FROM sparse_notes WHERE rowid IN ({marks})",
                    tuple(rowids),
                )
                deleted += len(rowids)
        return deleted

    def delete_by_note_ids(self, note_ids: Iterable[Any]) -> int:
        """Delete by source id when the caller does not know the tenant owner."""
        ids = [str(value) for value in note_ids if str(value or "").strip()]
        if not ids:
            return 0
        deleted = 0
        with self._connect() as conn:
            for start in range(0, len(ids), 500):
                part = ids[start:start + 500]
                placeholders = ",".join("?" for _ in part)
                rows = conn.execute(
                    f"SELECT rowid FROM sparse_notes WHERE note_id IN ({placeholders})",
                    tuple(part),
                ).fetchall()
                rowids = [int(row["rowid"]) for row in rows]
                if not rowids:
                    continue
                marks = ",".join("?" for _ in rowids)
                conn.execute(
                    f"DELETE FROM sparse_notes_fts WHERE rowid IN ({marks})",
                    tuple(rowids),
                )
                conn.execute(
                    f"DELETE FROM sparse_notes WHERE rowid IN ({marks})",
                    tuple(rowids),
                )
                deleted += len(rowids)
        return deleted

    def search(
        self,
        query: str,
        *,
        user_id: str,
        account_ids: list[str] | None = None,
        platform: str | None = None,
        time_start: datetime | None = None,
        time_end: datetime | None = None,
        author: str | None = None,
        content_kind: str | None = None,
        tags: list[str] | None = None,
        top_n: int = 60,
    ) -> list[dict]:
        """Search the FTS index with the same structured filters as Chroma."""
        from omnibox_agent.services.bm25_search import tokenize

        tokens = tokenize(query or "")
        if not user_id or not tokens:
            return []
        match = " OR ".join(
            '"' + token.replace('"', '""') + '"*'
            for token in dict.fromkeys(tokens)
        )

        conditions = ["n.user_id = ?"]
        params: list[Any] = [user_id]
        if platform:
            conditions.append("n.platform = ?")
            params.append(str(platform))
        if time_start is not None:
            conditions.append("n.collected_ts >= ?")
            params.append(_collected_ts(time_start))
        if time_end is not None:
            conditions.append("n.collected_ts > 0 AND n.collected_ts <= ?")
            params.append(_collected_ts(time_end))
        if author:
            conditions.append("lower(n.author_name) = lower(?)")
            params.append(str(author).strip())
        if content_kind in ("image", "video", "mixed"):
            if content_kind == "image":
                conditions.append("n.has_image = 1")
            elif content_kind == "video":
                conditions.append("n.has_video = 1")
            else:
                conditions.append("n.has_image = 1 AND n.has_video = 1")
        for tag in tags or []:
            value = str(tag or "").strip()
            if value:
                conditions.append("n.tags LIKE ?")
                params.append(f"%{value}%")

        params.extend([match, max(1, int(top_n))])
        sql = f"""
            SELECT n.note_id, n.title, n.collected_at, n.platform, n.platform_name,
                   bm25(sparse_notes_fts, 3.0, 1.0, 0.5) AS rank
            FROM sparse_notes_fts
            JOIN sparse_notes n ON n.rowid = sparse_notes_fts.rowid
            WHERE sparse_notes_fts MATCH ? AND {' AND '.join(conditions)}
            ORDER BY rank ASC
            LIMIT ?
        """
        # MATCH must be the first positional parameter in this statement.
        bound = [match, *params[:-2], max(1, int(top_n))]
        with self._connect() as conn:
            rows = conn.execute(sql, bound).fetchall()
        return [
            {
                "content_id": _content_id(row["note_id"]),
                "title": str(row["title"] or ""),
                "score": -float(row["rank"] or 0.0),
                "collected_at": str(row["collected_at"] or ""),
                "platform": str(row["platform"] or ""),
                "platform_name": str(row["platform_name"] or ""),
                "channel": "sparse",
            }
            for row in rows
        ]

    def stats(self, user_id: str | None = None) -> dict[str, int]:
        conditions = ""
        params: tuple[Any, ...] = ()
        if user_id:
            conditions = " WHERE user_id=?"
            params = (user_id,)
        with self._connect() as conn:
            notes = int(conn.execute(
                f"SELECT COUNT(*) FROM sparse_notes{conditions}", params
            ).fetchone()[0])
            fts = int(conn.execute("SELECT COUNT(*) FROM sparse_notes_fts").fetchone()[0])
        return {"notes": notes, "fts_rows": fts}

    def note_ids(self, user_id: str | None = None) -> set[str]:
        where = " WHERE user_id=?" if user_id else ""
        params = (user_id,) if user_id else ()
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT note_id FROM sparse_notes{where}", params
            ).fetchall()
        return {str(row["note_id"]) for row in rows}

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM sparse_notes_fts")
            conn.execute("DELETE FROM sparse_notes")


_instance: SparseIndex | None = None


def get_sparse_index() -> SparseIndex:
    global _instance
    if _instance is None:
        _instance = SparseIndex()
    return _instance


def sync_sparse_note(note: Any, result: Any | None = None,
                     store: SparseIndex | None = None) -> None:
    """Best-effort sparse sync; vector indexing must not fail because of it."""
    try:
        (store or get_sparse_index()).upsert_note(note, result)
    except Exception as exc:  # noqa: BLE001 - derived index, rebuildable
        log.warning("sparse index upsert failed for note=%s: %s",
                    getattr(note, "id", "?"), exc)


def delete_sparse_notes(user_id: str, note_ids: Iterable[Any],
                        store: SparseIndex | None = None) -> int:
    try:
        return (store or get_sparse_index()).delete_notes(user_id, note_ids)
    except Exception as exc:  # noqa: BLE001
        log.warning("sparse index delete failed for user=%s: %s", user_id, exc)
        return 0


def delete_sparse_by_note_ids(note_ids: Iterable[Any],
                              store: SparseIndex | None = None) -> int:
    try:
        return (store or get_sparse_index()).delete_by_note_ids(note_ids)
    except Exception as exc:  # noqa: BLE001
        log.warning("sparse index delete-by-note failed: %s", exc)
        return 0
