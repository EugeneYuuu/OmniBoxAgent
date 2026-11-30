"""Tenant-scoped entity index for exact social-content retrieval.

This is deliberately a small derived index rather than a full graph database.
It follows LightRAG's useful first step: entities are indexed separately and
can be queried without forcing all semantics through dense vectors. Relations
and multi-hop expansion are a later layer.
"""

from __future__ import annotations

import json
import logging
import re
import sqlite3
from datetime import datetime
from pathlib import Path
from typing import Any, Iterable

log = logging.getLogger(__name__)

_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "retrieval_entities.db"
_NORMALIZE_RE = re.compile(r"[\s#，。！？、；：,.!?;:（）()【】\[\]《》<>\"'“”‘’/\\|_-]+")
_LOCATION_RE = re.compile(r"📍\s*([^#\n]{2,60})")
_WORK_RE = re.compile(r"《([^》]{1,50})》")
_PLACE_RE = re.compile(
    r"([\u4e00-\u9fffA-Za-z0-9·]{2,24}"
    r"(?:咖啡店|咖啡馆|餐厅|饭店|酒店|民宿|公园|景区|博物馆|商场|大学|书店|医院|公司))"
)
_LATIN_ENTITY_RE = re.compile(r"\b([A-Z][A-Za-z0-9+.-]{1,30})\b")


def normalize_entity(value: Any) -> str:
    return _NORMALIZE_RE.sub("", str(value or "").lower())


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


def extract_note_entities(note: Any) -> list[dict]:
    """Extract explicit names from tags, metadata and common note structure."""
    rows: list[dict] = []
    seen: set[tuple[str, str]] = set()

    def add(raw: Any, entity_type: str, source_kind: str = "metadata") -> None:
        value = str(raw or "").strip(" \t\r\n#，。！？、；：,.!?;:")
        normalized = normalize_entity(value)
        if len(normalized) < 2 or len(normalized) > 80:
            return
        key = (normalized, entity_type)
        if key in seen:
            return
        seen.add(key)
        rows.append({
            "raw_name": value,
            "normalized_name": normalized,
            "entity_type": entity_type,
            "source_kind": source_kind,
        })

    add(getattr(note, "author_name", ""), "author")

    tags_raw = str(getattr(note, "tags", "") or "")
    try:
        parsed = json.loads(tags_raw)
        tags = parsed if isinstance(parsed, list) else []
    except (TypeError, ValueError):
        tags = re.split(r"[,，#\s]+", tags_raw)
    for tag in tags or []:
        add(tag, "tag", "tag")

    texts = [
        str(getattr(note, "title", "") or ""),
        str(getattr(note, "content", "") or ""),
        str(getattr(note, "summary", "") or ""),
    ]
    for image in getattr(note, "images", None) or []:
        texts.append(str(getattr(image, "parsed_text", "") or ""))
    for video in getattr(note, "videos", None) or []:
        texts.append(str(getattr(video, "parsed_text", "") or ""))
    text = "\n".join(value for value in texts if value)

    for match in _LOCATION_RE.finditer(text):
        add(match.group(1), "location", "structure")
    for match in _WORK_RE.finditer(text):
        add(match.group(1), "work", "structure")
    for match in _PLACE_RE.finditer(text):
        add(match.group(1), "place", "structure")
    for match in _LATIN_ENTITY_RE.finditer(text):
        add(match.group(1), "term", "structure")
    return rows


def extract_query_entities(values: Iterable[Any], query: str = "") -> list[str]:
    """Use model-provided entities first, then explicit quoted/suffixed names."""
    out: list[str] = []
    seen: set[str] = set()
    for value in values or []:
        normalized = normalize_entity(value)
        if normalized and normalized not in seen:
            seen.add(normalized)
            out.append(str(value).strip())
    if not out:
        patterns = [r"#([^#\s]{2,30})", r"《([^》]{1,50})》"]
        patterns += [_PLACE_RE.pattern, _LATIN_ENTITY_RE.pattern]
        for pattern in patterns:
            for match in re.finditer(pattern, query or ""):
                value = match.group(1)
                normalized = normalize_entity(value)
                if normalized and normalized not in seen:
                    seen.add(normalized)
                    out.append(value)
    return out[:12]


class EntityIndex:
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
        return conn

    def _ensure_schema(self) -> None:
        with self._connect() as conn:
            conn.executescript(
                """
                CREATE TABLE IF NOT EXISTS content_entities (
                    rowid INTEGER PRIMARY KEY AUTOINCREMENT,
                    user_id TEXT NOT NULL,
                    note_id TEXT NOT NULL,
                    entity_type TEXT NOT NULL,
                    raw_name TEXT NOT NULL,
                    normalized_name TEXT NOT NULL,
                    confidence REAL NOT NULL DEFAULT 1.0,
                    source_kind TEXT NOT NULL DEFAULT 'metadata',
                    platform TEXT NOT NULL DEFAULT '',
                    platform_name TEXT NOT NULL DEFAULT '',
                    author_name TEXT NOT NULL DEFAULT '',
                    title TEXT NOT NULL DEFAULT '',
                    collected_ts INTEGER NOT NULL DEFAULT 0,
                    has_image INTEGER NOT NULL DEFAULT 0,
                    has_video INTEGER NOT NULL DEFAULT 0,
                    UNIQUE(user_id, note_id, entity_type, normalized_name)
                );
                CREATE INDEX IF NOT EXISTS idx_entities_lookup
                    ON content_entities(user_id, normalized_name);
                CREATE INDEX IF NOT EXISTS idx_entities_note
                    ON content_entities(user_id, note_id);
                """
            )

    def upsert_note(self, note: Any) -> int:
        user_id = str(getattr(note, "user_id", "") or "")
        note_id = str(getattr(note, "id", "") or "")
        if not user_id or not note_id:
            return 0
        entities = extract_note_entities(note)
        platform = str(getattr(note, "platform", "") or "")
        platform_name = str(getattr(note, "platform_name", "") or "")
        author_name = str(getattr(note, "author_name", "") or "")
        title = str(getattr(note, "title", "") or "")
        collected_ts = _collected_ts(getattr(note, "collected_at", ""))
        has_image = int(
            note.has_content_images()
            if callable(getattr(note, "has_content_images", None))
            else bool(getattr(note, "images", None))
        )
        has_video = int(bool(getattr(note, "videos", None)))
        with self._connect() as conn:
            conn.execute(
                "DELETE FROM content_entities WHERE user_id=? AND note_id=?",
                (user_id, note_id),
            )
            conn.executemany(
                """
                INSERT OR IGNORE INTO content_entities(
                    user_id, note_id, entity_type, raw_name, normalized_name,
                    confidence, source_kind, platform, platform_name, author_name,
                    title, collected_ts, has_image, has_video
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                [
                    (
                        user_id, note_id, row["entity_type"], row["raw_name"],
                        row["normalized_name"], 1.0, row["source_kind"],
                        platform, platform_name, author_name, title,
                        collected_ts, has_image, has_video,
                    )
                    for row in entities
                ],
            )
        return len(entities)

    def delete_notes(self, user_id: str, note_ids: Iterable[Any]) -> int:
        ids = [str(value) for value in note_ids if str(value or "").strip()]
        if not user_id or not ids:
            return 0
        deleted = 0
        with self._connect() as conn:
            for start in range(0, len(ids), 500):
                part = ids[start:start + 500]
                marks = ",".join("?" for _ in part)
                cur = conn.execute(
                    f"DELETE FROM content_entities "
                    f"WHERE user_id=? AND note_id IN ({marks})",
                    (user_id, *part),
                )
                deleted += max(0, int(cur.rowcount))
        return deleted

    def delete_by_note_ids(self, note_ids: Iterable[Any]) -> int:
        ids = [str(value) for value in note_ids if str(value or "").strip()]
        if not ids:
            return 0
        deleted = 0
        with self._connect() as conn:
            for start in range(0, len(ids), 500):
                part = ids[start:start + 500]
                marks = ",".join("?" for _ in part)
                cur = conn.execute(
                    f"DELETE FROM content_entities WHERE note_id IN ({marks})",
                    tuple(part),
                )
                deleted += max(0, int(cur.rowcount))
        return deleted

    def search(
        self,
        names: Iterable[Any],
        *,
        user_id: str,
        platform: str | None = None,
        time_start: datetime | None = None,
        time_end: datetime | None = None,
        author: str | None = None,
        content_kind: str | None = None,
        top_n: int = 30,
    ) -> list[dict]:
        normalized = [
            normalize_entity(value) for value in names or [] if normalize_entity(value)
        ]
        if not user_id or not normalized:
            return []
        placeholders = ",".join("?" for _ in normalized)
        conditions = [
            "user_id=?",
            f"normalized_name IN ({placeholders})",
        ]
        params: list[Any] = [user_id, *normalized]
        if platform:
            conditions.append("platform=?")
            params.append(platform)
        if time_start is not None:
            conditions.append("collected_ts>=?")
            params.append(_collected_ts(time_start))
        if time_end is not None:
            conditions.append("collected_ts>0 AND collected_ts<=?")
            params.append(_collected_ts(time_end))
        if author:
            conditions.append("lower(author_name)=lower(?)")
            params.append(author)
        if content_kind == "image":
            conditions.append("has_image=1")
        elif content_kind == "video":
            conditions.append("has_video=1")
        elif content_kind == "mixed":
            conditions.append("has_image=1 AND has_video=1")
        elif content_kind == "text":
            conditions.append("has_image=0 AND has_video=0")
        params.append(max(1, int(top_n)))
        sql = f"""
            SELECT note_id, title, platform, platform_name,
                   COUNT(DISTINCT normalized_name) AS matched_entities,
                   GROUP_CONCAT(DISTINCT raw_name) AS matched_names
            FROM content_entities
            WHERE {' AND '.join(conditions)}
            GROUP BY user_id, note_id
            ORDER BY matched_entities DESC, note_id DESC
            LIMIT ?
        """
        with self._connect() as conn:
            rows = conn.execute(sql, params).fetchall()
        out = []
        for row in rows:
            note_id = str(row["note_id"])
            out.append({
                "content_id": int(note_id) if note_id.lstrip("-").isdigit() else note_id,
                "title": str(row["title"] or ""),
                "score": float(row["matched_entities"] or 0),
                "platform": str(row["platform"] or ""),
                "platform_name": str(row["platform_name"] or ""),
                "matched_entities": str(row["matched_names"] or "").split(","),
                "channel": "entity",
            })
        return out

    def related_notes(
        self,
        seed_note_ids: Iterable[Any],
        *,
        user_id: str,
        platform: str | None = None,
        author: str | None = None,
        content_kind: str | None = None,
        entity_names: Iterable[Any] | None = None,
        top_n: int = 30,
    ) -> list[dict]:
        """One-hop expansion over shared entities (LightRAG local mode).

        Seed notes establish the entities. Other notes sharing those entities
        are graph neighbors; seed notes themselves are excluded so the graph
        lane adds evidence rather than repeating vector/entity results.
        """
        seeds = [str(value) for value in seed_note_ids if str(value or "").strip()]
        if not user_id or not seeds:
            return []
        marks = ",".join("?" for _ in seeds)
        with self._connect() as conn:
            explicit_names = [
                normalize_entity(value) for value in (entity_names or [])
                if normalize_entity(value)
            ]
            if explicit_names:
                names = list(dict.fromkeys(explicit_names))
            else:
                entity_rows = conn.execute(
                    f"SELECT DISTINCT normalized_name FROM content_entities "
                    f"WHERE user_id=? AND note_id IN ({marks})",
                    (user_id, *seeds),
                ).fetchall()
                names = [str(row["normalized_name"]) for row in entity_rows]
            if not names:
                return []
            name_marks = ",".join("?" for _ in names)
            conditions = [
                "user_id=?",
                f"normalized_name IN ({name_marks})",
                f"note_id NOT IN ({marks})",
            ]
            params: list[Any] = [user_id, *names, *seeds]
            if platform:
                conditions.append("platform=?")
                params.append(platform)
            if author:
                conditions.append("lower(author_name)=lower(?)")
                params.append(author)
            if content_kind == "image":
                conditions.append("has_image=1")
            elif content_kind == "video":
                conditions.append("has_video=1")
            elif content_kind == "mixed":
                conditions.append("has_image=1 AND has_video=1")
            elif content_kind == "text":
                conditions.append("has_image=0 AND has_video=0")
            params.append(max(1, int(top_n)))
            rows = conn.execute(
                f"""
                SELECT note_id, title, platform, platform_name,
                       COUNT(DISTINCT normalized_name) AS shared_entities,
                       GROUP_CONCAT(DISTINCT raw_name) AS matched_names
                FROM content_entities
                WHERE {' AND '.join(conditions)}
                GROUP BY user_id, note_id
                ORDER BY shared_entities DESC, note_id DESC
                LIMIT ?
                """,
                params,
            ).fetchall()
        return [
            {
                "content_id": (
                    int(row["note_id"])
                    if str(row["note_id"]).lstrip("-").isdigit()
                    else str(row["note_id"])
                ),
                "title": str(row["title"] or ""),
                "score": float(row["shared_entities"] or 0),
                "platform": str(row["platform"] or ""),
                "platform_name": str(row["platform_name"] or ""),
                "matched_entities": str(row["matched_names"] or "").split(","),
                "channel": "graph",
            }
            for row in rows
        ]

    def stats(self, user_id: str | None = None) -> dict[str, int]:
        where = " WHERE user_id=?" if user_id else ""
        params = (user_id,) if user_id else ()
        with self._connect() as conn:
            notes = int(conn.execute(
                f"SELECT COUNT(DISTINCT note_id) FROM content_entities{where}", params
            ).fetchone()[0])
            entities = int(conn.execute(
                f"SELECT COUNT(*) FROM content_entities{where}", params
            ).fetchone()[0])
        return {"notes": notes, "entities": entities}

    def note_ids(self, user_id: str | None = None) -> set[str]:
        where = " WHERE user_id=?" if user_id else ""
        params = (user_id,) if user_id else ()
        with self._connect() as conn:
            rows = conn.execute(
                f"SELECT DISTINCT note_id FROM content_entities{where}", params
            ).fetchall()
        return {str(row["note_id"]) for row in rows}

    def clear(self) -> None:
        with self._connect() as conn:
            conn.execute("DELETE FROM content_entities")


_instance: EntityIndex | None = None


def get_entity_index() -> EntityIndex:
    global _instance
    if _instance is None:
        _instance = EntityIndex()
    return _instance


def sync_entity_note(note: Any, store: EntityIndex | None = None) -> None:
    try:
        (store or get_entity_index()).upsert_note(note)
    except Exception as exc:  # noqa: BLE001
        log.warning("entity index upsert failed for note=%s: %s",
                    getattr(note, "id", "?"), exc)


def delete_entity_by_note_ids(note_ids: Iterable[Any],
                              store: EntityIndex | None = None) -> int:
    try:
        return (store or get_entity_index()).delete_by_note_ids(note_ids)
    except Exception as exc:  # noqa: BLE001
        log.warning("entity index delete failed: %s", exc)
        return 0
