"""媒体解析结果持久化（图 / 视频的 VLM 文本）。

为什么必须有这一层：`content_items` / `content_images` 里**没有**解析文本列
（业务库归 OmniHub_server，本服务只读），而 chunk 化的前提是「媒体的正文 =
VLM 原始输出全文」。解析结果只挂在内存的 `ImageRef.parsed_text` 上时，会出现
两件致命的事：

1. 离线回灌（backfill）/ 视频补写（reindex_note）从 MySQL 重新加载笔记，
   ImageRef 一律回到 `PENDING` → **media chunk 恒为 0**（实测 117 张图产出 0 块）；
2. 换 embedding 模型要重建集合，重建只能从源恢复——解析结果不在源里，
   就等于**永久丢失**，只能重新烧一遍 VLM 调用。

所以这里用本地 SQLite 当"解析结果的权威副本"（与 `video_tasks.db` 同类）：
key 用 CDN hash（图片）/ URL hash（视频），跨笔记、跨集合重建都能复用。

三种状态：
  - `parsed`：解析成功，`text` = VLM 原文；
  - `failed`：**图片级终态失败**（下载 403 / VLM 明确报错），记一条避免同一张
    坏图被反复重试烧钱；
  - `error`：**基础设施故障**（MCP 未初始化 / 超时 / 限流 / 5xx），不当终态用，
    加载时按 pending 处理以支持重试。若把这类也写成 `failed`，一次在没起
    MCP 的环境里跑回灌，就会把全库图片永久钉死再也解析不出来。

不写 MySQL：没有写权限，也不该把解析产物塞进业务表。
"""

from __future__ import annotations

import hashlib
import logging
import sqlite3
import threading
import time
from pathlib import Path
from typing import Any

log = logging.getLogger(__name__)

_DEFAULT_DB_PATH = Path(__file__).resolve().parent.parent.parent / "data" / "media_parse_cache.db"


def media_key(url: str = "", cdn_hash: str = "") -> str:
    """缓存 key：优先 CDN hash（跨笔记去重），否则 URL 的 sha1。"""
    key = (cdn_hash or "").strip()
    if key:
        return key
    return hashlib.sha1((url or "").strip().encode("utf-8")).hexdigest()


class MediaParseCache:
    """解析文本缓存（成功存全文，失败存原因）。"""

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
                    CREATE TABLE IF NOT EXISTS media_parse_cache (
                        media_key  TEXT PRIMARY KEY,
                        kind       TEXT NOT NULL DEFAULT 'image',
                        status     TEXT NOT NULL DEFAULT 'parsed',
                        text       TEXT NOT NULL DEFAULT '',
                        reason     TEXT NOT NULL DEFAULT '',
                        url        TEXT NOT NULL DEFAULT '',
                        updated_at REAL NOT NULL DEFAULT 0
                    )
                """)
                conn.commit()
            finally:
                conn.close()


    def put(
        self,
        key: str,
        *,
        kind: str = "image",
        text: str = "",
        status: str = "parsed",
        reason: str = "",
        url: str = "",
    ) -> None:
        k = (key or "").strip()
        if not k:
            return
        with self._lock:
            conn = self._conn()
            try:
                conn.execute(
                    """INSERT INTO media_parse_cache
                           (media_key, kind, status, text, reason, url, updated_at)
                       VALUES (?, ?, ?, ?, ?, ?, ?)
                       ON CONFLICT(media_key) DO UPDATE SET
                           kind=excluded.kind, status=excluded.status,
                           text=excluded.text, reason=excluded.reason,
                           url=excluded.url, updated_at=excluded.updated_at""",
                    (k, kind, status, text or "", str(reason or "")[:300], url or "", time.time()),
                )
                conn.commit()
            finally:
                conn.close()


    def get(self, key: str) -> dict[str, Any] | None:
        k = (key or "").strip()
        if not k:
            return None
        conn = self._conn()
        try:
            row = conn.execute(
                "SELECT media_key, kind, status, text, reason, url FROM media_parse_cache "
                "WHERE media_key = ?",
                (k,),
            ).fetchone()
            return dict(row) if row else None
        finally:
            conn.close()

    def get_many(self, keys: list[str]) -> dict[str, dict[str, Any]]:
        ks = [k for k in (str(x or "").strip() for x in keys) if k]
        if not ks:
            return {}
        out: dict[str, dict[str, Any]] = {}
        conn = self._conn()
        try:
            for i in range(0, len(ks), 500):
                part = ks[i : i + 500]
                marks = ",".join("?" for _ in part)
                rows = conn.execute(
                    f"SELECT media_key, kind, status, text, reason, url "
                    f"FROM media_parse_cache WHERE media_key IN ({marks})",
                    part,
                ).fetchall()
                for r in rows:
                    out[str(r["media_key"])] = dict(r)
            return out
        finally:
            conn.close()

    def stats(self) -> dict[str, int]:
        conn = self._conn()
        try:
            rows = conn.execute(
                "SELECT status, COUNT(*) n FROM media_parse_cache GROUP BY status"
            ).fetchall()
            return {str(r["status"]): int(r["n"]) for r in rows}
        finally:
            conn.close()


_cache: MediaParseCache | None = None
_cache_lock = threading.Lock()


def get_media_cache() -> MediaParseCache:
    global _cache
    if _cache is None:
        with _cache_lock:
            if _cache is None:
                _cache = MediaParseCache()
    return _cache
