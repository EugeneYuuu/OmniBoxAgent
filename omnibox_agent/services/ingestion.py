"""Layer 0 入库管线：媒体解析 + 切分索引写入。

Core functions:
  - store_vectors(): 切分写入（委托 `services/chunk_index.index_note`）
  - reindex_note(): Read-modify-write critical section with per-note lock
  - parse_one_image(): Single image MCP call + summary
  - ingest_note(): Main entry point (concurrent image parse + video fire-and-forget)

向量写入只有一条路：chunk 级索引（`chunking/` 五段管线 → `chunking.indexer`）。
旧的「一篇笔记三条向量」（`{id}#main` / `#media` / `#comments`）已废除——索引
粒度是 chunk，笔记级条目由检索侧按 `parent_id` 展开重建（`chunk_retrieval`）。

Concurrency safety (v4.0 P1-4 fix):
  Both write paths share the same per-note lock:
    1. Ingestion sync path (ingest_note)
    2. Background video worker (video_enrichment_worker)
  The lock wraps the full load→mark→collect→store cycle in reindex_note.
  Expensive operations (summary LLM) happen OUTSIDE the lock.
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable

import httpx

from omnibox_agent.core.config import get_config
from omnibox_agent.models.note import ImageRef, NoteRecord, dedupe_by_cdn_hash
from omnibox_agent.services.note_lock import get_note_lock
from omnibox_agent.services.mcp_wrapper import mcp_limited_call

log = logging.getLogger(__name__)



async def store_vectors(note: NoteRecord) -> Any:
    """把一篇笔记的 chunk 索引进向量库（幂等 + 批次级全或无）。

    切分与写入的细节全在 `chunk_index.index_note`：doc_hash 判整篇未变、
    chunk_hash 判单块未变、分批 ≤16 条、失败批次整体不入库。本函数只负责
    "锁内调用 + 失败不抛"。

    MUST be called within get_note_lock(note.id) — see reindex_note.
    """
    from omnibox_agent.services.chunk_index import index_note

    res = await index_note(note)
    if res.status == "failed":
        log.warning("store_vectors: note=%s index failed reason=%s", note.id,
                    res.reason or "-")
    else:
        log.info("store_vectors: note=%s status=%s chunks=%d/%d",
                 note.id, res.status, res.indexed_chunks, res.skipped_chunks)
    return res



async def reindex_note(
    note_id: str,
    mark_done: Callable[[NoteRecord], None] | None = None,
    note_loader: Callable[[str], NoteRecord | None] | None = None,
) -> Any:
    """Read-modify-write critical section: load → mark → store.

    - Lock acquired INSIDE this function (per-note lock, shared by all write paths)
    - Expensive operations (summary LLM) must be done OUTSIDE the lock — the
      result is carried into the lock through `mark_done`（把解析文本挂回
      media 对象），这样切分器直接从 note 读到完整媒体文本，不需要再传一份
      "外部拼好的 media_text"（旧实现的 `new_media` 参数即此用途，已废除：
      它把多条媒体拼成一坨，与"每媒体一个 chunk"的索引粒度冲突）。

    Args:
        note_id: The note's ID
        mark_done: Callback to mark media as parsed (e.g. mark_video_parsed)
        note_loader: Function to load the NoteRecord from storage
    """
    async with get_note_lock(note_id):
        if note_loader:
            note = note_loader(note_id)
        else:
            note = _default_note_loader(note_id)

        if note is None:
            log.warning("reindex_note: note %s not found", note_id)
            return

        if mark_done:
            mark_done(note)

        return await store_vectors(note)


def _default_note_loader(note_id: str) -> NoteRecord | None:
    """Default note loader — loads from MySQL via note_loader.

    Called inside the async lock in reindex_note. Should be fast (just a DB
    read). Uses the shared note_loader module that queries content_items +
    content_images + content_comments.
    """
    from omnibox_agent.services.note_loader import load_note_by_id

    try:
        return load_note_by_id(note_id)
    except Exception as e:
        log.warning("Default note loader failed for %s: %s", note_id, e)
        return None



async def parse_one_image(img: ImageRef, anchor: str) -> str | None:
    """Parse a single image via vision-mcp-server + summarize if long.

    v4.1 Section 3.1:
      - MCP call to vision-mcp-server__analyze_image (param name: `image`)
      - On success: mark parsed with the **raw VLM output**, return it
      - On failure: mark failed, return None (don't block the batch)

    不做摘要：切片规范要求 media chunk 的正文 = VLM 原始输出全文（永不截断、
    不摘要），摘要会把价目表/菜品名等细节丢掉，且每张图多一次 LLM 往返。

    Download-403 fallback: 小红书等 CDN 对 vision MCP 的直接下载常返回 403
    (反爬/签名)。先尝试直传 URL（快路径）；若 MCP 返回下载失败/图片错误，
    则用带 Referer/UA 的 httpx 下载图片并转为 base64 data URI 重试——让
    403 图片也能被视觉模型解析。

    Args:
        img: ImageRef with URL and note context
        anchor: Note title (semantic anchor for summary)

    Returns:
        VLM 原始输出全文，失败返回 None。
    """
    try:
        raw = await mcp_limited_call(
            "vision-mcp-server__analyze_image",
            image=img.url,
            focus=anchor,
        )
        if raw and not raw.startswith("["):
            img.mark_parsed(raw)
            _cache_media(img, text=raw, status="parsed")
            return raw

        log.warning("parse_one_image: direct URL failed for %s: %s", img.url, str(raw)[:100])
        data_uri = await _download_image_as_data_uri(img.url)
        if not data_uri:
            log.warning("parse_one_image: image download fallback failed for %s", img.url)
            img.mark_failed()
            _cache_media(img, status="failed", reason="download_failed")
            return None

        raw2 = await mcp_limited_call(
            "vision-mcp-server__analyze_image",
            image=data_uri,
            focus=anchor,
        )
        if not raw2 or raw2.startswith("["):
            log.warning("parse_one_image: base64 retry failed for %s: %s", img.url, str(raw2)[:100])
            img.mark_failed()
            _cache_media(img, status="failed", reason="vlm_error")
            return None

        img.mark_parsed(raw2)
        _cache_media(img, text=raw2, status="parsed")
        return raw2
    except Exception as e:
        log.warning("parse_one_image failed for %s: %s", img.url, e)
        img.mark_failed()
        _cache_media(img, status="error", reason=str(e)[:120])
        return None


def _cache_media(img: Any, *, text: str = "", status: str = "parsed", reason: str = "") -> None:
    """把解析结果写进本地缓存（失败不阻断入库）。

    没有这一步，离线回灌时 ImageRef 回到 PENDING，media chunk 恒为 0；
    换模型重建集合更是直接丢光（详见 services/media_cache.py 的说明）。
    """
    try:
        from omnibox_agent.services.media_cache import get_media_cache, media_key

        key = media_key(getattr(img, "url", "") or "", getattr(img, "cdn_hash", "") or "")
        get_media_cache().put(
            key, kind="image", text=text, status=status, reason=reason,
            url=getattr(img, "url", "") or "",
        )
    except Exception as e:
        log.debug("media cache write failed: %s", e)


def _download_image_as_data_uri(url: str, max_bytes: int = 5 * 1024 * 1024) -> str | None:
    """Download an image (with browser-like headers) and return a base64 data URI.

    Some CDNs (e.g. xiaohongshu sns-webpic) block plain downloads (HTTP 403).
    Sending Referer + a mobile UA often bypasses the anti-scraping check.
    Returns None on failure or if the response is not an image.
    """
    import base64
    import mimetypes

    try:
        resp = httpx.get(
            url,
            timeout=20.0,
            follow_redirects=True,
            headers={
                "User-Agent": (
                    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_0 like Mac OS X) "
                    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.0 Mobile/15E148 Safari/604.1"
                ),
                "Referer": "https://www.xiaohongshu.com/",
                "Accept": "image/avif,image/webp,image/apng,image/*,*/*;q=0.8",
            },
        )
        if resp.status_code != 200 or not resp.content:
            return None

        content_type = resp.headers.get("Content-Type", "")
        if content_type and not content_type.startswith("image/"):
            return None
        if len(resp.content) > max_bytes:
            log.warning("parse_one_image: image too large (%d bytes), skip", len(resp.content))
            return None

        ext = mimetypes.guess_extension(content_type.split(";")[0]) or ".jpg"
        mime = content_type.split(";")[0] or "image/jpeg"
        b64 = base64.b64encode(resp.content).decode("ascii")
        return f"data:{mime};base64,{b64}"
    except Exception as e:
        log.warning("parse_one_image: download failed for %s: %s", url, e)
        return None



async def ingest_note(note: NoteRecord) -> dict[str, Any]:
    """Main ingestion entry point.

    v4.1 Section 3.1 flow:
      1. Parse images concurrently (gather + semaphore=3, single failure doesn't block)
      2. Store vectors synchronously (main + image summaries) — note immediately searchable
      3. For videos: create async tasks (fire-and-forget), don't block ingestion
      4. Video results picked up by background worker later

    Args:
        note: NoteRecord with title, content, images, videos

    Returns:
        Dict with status info: {"note_id": ..., "images_parsed": N, "videos_queued": M}
    """
    log.info("Ingesting note %s: %d images, %d videos", note.id, len(note.images), len(note.videos))

    deduped_images = dedupe_by_cdn_hash(note.images)
    if deduped_images:
        sem = asyncio.Semaphore(max(1, get_config().ingestion.media_parse_concurrency))

        async def _parse_limited(img: ImageRef) -> str | None:
            async with sem:
                return await parse_one_image(img, note.title)

        results = await asyncio.gather(*[
            _parse_limited(img) for img in deduped_images
        ])
        image_media = [r for r in results if r]
    else:
        image_media = []


    async with get_note_lock(note.id):
        index_result = await store_vectors(note)

    log.info("Note %s indexed: %d/%d images parsed",
             note.id, len(image_media), len(note.images))

    video_tasks_created = 0
    if note.videos:
        from omnibox_agent.services.video_task_store import get_video_task_store
        store = get_video_task_store()

        for vid in note.videos:
            try:
                result = await mcp_limited_call(
                    "ai-video-notes__ai_notes_create_task",
                    video_url=vid.url,
                )
                task_id = _parse_task_id(result)
                if task_id:
                    vid.task_id = task_id
                    store.save_task(
                        note_id=note.id,
                        video_id=vid.id,
                        task_id=task_id,
                        note_title=note.title,
                    )
                    video_tasks_created += 1
                    try:
                        from omnibox_agent.services.video_worker import get_video_worker
                        get_video_worker().enqueue(task_id)
                    except Exception as e:
                        log.debug("video_worker enqueue failed (non-fatal): %s", e)
            except Exception as e:
                log.warning("Failed to create video task for note %s video %s: %s",
                           note.id, vid.id, e)
                vid.mark_failed()

    return {
        "note_id": note.id,
        "images_parsed": len(image_media),
        "images_total": len(note.images),
        "videos_queued": video_tasks_created,
        "videos_total": len(note.videos),
        "index_status": getattr(index_result, "status", "unknown"),
        "index_reason": getattr(index_result, "reason", ""),
        "indexed_chunks": getattr(index_result, "indexed_chunks", 0),
        "skipped_chunks": getattr(index_result, "skipped_chunks", 0),
    }


def _parse_task_id(result: str) -> str | None:
    """Extract task_id from MCP tool result string."""
    import json
    try:
        data = json.loads(result)
        if isinstance(data, dict):
            tid = data.get("task_id") or data.get("taskId") or data.get("id")
            if tid:
                return tid
            inner = data.get("data")
            if isinstance(inner, dict):
                return inner.get("task_id") or inner.get("taskId") or inner.get("id")
    except (json.JSONDecodeError, TypeError):
        result = result.strip()
        if result and not result.startswith("[") and len(result) < 100:
            return result
    return None
