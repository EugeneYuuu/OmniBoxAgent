"""v4.1 NoteRecord loader — bridges MySQL content_items/content_images to NoteRecord.

Reads from the existing OmniHub_server MySQL database (read-only):
  - content_items: id, title, summary, platform, ..., video_url
  - content_tags:  手动 + AI 统一标签（GROUP_CONCAT 聚合成逗号分隔字符串）
  - content_images: id, content_item_id, image_url, sort_order

Maps to NoteRecord for the v4.1 ingestion pipeline.
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any

from sqlalchemy import text

from omnibox_agent.core.database import get_session
from omnibox_agent.models.note import NoteRecord, ImageRef, VideoRef, CommentRef, MediaStatus

log = logging.getLogger(__name__)


def load_note_by_id(note_id: str | int) -> NoteRecord | None:
    """Load a single note from MySQL by content_items.id.

    Returns a NoteRecord with images from content_images and video from video_url.
    Returns None if the content item doesn't exist.
    """
    session = get_session()
    try:
        try:
            session.execute(text("SET SESSION group_concat_max_len = 65535"))
        except Exception:
            pass
        row = session.execute(
            text("""
                SELECT c.id, c.title, c.summary, c.platform, c.platform_name,
                       c.author_name, c.cover, c.original_url, c.video_url,
                       c.collected_at, c.updated_at,
                       ct.tags,
                       c.account_id, a.user_id, u.user_code
                FROM content_items c
                LEFT JOIN (
                    SELECT content_item_id,
                           GROUP_CONCAT(tag_name ORDER BY tag_name SEPARATOR ',') AS tags
                    FROM content_tags
                    GROUP BY content_item_id
                ) ct ON ct.content_item_id = c.id
                JOIN platform_accounts a ON c.account_id = a.id
                JOIN users u ON a.user_id = u.id
                WHERE c.id = :cid
            """),
            {"cid": int(note_id)},
        ).fetchone()

        if row is None:
            return None

        data = dict(row._mapping)

        img_rows = session.execute(
            text("""
                SELECT id, image_url, sort_order
                FROM content_images
                WHERE content_item_id = :cid
                ORDER BY sort_order ASC
            """),
            {"cid": int(note_id)},
        ).fetchall()

        images = []
        for ir in img_rows:
            img_data = dict(ir._mapping)
            cdn_hash = _compute_cdn_hash(img_data["image_url"])
            images.append(ImageRef(
                id=str(img_data["id"]),
                url=img_data["image_url"],
                note_id=str(note_id),
                cdn_hash=cdn_hash,
            ))

        cover_url = (data.get("cover") or "").strip()
        if cover_url and not images:
            images.append(ImageRef(
                id=f"cover_{note_id}",
                url=cover_url,
                note_id=str(note_id),
                cdn_hash=_compute_cdn_hash(cover_url),
                is_cover=True,
            ))

        videos = []
        if data.get("video_url"):
            videos.append(VideoRef(
                id=f"video_{note_id}",
                url=data["video_url"],
                note_id=str(note_id),
            ))

        _apply_media_cache(images, videos)

        comments = _load_comments(int(note_id), session)

        tags = data.get("tags") or ""

        return NoteRecord(
            id=str(data["id"]),
            user_id=data.get("user_code") or str(data.get("user_id", "")),
            account_ids=[str(data.get("account_id", ""))],
            title=data.get("title") or "",
            content=data.get("summary") or "",
            summary=data.get("summary") or "",
            platform=data.get("platform") or "",
            platform_name=data.get("platform_name") or "",
            author_name=data.get("author_name") or "",
            cover_url=data.get("cover") or "",
            original_url=data.get("original_url") or "",
            collected_at=str(data.get("collected_at")) if data.get("collected_at") else "",
            tags=tags,
            images=images,
            videos=videos,
            comments=comments,
        )
    except Exception as e:
        log.error("load_note_by_id failed for %s: %s", note_id, e)
        return None
    finally:
        session.close()


def load_notes_for_user(user_id: str, account_ids: list[str]) -> list[NoteRecord]:
    """Load all notes for a user (used by backfill).

    Returns list of NoteRecord objects.
    """
    if not account_ids:
        return []

    session = get_session()
    try:
        try:
            session.execute(text("SET SESSION group_concat_max_len = 65535"))
        except Exception:
            pass
        rows = session.execute(
            text("""
                SELECT c.id, c.title, c.summary, c.platform, c.platform_name,
                       c.author_name, c.cover, c.original_url, c.video_url,
                       c.collected_at, c.updated_at,
                       ct.tags,
                       c.account_id
                FROM content_items c
                LEFT JOIN (
                    SELECT content_item_id,
                           GROUP_CONCAT(tag_name ORDER BY tag_name SEPARATOR ',') AS tags
                    FROM content_tags
                    GROUP BY content_item_id
                ) ct ON ct.content_item_id = c.id
                WHERE c.account_id IN :aids
                GROUP BY c.id
                ORDER BY c.id ASC
            """),
            {"aids": tuple(account_ids)},
        ).fetchall()

        all_note_ids = [int(row._mapping["id"]) for row in rows]
        comments_map = _load_comments_batch(all_note_ids, session)

        notes = []
        for row in rows:
            data = dict(row._mapping)
            note_id = str(data["id"])

            img_rows = session.execute(
                text("""
                    SELECT id, image_url FROM content_images
                    WHERE content_item_id = :cid ORDER BY sort_order ASC
                """),
                {"cid": data["id"]},
            ).fetchall()

            images = []
            for ir in img_rows:
                img_data = dict(ir._mapping)
                cdn_hash = _compute_cdn_hash(img_data["image_url"])
                images.append(ImageRef(
                    id=str(img_data["id"]),
                    url=img_data["image_url"],
                    note_id=note_id,
                    cdn_hash=cdn_hash,
                ))

            cover_url = (data.get("cover") or "").strip()
            if cover_url and not images:
                images.append(ImageRef(
                    id=f"cover_{note_id}",
                    url=cover_url,
                    note_id=note_id,
                    cdn_hash=_compute_cdn_hash(cover_url),
                    is_cover=True,
                ))

            videos = []
            if data.get("video_url"):
                videos.append(VideoRef(
                    id=f"video_{note_id}",
                    url=data["video_url"],
                    note_id=note_id,
                ))

            _apply_media_cache(images, videos)

            tags = data.get("tags") or ""

            notes.append(NoteRecord(
                id=note_id,
                user_id=str(user_id),
                account_ids=[str(data.get("account_id", ""))],
                title=data.get("title") or "",
                content=data.get("summary") or "",
                summary=data.get("summary") or "",
                platform=data.get("platform") or "",
                platform_name=data.get("platform_name") or "",
                author_name=data.get("author_name") or "",
                cover_url=data.get("cover") or "",
                original_url=data.get("original_url") or "",
                collected_at=str(data.get("collected_at")) if data.get("collected_at") else "",
                tags=tags,
                images=images,
                videos=videos,
                comments=comments_map.get(data["id"], []),
            ))

        return notes
    except Exception as e:
        log.error("load_notes_for_user failed: %s", e)
        return []
    finally:
        session.close()


def _load_comments(note_id: int, session) -> list[CommentRef]:
    """Load comments (top-level + one level of replies) for a single note.

    楼中楼要能被 S6 合并（§3.2「子回复并入父评论 chunk」），所以子回复必须
    进内存：只取 top-level 时，`reply_to` 永远为空，合并逻辑形同虚设。
    仍只展开一层——深层嵌套的平台本身也很少返回，且一层已覆盖绝大多数语义。
    """
    try:
        rows = session.execute(
            text("""
                SELECT comment_id, content, author_name, like_count, create_time
                FROM content_comments
                WHERE content_item_id = :cid AND parent_comment_id IS NULL
                ORDER BY sort_order ASC
            """),
            {"cid": note_id},
        ).fetchall()

        comments = []
        top_ids: list[str] = []
        for row in rows:
            d = dict(row._mapping)
            cid = str(d.get("comment_id", ""))
            if cid:
                top_ids.append(cid)
            comments.append(CommentRef(
                comment_id=cid,
                content=d.get("content") or "",
                author_name=d.get("author_name") or "",
                like_count=d.get("like_count") or 0,
                create_time=d.get("create_time") or 0,
            ))

        if top_ids:
            replies = session.execute(
                text("""
                    SELECT comment_id, content, author_name, like_count, create_time,
                           parent_comment_id
                    FROM content_comments
                    WHERE content_item_id = :cid AND parent_comment_id IN :pids
                    ORDER BY create_time ASC
                """),
                {"cid": note_id, "pids": tuple(top_ids)},
            ).fetchall()
            for row in replies:
                d = dict(row._mapping)
                comments.append(CommentRef(
                    comment_id=str(d.get("comment_id", "")),
                    content=d.get("content") or "",
                    author_name=d.get("author_name") or "",
                    like_count=d.get("like_count") or 0,
                    create_time=d.get("create_time") or 0,
                    reply_to=str(d.get("parent_comment_id") or ""),
                ))
        return comments
    except Exception as e:
        log.debug("_load_comments failed for note %s (table may not exist yet): %s", note_id, e)
        return []


def _load_comments_batch(note_ids: list[int], session) -> dict[int, list[CommentRef]]:
    """Batch-load comments (top-level + one level of replies) for multiple notes.

    Returns dict of note_id -> list of CommentRef.
    """
    if not note_ids:
        return {}
    try:
        result: dict[int, list[CommentRef]] = {}
        for i in range(0, len(note_ids), 500):
            part = note_ids[i:i + 500]
            rows = session.execute(
                text("""
                    SELECT content_item_id, comment_id, content, author_name, like_count,
                           create_time, parent_comment_id
                    FROM content_comments
                    WHERE content_item_id IN :cids
                    ORDER BY content_item_id, parent_comment_id IS NOT NULL, sort_order ASC
                """),
                {"cids": tuple(part)},
            ).fetchall()
            for row in rows:
                d = dict(row._mapping)
                cid = d["content_item_id"]
                result.setdefault(cid, []).append(CommentRef(
                    comment_id=str(d.get("comment_id", "")),
                    content=d.get("content") or "",
                    author_name=d.get("author_name") or "",
                    like_count=d.get("like_count") or 0,
                    create_time=d.get("create_time") or 0,
                    reply_to=str(d.get("parent_comment_id") or ""),
                ))
        return result
    except Exception as e:
        log.debug("_load_comments_batch failed (table may not exist yet): %s", e)
        return {}


def _apply_media_cache(images: list, videos: list) -> None:
    """把本地缓存的 VLM 解析文本挂回 ImageRef / VideoRef（批量查，不 N+1）。

    业务库里没有解析文本列，解析结果存在 `data/media_parse_cache.db`；
    不补这一步，任何「从 MySQL 重新加载 → 切分」的路径（回灌、视频补写、
    重建集合）拿到的媒体全是 pending，media chunk 直接消失。
    """
    if not images and not videos:
        return
    try:
        from omnibox_agent.services.media_cache import get_media_cache, media_key

        refs = [(obj, media_key(obj.url, getattr(obj, "cdn_hash", "") or "")) for obj in images]
        refs += [(obj, media_key(obj.url, "")) for obj in videos]
        entries = get_media_cache().get_many([k for _, k in refs])
        for obj, key in refs:
            entry = entries.get(key)
            if not entry:
                continue
            status = entry.get("status")
            if status == "parsed" and entry.get("text"):
                obj.mark_parsed(entry["text"])
            elif status == "failed":
                obj.mark_failed()
    except Exception as e:
        log.debug("_apply_media_cache failed: %s", e)


def _compute_cdn_hash(url: str) -> str:
    """Compute a hash from image URL for cross-note dedup.

    Uses the URL path (ignoring query params that may be CDN signatures)
    to identify the same underlying image across different notes.
    """
    path = url.split("?")[0].split("#")[0]
    return hashlib.md5(path.encode("utf-8")).hexdigest()
