"""媒体资源专项（§2 媒体资源专项）。

选型：**文本化优先**——图/视频先经 VLM 转成文字描述，再走与正文相同的文本
embedding 路径。每条媒体的解析全文独立成一个 chunk：**不拼接、不摘要、
不截断**（旧实现四处缺陷：`"\\n".join` 拼块、LLM 摘要压缩、
`media_text[:300]` 截断，全部废除）。

检索命中 media chunk 时给的是 VLM 全文，不是摘要；原图不回看。
"""

from __future__ import annotations

from typing import Any

from omnibox_agent.chunking.types import DraftChunk, Segment

MIN_MEDIA_CHARS = 8
MAX_TRUNCATED_TAIL_CHARS = 100


def _status_value(obj: Any) -> str:
    st = getattr(obj, "status", "")
    return str(getattr(st, "value", st) or "")


def media_segments(note: Any) -> list[Segment]:
    """S1 的媒体段：每张图 / 每个视频各自一段，带 meta 供溯源。"""
    segments: list[Segment] = []
    ordinal = 0

    for img in list(getattr(note, "images", []) or []):
        status = _status_value(img)
        segments.append(Segment(
            kind="media",
            text=(getattr(img, "parsed_text", "") or "").strip(),
            ordinal=ordinal,
            meta={
                "media_kind": "image",
                "media_id": str(getattr(img, "id", "") or ""),
                "img_url": str(getattr(img, "url", "") or ""),
                "cdn_hash": str(getattr(img, "cdn_hash", "") or ""),
                "status": status or "pending",
                "parsed": status == "parsed",
            },
        ))
        ordinal += 1

    for vid in list(getattr(note, "videos", []) or []):
        status = _status_value(vid)
        segments.append(Segment(
            kind="media",
            text=(getattr(vid, "parsed_text", "") or "").strip(),
            ordinal=ordinal,
            meta={
                "media_kind": "video",
                "media_id": str(getattr(vid, "id", "") or ""),
                "video_url": str(getattr(vid, "url", "") or ""),
                "task_id": str(getattr(vid, "task_id", "") or ""),
                "status": status or "pending",
                "parsed": status == "parsed",
            },
        ))
        ordinal += 1

    return segments


def validate_media_text(
    text: str,
    *,
    seen: set[str] | None = None,
    min_chars: int = MIN_MEDIA_CHARS,
) -> tuple[bool, str]:
    """校验单条媒体解析结果是否可入库（§2「图片失败态」行）。

    重复 / 空白 / 截断的解析结果不入库，失败原因进 ingest 状态——这条对齐
    WeKnora「异常重复、空白 OCR 不入库，失败原因可查」的做法。

    Returns:
        (是否有效, 无效原因)。有效时原因为空串。
    """
    t = (text or "").strip()
    if len(t) < min_chars:
        return False, "empty_or_too_short"
    if seen is not None:
        key = _normalize_key(t)
        if key in seen:
            return False, "duplicate"
    if t.endswith(("...", "…", "……")) and len(t) > MAX_TRUNCATED_TAIL_CHARS:
        return False, "truncated"
    if len(t) > 40 and len(set(t)) <= 3:
        return False, "degenerate"
    lines = [ln.strip() for ln in t.split("\n") if ln.strip()]
    if len(lines) >= 3:
        uniq = len(set(lines))
        if uniq / len(lines) < 0.4:
            return False, "repetitive"
    return True, ""


def _normalize_key(text: str) -> str:
    return "".join(ch for ch in text.lower() if not ch.isspace())


def build_media_chunks(
    segments: list[Segment],
    *,
    min_chars: int = MIN_MEDIA_CHARS,
) -> tuple[list[DraftChunk], list[dict]]:
    """媒体段 → 媒体 chunk 草稿（每条一段，不切、不拼）。

    Returns:
        (drafts, rejected)：rejected 每项 {media_id, media_kind, reason, status}
        供 ingest 状态与 L-1 报告使用（失败必须可见，§3.3）。
    """
    drafts: list[DraftChunk] = []
    rejected: list[dict] = []
    seen: set[str] = set()

    for seg in segments:
        if seg.kind != "media":
            continue
        base = {
            "media_id": seg.meta.get("media_id", ""),
            "media_kind": seg.meta.get("media_kind", ""),
            "status": seg.meta.get("status", ""),
        }
        if not seg.meta.get("parsed", False):
            rejected.append({**base, "reason": "not_parsed"})
            continue
        ok, reason = validate_media_text(seg.text, seen=seen, min_chars=min_chars)
        if not ok:
            rejected.append({**base, "reason": reason})
            continue
        seen.add(_normalize_key(seg.text))
        drafts.append(DraftChunk(
            text=seg.text,
            source_kind="media",
            section_ordinal=seg.meta.get("anchor_ordinal", -1)
            if isinstance(seg.meta.get("anchor_ordinal"), int) else -1,
            char_range=(0, len(seg.text)),
            atomic=True,
            meta={
                "media_kind": seg.meta.get("media_kind", ""),
                "media_id": seg.meta.get("media_id", ""),
                "img_url": seg.meta.get("img_url", ""),
                "video_url": seg.meta.get("video_url", ""),
                "task_id": seg.meta.get("task_id", ""),
                "media_ordinal": seg.ordinal,
            },
        ))

    return drafts, rejected
