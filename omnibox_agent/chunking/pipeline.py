"""五段管线编排（§2 S1 → S4）。

    S1 归一化 → S2 结构化 → S3 切分 → S4 上下文增强
    Segment      Section       Chunk      前缀（只进 embedding）

职责边界：
  - 这里只做"拼装 + 编号 + 加前缀"，不做任何 IO（不写库、不调 embedding、
    不调 LLM 生成摘要）——写入在 indexer.py，评测在 metrics.py。
  - 编号规则：`chunk_id = {note_id}#{kind}#{ordinal:03d}`（kind 内序号），
    `Chunk.ordinal` 是全文顺序（生成时按它排序拼接）。
"""

from __future__ import annotations

import logging
from typing import Any

from omnibox_agent.chunking import contextualize, media, normalize, structure, splitter
from omnibox_agent.chunking.tokenizer import count_tokens
from omnibox_agent.chunking.types import (
    Chunk,
    ChunkBuildResult,
    DraftChunk,
    Section,
    Segment,
)

log = logging.getLogger(__name__)

_MEDIA_SECTION_LABEL = "媒体解析"
_COMMENT_SECTION_LABEL = "评论区"


def build_chunks(note: Any, cfg: Any | None = None) -> ChunkBuildResult:
    """一篇笔记 → 全部 chunk（含前缀与 chunk_hash）。

    Args:
        note: NoteRecord（duck typing）
        cfg: ChunkingConfig；None 时读全局配置

    Returns:
        ChunkBuildResult（status=empty 表示归一化后无内容，不产 chunk、不重试）
    """
    if cfg is None:
        from omnibox_agent.core.config import get_config

        cfg = get_config().chunking

    note_id = str(getattr(note, "id", "") or "")
    warnings: list[str] = []

    segments = normalize.normalize_note(note, max_comments=int(getattr(cfg, "max_comments", 0)))
    body_seg = next((s for s in segments if s.kind == "body"), None)
    body_text = body_seg.text if body_seg else ""
    media_segs = [s for s in segments if s.kind == "media"]
    comment_segs = [s for s in segments if s.kind == "comment"]

    sections: list[Section] = structure.sections_from_text(body_text, media_segs)
    media_section_map = _media_section_map(sections)

    drafts: list[DraftChunk] = list(splitter.split_body(body_text, sections, cfg))

    media_drafts, media_rejected = media.build_media_chunks(
        media_segs,
        min_chars=int(getattr(cfg, "media_min_chars", media.MIN_MEDIA_CHARS)),
    )
    media_drafts = [
        piece
        for d in media_drafts
        for piece in (
            splitter.split_long_media(d, cfg)
            if d.meta.get("media_kind") == "video"
            else [d]
        )
    ]
    for d in media_drafts:
        key = (d.meta.get("media_kind", ""), d.meta.get("media_id", ""))
        sec_ordinal = media_section_map.get(key, -1)
        d.section_ordinal = sec_ordinal
        if 0 <= sec_ordinal < len(sections):
            d.heading = sections[sec_ordinal].heading

    comment_drafts: list[DraftChunk] = []
    for seg in comment_segs:
        comment_drafts.extend(splitter.split_comment(seg, cfg))

    limit = int(getattr(cfg, "embed_max_chunk_tokens", 2048))
    body_drafts = _enforce_max_tokens(drafts, limit)
    media_drafts = _enforce_max_tokens(media_drafts, limit)
    comment_drafts = _enforce_max_tokens(comment_drafts, limit)

    title = _note_title(segments)
    tags = _note_tags(segments)
    canonical_text = "\n\n".join(
        part for part in (_title_enhancement(title, tags), body_text) if part
    )

    chunks = _finalize(
        note_id=note_id,
        title=title,
        tags=tags,
        body_drafts=body_drafts,
        media_drafts=media_drafts,
        comment_drafts=comment_drafts,
        sections=sections,
        cfg=cfg,
    )

    stats = {
        "chunks_total": len(chunks),
        "body_chunks": sum(1 for c in chunks if c.source_kind == "body"),
        "media_chunks": sum(1 for c in chunks if c.source_kind == "media"),
        "comment_chunks": sum(1 for c in chunks if c.source_kind == "comment"),
        "tokens_total": sum(c.token_count for c in chunks),
        "body_tokens": sum(c.token_count for c in chunks if c.source_kind == "body"),
        "sections": len(sections),
        "links": len(body_seg.meta.get("links", [])) if body_seg else 0,
        "media_rejected": media_rejected,
        "overflow": sum(1 for c in chunks if c.overflow),
    }

    if not chunks:
        warnings.append("empty: 归一化后无可索引内容（空正文 / 纯 emoji / 纯标签 / 纯 URL）")
        return ChunkBuildResult(note_id=note_id, chunks=[], body_text=body_text,
                                canonical_text=canonical_text,
                                status="empty", warnings=warnings, stats=stats)

    return ChunkBuildResult(note_id=note_id, chunks=chunks, body_text=body_text,
                            canonical_text=canonical_text,
                            status="ok", warnings=warnings, stats=stats)



def _note_title(segments: list[Segment]) -> str:
    for s in segments:
        if s.kind == "title":
            return s.text
    return ""


def _note_tags(segments: list[Segment]) -> str:
    for s in segments:
        if s.kind == "title":
            return str(s.meta.get("tags", "") or "")
    return ""


def _title_enhancement(title: str, tags: str) -> str:
    return " ｜ ".join(part for part in (title.strip(), tags.strip()) if part)


def _media_section_map(sections: list[Section]) -> dict[tuple[str, str], int]:
    """(media_kind, media_id) → section ordinal（S2 挂载结果）。"""
    out: dict[tuple[str, str], int] = {}
    for sec in sections:
        for seg in sec.media:
            key = (seg.meta.get("media_kind", ""), seg.meta.get("media_id", ""))
            out[key] = sec.ordinal
    return out


def _enforce_max_tokens(drafts: list[DraftChunk], limit: int) -> list[DraftChunk]:
    """把超过 embedding 上限的块按句子边界二分（媒体整块也可在超限时二分）。"""
    if limit <= 0:
        return drafts
    out: list[DraftChunk] = []
    for d in drafts:
        if count_tokens(d.text) <= limit:
            out.append(d)
            continue
        base = d.char_range[0] if d.source_kind == "body" else 0
        for s, e, overflow in splitter.split_oversized(d.text, limit):
            out.append(DraftChunk(
                text=d.text[s:e],
                source_kind=d.source_kind,
                section_ordinal=d.section_ordinal,
                char_range=(base + s, base + e),
                heading=d.heading,
                overflow=d.overflow or overflow,
                atomic=False,
                short=d.short,
                meta=dict(d.meta),
            ))
    return out


def _finalize(
    *,
    note_id: str,
    title: str,
    tags: str,
    body_drafts: list[DraftChunk],
    media_drafts: list[DraftChunk],
    comment_drafts: list[DraftChunk],
    sections: list[Section],
    cfg: Any,
) -> list[Chunk]:
    """分配 chunk_id / ordinal，加 S4 前缀并算 chunk_hash。"""
    ordered: list[DraftChunk] = []
    ordered.extend(sorted(body_drafts, key=lambda d: d.char_range[0]))
    ordered.extend(sorted(media_drafts, key=lambda d: d.meta.get("media_ordinal", 0)))
    ordered.extend(comment_drafts)

    total = len(ordered)
    per_kind: dict[str, int] = {}
    chunks: list[Chunk] = []

    for idx, d in enumerate(ordered):
        kind_seq = per_kind.get(d.source_kind, 0)
        per_kind[d.source_kind] = kind_seq + 1

        label, heading = _section_info(d, sections)
        chunk = Chunk(
            chunk_id=f"{note_id}#{d.source_kind}#{kind_seq:03d}",
            parent_id=note_id,
            section_ordinal=d.section_ordinal,
            ordinal=idx,
            source_kind=d.source_kind,
            text=d.text,
            token_count=count_tokens(d.text),
            char_range=d.char_range,
            overflow=d.overflow,
            atomic=d.atomic,
            short=d.short,
            heading=heading,
            section_label=label,
            meta=dict(d.meta),
        )
        extra = f"标签：{tags}" if (chunk.short and tags) else ""
        chunk.context_prefix = contextualize.rule_prefix(
            title=title,
            section_label=label,
            ordinal=idx,
            total=total,
            kind=chunk.source_kind,
            extra=extra,
        )
        chunk.chunk_hash = contextualize.chunk_hash(chunk.text, chunk.context_prefix)
        chunk.meta["_total_chunks"] = total
        chunks.append(chunk)

    return chunks


def _section_info(d: DraftChunk, sections: list[Section]) -> tuple[str, str | None]:
    """渲染标签：body 用 section 标题/第 N 段；media/comment 用固定标签。"""
    if d.source_kind == "body":
        if 0 <= d.section_ordinal < len(sections):
            sec = sections[d.section_ordinal]
            return structure.section_label(sec, d.section_ordinal), sec.heading
        return "全篇", d.heading
    if d.source_kind == "media":
        heading = d.heading
        if 0 <= d.section_ordinal < len(sections):
            heading = sections[d.section_ordinal].heading
            return f"{_MEDIA_SECTION_LABEL}（{structure.section_label(sections[d.section_ordinal], d.section_ordinal)}）", heading
        return _MEDIA_SECTION_LABEL, heading
    return _COMMENT_SECTION_LABEL, None
