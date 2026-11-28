"""chunk 级检索：命中 chunk → 按 parent 展开 → 笔记级条目（§2「检索侧的必要配套」）。

职责：把「向量库里的 chunk 命中」翻译成「生成侧可直接渲染的笔记条目」。

    vector_search 返回 chunk 命中（chunk_id / parent_id / ordinal / char_range）
        ↓ aggregate_chunk_hits
    按 parent_id 聚合 → 从 Chroma documents 回取同 parent 全部 chunk
        ↓
    命中块 ± 相邻块（同 source_kind）→ 按 char_range 去重 → 空隙插 "…"
        ↓
    token 上限截断 → 一条笔记一个 item（document = 展开后的正文）

三条硬约束（对应设计文档，不满足就是错）：

1. **相邻块的权威来源是 Chroma `documents`，不是重放 splitter**。源数据更新后
   重放切分会与已索引 chunk 错位、产生假孤儿（LangChain `ParentDocumentRetriever`
   的 docstore 同样存"索引时写入的 parent 副本"）。
2. **`No parent = no result`**：命中 chunk 但库内查不到任何同 parent 的 chunk
   （parent 已删 / 租户越界 / 索引被清），丢弃该命中并计 `orphan_hit`，
   不能静默返回空条目（`AutoMergingRetriever` 的 reconciliation check）。
3. **多 chunk 命中同一笔记只出一条**，块内按 `ordinal` 排序；RRF 重复累加次数
   由 `hit_count` 表达并设上限（默认 3），防单笔记刷屏。
"""

from __future__ import annotations

import logging
from typing import Iterable

from omnibox_agent.chunking.tokenizer import count_tokens

log = logging.getLogger(__name__)

DEFAULT_NEIGHBOR = 1
DEFAULT_MAX_TOKENS = 1400
MAX_RRF_HITS = 3
CHUNK_FETCH_FACTOR = 4
GAP_MARK = "…"

_stats: dict[str, int] = {"orphan_hit": 0, "expanded": 0, "notes": 0, "chunk_hits": 0}


def stats() -> dict[str, int]:
    """孤儿命中 / 展开计数（只读快照）。"""
    return dict(_stats)


def _chunking_cfg() -> "object":
    """惰性读 ChunkingConfig（避免 import 期就把配置树建起来）。"""
    try:
        from omnibox_agent.core.config import get_config

        return get_config().chunking
    except Exception:
        return {}


def vector_fetch_n(note_budget: int, cap: int) -> int:
    """笔记级候选预算 → chunk 级 `n_results`（放大 + 封顶）。

    Chroma 的 n_results 是向量条数。要覆盖 N 篇候选笔记，需要取回它们各自的
    全部 chunk，粗略按 `CHUNK_FETCH_FACTOR` 放大；再封顶避免长尾库把
    n_results 拉到几万（HNSW 检索延迟随 n_results 线性上升）。
    """
    n = int(note_budget) * CHUNK_FETCH_FACTOR
    return max(1, min(n, max(1, int(cap))))


def reset_stats() -> None:
    for k in _stats:
        _stats[k] = 0



def fetch_chunks_by_notes(
    note_ids: Iterable[str],
    collection: str | None = None,
    *,
    batch: int = 100,
) -> dict[str, list[dict]]:
    """按 note_id 取回该笔记全部 chunk（= docstore 的 parent 副本）。

    Returns:
        {note_id: [chunk dict, ...]}，每篇按 `ordinal` 升序。
    """
    ids = [str(n) for n in note_ids if str(n or "").strip()]
    if not ids:
        return {}
    from omnibox_agent.services.chroma_store import resolve_collection

    coll = resolve_collection(collection)
    out: dict[str, list[dict]] = {}
    for i in range(0, len(ids), max(1, batch)):
        part = ids[i:i + batch]
        try:
            got = coll.get(
                where={"note_id": {"$in": part}},
                include=["metadatas", "documents"],
            )
        except Exception as e:
            log.warning("chunk_retrieval: parent fetch failed for %d notes: %s", len(part), e)
            continue
        metas = got.get("metadatas") or []
        docs = got.get("documents") or []
        got_ids = got.get("ids") or []
        for j, meta in enumerate(metas):
            m = meta or {}
            nid = str(m.get("note_id") or m.get("content_id") or "")
            if not nid:
                continue
            out.setdefault(nid, []).append({
                "chunk_id": str(got_ids[j] if j < len(got_ids) else m.get("chunk_id") or ""),
                "note_id": nid,
                "source_kind": str(m.get("source_kind") or ""),
                "ordinal": int(m.get("ordinal") or 0),
                "char_start": int(m.get("char_start") or 0),
                "char_end": int(m.get("char_end") or 0),
                "text": str(docs[j] if j < len(docs) else "") or "",
            })
    for chunks in out.values():
        chunks.sort(key=lambda c: (c["ordinal"], c["chunk_id"]))
    return out


def fetch_chunks_by_ids(
    chunk_ids: Iterable[str],
    collection: str | None = None,
    *,
    batch: int = 200,
) -> list[dict]:
    """按 chunk_id 精确取回（clarify resume 重放首轮上下文用）。"""
    ids = [str(c) for c in chunk_ids if str(c or "").strip()]
    if not ids:
        return []
    from omnibox_agent.services.chroma_store import resolve_collection

    coll = resolve_collection(collection)
    out: list[dict] = []
    for i in range(0, len(ids), max(1, batch)):
        part = ids[i:i + batch]
        try:
            got = coll.get(ids=part, include=["metadatas", "documents"])
        except Exception as e:
            log.warning("chunk_retrieval: chunk refetch failed: %s", e)
            continue
        metas = got.get("metadatas") or []
        docs = got.get("documents") or []
        got_ids = got.get("ids") or []
        for j, meta in enumerate(metas):
            m = meta or {}
            out.append({
                "chunk_id": str(got_ids[j] if j < len(got_ids) else ""),
                "note_id": str(m.get("note_id") or m.get("content_id") or ""),
                "source_kind": str(m.get("source_kind") or ""),
                "ordinal": int(m.get("ordinal") or 0),
                "char_start": int(m.get("char_start") or 0),
                "char_end": int(m.get("char_end") or 0),
                "text": str(docs[j] if j < len(docs) else "") or "",
            })
    out.sort(key=lambda c: (c["note_id"], c["ordinal"]))
    return out



def expand_window(
    siblings: list[dict],
    hit_ids: Iterable[str],
    *,
    neighbor: int = DEFAULT_NEIGHBOR,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> tuple[str, list[str]]:
    """命中 chunk ± 相邻块 → 一段连续正文。

    展开规则：
      - 相邻块只取**同一 source_kind**的前后 `neighbor` 块（正文块不会把图片
        解析串进来，反之亦然）；
      - 正文块按 `char_range` 合并：重叠部分只保留一次（长文档 overlap 去重）；
        不连续处插 `GAP_MARK`，不伪装连续；
      - 命中块优先级最高，预算不够时先丢邻居、再丢尾部。

    Returns:
        (document, used_chunk_ids)
    """
    if not siblings:
        return "", []
    hit_set = {str(c) for c in hit_ids}
    by_id = {c["chunk_id"]: c for c in siblings}
    order = [c["chunk_id"] for c in siblings]

    selected: dict[str, int] = {}
    for idx, cid in enumerate(order):
        if cid not in hit_set:
            continue
        kind = by_id[cid]["source_kind"]
        selected[cid] = 0
        if neighbor <= 0:
            continue
        for step in range(1, neighbor + 1):
            for pos in (idx - step, idx + step):
                if 0 <= pos < len(order):
                    nb = order[pos]
                    if by_id[nb]["source_kind"] != kind:
                        continue
                    selected.setdefault(nb, step)

    pieces = _render_pieces(by_id, order, selected, max_tokens)
    return pieces


def _render_pieces(
    by_id: dict[str, dict],
    order: list[str],
    selected: dict[str, int],
    max_tokens: int,
) -> tuple[str, list[str]]:
    """按 source_kind 分段渲染，命中块优先占预算。"""
    hits = [c for c in order if selected.get(c) == 0]
    rest = [c for c in order if c not in hits and c in selected]

    used: list[str] = []
    budget = max(0, int(max_tokens))

    def _take(cid: str) -> bool:
        nonlocal budget
        text = (by_id[cid]["text"] or "").strip()
        if not text:
            return False
        cost = count_tokens(text)
        if cost > budget:
            return False
        budget -= cost
        used.append(cid)
        return True

    for cid in hits:
        _take(cid)
    for cid in rest:
        _take(cid)

    if not used:
        return "", []

    keep = set(used)
    body: list[dict] = []
    others: list[dict] = []
    for cid in order:
        if cid not in keep:
            continue
        c = by_id[cid]
        (body if c["source_kind"] == "body" else others).append(c)

    segments: list[str] = []
    segments.extend(_render_body(body))
    for c in others:
        segments.append((c["text"] or "").strip())
    return "\n\n".join(s for s in segments if s), used


def _render_body(chunks: list[dict]) -> list[str]:
    """正文块按 char_range 合并重叠 + 空隙插省略标记。"""
    if not chunks:
        return []
    ordered = sorted(chunks, key=lambda c: (c["char_start"], c["ordinal"]))
    out: list[str] = []
    cur_end = -1
    cur_text = ""
    for c in ordered:
        text = c["text"] or ""
        s, e = c["char_start"], c["char_end"]
        if cur_text and s >= cur_end:
            out.append(cur_text)
            if s > cur_end:
                out.append(GAP_MARK)
            cur_end, cur_text = e, text
            continue
        if not cur_text:
            cur_end, cur_text = e, text
            continue
        overlap = max(0, cur_end - s)
        if overlap < len(text):
            cur_text = cur_text + text[overlap:]
        cur_end = max(cur_end, e)
    if cur_text:
        out.append(cur_text)
    return out



def aggregate_chunk_hits(
    hits: list[dict],
    *,
    keep_top: int = 0,
    neighbor: int | None = None,
    max_tokens: int | None = None,
    collection: str | None = None,
) -> list[dict]:
    """chunk 命中列表 → 笔记级条目列表（一条笔记一条，按最高 chunk 相似度排序）。

    每个 item 在原始 chunk 元数据之上补：
      - `document`：parent 展开后的正文（唯一正文来源，生成侧只认它）
      - `hit_chunk_ids` / `hit_count`：命中块（RRF 重复累加用，上限 3）
      - `best_chunk`：最高分命中块（source_kind / ordinal 溯源）

    `neighbor` / `max_tokens` 缺省取 `cfg.chunking`（neighbor_chunks /
    context_max_tokens），调用方一般不用传。
    """
    if not hits:
        return []
    if neighbor is None or max_tokens is None:
        cfg = _chunking_cfg()
        if neighbor is None:
            neighbor = int(getattr(cfg, "neighbor_chunks", DEFAULT_NEIGHBOR))
        if max_tokens is None:
            max_tokens = int(getattr(cfg, "context_max_tokens", DEFAULT_MAX_TOKENS))
    _stats["chunk_hits"] += len(hits)

    grouped: dict[str, list[dict]] = {}
    for h in hits:
        nid = str(h.get("note_id") or h.get("content_id") or "")
        if not nid:
            continue
        grouped.setdefault(nid, []).append(h)
    if not grouped:
        return []

    siblings_map = fetch_chunks_by_notes(grouped.keys(), collection)

    items: list[dict] = []
    for nid, group in grouped.items():
        siblings = siblings_map.get(nid) or []
        if not siblings:
            _stats["orphan_hit"] += 1
            log.warning("chunk_retrieval: orphan hit dropped, note=%s chunks=%d",
                        nid, len(group))
            continue

        group.sort(key=lambda h: float(h.get("score") or 0.0), reverse=True)
        best = group[0]
        hit_ids = [str(h.get("chunk_id") or "") for h in group if h.get("chunk_id")]
        sibling_by_id = {
            str(chunk.get("chunk_id") or ""): chunk
            for chunk in siblings
            if chunk.get("chunk_id")
        }
        matched_ids = [
            chunk_id
            for chunk_id in hit_ids
            if chunk_id in sibling_by_id
        ]
        document, used = expand_window(
            siblings, hit_ids, neighbor=neighbor, max_tokens=max_tokens,
        )
        if not document:
            _stats["orphan_hit"] += 1
            continue

        item = dict(best)
        item["document"] = document
        item["hit_chunk_ids"] = used or hit_ids
        matched_unique = sorted(set(matched_ids))
        item["matched_chunk_ids"] = matched_unique
        item["used_chunk_ids"] = sorted(set(used or hit_ids))
        item["matched_chunks"] = [
            {
                "chunk_id": chunk_id,
                "text": sibling_by_id[chunk_id].get("text") or "",
                "source_kind": sibling_by_id[chunk_id].get("source_kind") or "",
                "ordinal": sibling_by_id[chunk_id].get("ordinal") or 0,
            }
            for chunk_id in matched_unique
        ]
        item["hit_count"] = min(max(1, len(matched_unique)), MAX_RRF_HITS)
        item["best_chunk"] = {
            "chunk_id": best.get("chunk_id", ""),
            "source_kind": best.get("source_kind", ""),
            "ordinal": best.get("ordinal", 0),
        }
        items.append(item)

    items.sort(key=lambda x: float(x.get("score") or 0.0), reverse=True)
    _stats["notes"] += len(items)
    _stats["expanded"] += 1
    if keep_top and keep_top > 0:
        items = items[:keep_top]
    return items


def render_documents_by_chunk_ids(
    chunk_ids: Iterable[str],
    *,
    collection: str | None = None,
    max_tokens: int = DEFAULT_MAX_TOKENS,
) -> dict[str, str]:
    """按 chunk id 集合重建各笔记的展开正文（clarify resume 用）。

    首轮快照只存 `hit_chunk_ids`（= 展开时实际用到的块，含命中块与相邻块），
    resume 时按 id 从索引取回原文重渲染——保证续接上下文与首轮一致，同时
    不让 draft 快照背上整段正文。
    """
    rows = fetch_chunks_by_ids(chunk_ids, collection)
    grouped: dict[str, list[dict]] = {}
    for c in rows:
        grouped.setdefault(c["note_id"], []).append(c)
    out: dict[str, str] = {}
    for nid, chunks in grouped.items():
        chunks.sort(key=lambda c: (c["ordinal"], c["chunk_id"]))
        by_id = {c["chunk_id"]: c for c in chunks}
        order = [c["chunk_id"] for c in chunks]
        doc, _used = _render_pieces(by_id, order, {cid: 0 for cid in order}, max_tokens)
        if doc:
            out[nid] = doc
    return out
