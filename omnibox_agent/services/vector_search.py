"""向量近邻检索：chunk 粒度命中，交给 chunk_retrieval 聚合到笔记粒度。

检索单元是 chunk（`{note_id}#{source_kind}#{ordinal}`），不是笔记——一条笔记
可能有多条 chunk 命中。本模块只负责「按过滤条件取回近邻 + 解析元数据」，
不做去重/展开：那是 `services/chunk_retrieval.py` 的职责（parent 展开需要
回取同笔记全部 chunk，属于另一次 IO，不该混在 query 里）。

过滤键是 `source_kind`（body / media / comment），旧实现的 `vec_type`
（main / media / comments）已随多向量写入一起废除。
"""

import logging
from datetime import datetime

from omnibox_agent.core.config import get_config
from omnibox_agent.services.chroma_store import query_vectors
from omnibox_agent.services.embedding_service import embed_text
from omnibox_agent.services.filter_utils import to_chroma_where

log = logging.getLogger(__name__)


def full_candidate_budget(
    user_id: str,
    source_kinds: list[str] | None = None,
    fallback: int | None = None,
    collection: str | None = None,
) -> int:
    """返回去重后的业务候选笔记数，chunk 数由 vector_fetch_n 再换算。"""
    cfg = get_config()
    if fallback is None:
        fallback = cfg.retrieval.unbounded_candidate_n
    try:
        from omnibox_agent.services.chroma_store import count_distinct_notes

        where = to_chroma_where({"user_id": user_id, "source_kinds": source_kinds or []})
        distinct = count_distinct_notes(where=where, collection=collection)
        if not distinct or distinct <= 0:
            return fallback
        return max(1, min(distinct, cfg.retrieval.retrieval_max_candidates))
    except Exception as e:
        log.warning("full_candidate_budget: count failed (user_id=%s), fallback=%d: %s",
                    user_id, fallback, e)
    return fallback


def vector_search(
    query: str,
    user_id: str,
    n_results: int = 20,
    time_start: datetime | None = None,
    time_end: datetime | None = None,
    platform: str | None = None,
    favorite_only: bool = True,
    filters: dict | None = None,
    source_kinds: list[str] | None = None,
    query_emb: list[float] | None = None,
    collection: str | None = None,
    raise_errors: bool = False,
) -> list[dict]:
    """chunk 粒度向量检索（返回原始命中，未聚合、未展开）。

    Args:
        query: Clean query text for embedding.
        user_id: user_code (str) for tenant isolation.
        n_results: 取回的 chunk 条数（笔记级预算见 `full_candidate_budget`）。
        source_kinds: 限定 chunk 来源（["body","media"] 排除评论通道）。
        query_emb: 预计算的查询向量（同 query 多通道检索复用，避免重复调
                   embedding API）；None 时内部现算。
        collection: 目标集合；None = 当前生效集合。

    Returns:
        List of dicts：chunk 级命中，含 `chunk_id / note_id / source_kind /
        ordinal / document` 与笔记级元数据（title / platform / ...）。
        调用方需经 `chunk_retrieval.aggregate_chunk_hits` 聚合到笔记粒度。
    """
    query_emb = query_emb or embed_text(query)
    if not query_emb:
        log.warning("Query embedding failed, vector search unavailable")
        return []

    if filters is None:
        filters = {
            "user_id": user_id,
            "time_start": time_start,
            "time_end": time_end,
            "platform": platform,
            "favorite_only": favorite_only,
        }

    base_filters = {k: v for k, v in filters.items() if k not in ("source_kind", "source_kinds")}
    if source_kinds:
        base_filters["source_kinds"] = source_kinds
    where_filter = to_chroma_where(base_filters)

    log.debug("Vector search: where=%s, source_kinds=%s, n_results=%d",
              where_filter, source_kinds, n_results)
    try:
        results = query_vectors(
            query_embedding=query_emb,
            n_results=max(1, int(n_results)),
            where=where_filter,
            collection=collection,
        )
    except Exception as e:
        log.error("Vector search failed: %s", e)
        if raise_errors:
            raise
        return []
    return _parse_results(results)


def _parse_results(results: dict) -> list[dict]:
    """Parse ChromaDB query results into chunk hit dicts.

    ChromaDB returns:
    {
        "ids": [["note#body#000", ...]],
        "distances": [[0.1, ...]],
        "metadatas": [[{...}, ...]],
        "documents": [["text", ...]]
    }
    """
    if not results or not results.get("ids") or not results["ids"][0]:
        return []

    ids = results["ids"][0]
    distances = results.get("distances", [[0.0] * len(ids)])[0]
    metadatas = results.get("metadatas", [[{}] * len(ids)])[0]
    documents = results.get("documents", [[""] * len(ids)])[0]

    output = []
    for i, chunk_id in enumerate(ids):
        meta = metadatas[i] if i < len(metadatas) else {}
        dist = distances[i] if i < len(distances) else 1.0
        score = 1.0 - dist

        note_id = str(meta.get("note_id") or meta.get("content_id") or "")
        content_id = meta.get("content_id") or note_id
        output.append({
            "chunk_id": str(meta.get("chunk_id") or chunk_id),
            "note_id": note_id,
            "content_id": content_id,
            "dup_of": str(meta.get("dup_of") or ""),
            "source_kind": str(meta.get("source_kind") or ""),
            "ordinal": int(meta.get("ordinal") or 0),
            "score": max(score, 0.0),
            "title": meta.get("title", ""),
            "platform": meta.get("platform", ""),
            "platform_name": meta.get("platform_name", ""),
            "author_name": meta.get("author_name", ""),
            "cover": meta.get("cover_url", ""),
            "original_url": meta.get("original_url", ""),
            "collected_at": meta.get("collected_at", ""),
            "tags": meta.get("tags", ""),
            "is_favorite": meta.get("is_favorite", True),
            "parsed": meta.get("parsed", False),
            "has_image": meta.get("has_image", False),
            "channel": "vector",
            "document": documents[i] if i < len(documents) else "",
        })

    return output
