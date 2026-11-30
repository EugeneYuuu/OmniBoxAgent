"""Lightweight graph retrieval lane using the entity index.

LightRAG distinguishes local entity-centric retrieval, global thematic
retrieval and their hybrid. This implementation provides the useful local lane:
exact query entities seed notes; shared entities expand one hop to related
notes. Broad synthesis questions still use the existing vector/BM25/rerank
pipeline.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

_GRAPH_QUERY_RE = re.compile(
    r"对比|比较|关联|相关|共同|都提到|一起|路线|规划|跨笔记|"
    r"这些.*之间|哪些.*都|综合|汇总|整理|怎么选|哪个好|区别|差异"
)


def should_use_graph(query: str, qu: Any = None) -> bool:
    if getattr(qu, "time_range_start", None) or getattr(qu, "time_range_end", None):
        return False
    if getattr(qu, "want_classify", False):
        return True
    if bool(_GRAPH_QUERY_RE.search(query or "")):
        return True
    return False


def expand_graph(
    seed_results: Iterable[dict],
    *,
    query: str,
    qu: Any,
    user_id: str,
    platform: str | None = None,
    top_n: int = 20,
) -> list[dict]:
    if not should_use_graph(query, qu):
        return []
    seeds = [
        item.get("content_id")
        for item in seed_results or []
        if item.get("content_id") is not None
    ][:12]
    if not seeds:
        return []
    matched_names = [
        name
        for item in seed_results or []
        for name in (item.get("matched_entities") or [])
        if str(name).strip()
    ]
    from omnibox_agent.services.entity_index import get_entity_index

    return get_entity_index().related_notes(
        seeds,
        user_id=user_id,
        platform=platform,
        author=getattr(qu, "author", None),
        content_kind=getattr(qu, "content_kind", None),
        entity_names=matched_names,
        top_n=top_n,
    )
