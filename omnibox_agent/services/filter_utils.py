"""Chroma where 条件构造：向量侧与 MySQL 侧共用同一份过滤语义。

结构化过滤必须在向量侧（ChromaDB where）与词法侧（MySQL WHERE）保持一致，
本模块是唯一构造点。

Usage:
    filters = {
        "user_id": "u_xxx",
        "platform": "xhs",
        "time_start": datetime(...),
        "favorite_only": True,
        "source_kinds": ["body", "media"],
    }
    chroma_where = to_chroma_where(filters)
    # -> {"$and": [{"user_id": "u_xxx"}, {"platform": "xhs"}, ...]}

切片粒度的过滤键是 `source_kind`（body / media / comment）。旧的多向量实现用
`vec_type`（main / media / comments）表达同一件事，该字段与「每内容三条向量」
的假设一起在切片化改造中废除——不再有写入方，也就不再有消费方。

Facet handling follows Onyx/RAGFlow: structured constraints are compiled into
the index query before vector ranking, instead of being applied after recall.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any


def to_chroma_where(filters: dict[str, Any]) -> dict | None:
    """Build ChromaDB metadata where clause from a unified filters dict.

    ChromaDB where supports:
      - equality: {"field": "value"}
      - $and: [{"field": ...}, ...]
      - $gte/$lte: {"field": {"$gte": value}}
      - $in: {"field": {"$in": [...]}}

    Args:
        filters: Dict with optional keys:
            - user_id: str (user_code, tenant isolation)
            - platform: str
            - time_start / time_end: datetime
            - favorite_only: bool
            - author: str
            - content_kind: text/image/video/mixed
            - has_image / has_video: bool
            - account_ids: list[str] (stored as comma-separated string in metadata)
            - source_kind: str ("body" | "media" | "comment") 单类型过滤
            - source_kinds: list[str] 多类型过滤（$in）

    Returns:
        ChromaDB where dict, or None if no filters.
    """
    conditions: list[dict] = []

    user_id = filters.get("user_id")
    if user_id is not None:
        conditions.append({"user_id": user_id})

    platform = filters.get("platform")
    if platform:
        conditions.append({"platform": platform})

    author = str(filters.get("author") or "").strip()
    if author:
        conditions.append({"author_name_lower": author.lower()})

    content_kind = str(filters.get("content_kind") or "").strip().lower()
    if content_kind == "image":
        conditions.append({"has_image": True})
    elif content_kind == "video":
        conditions.append({"has_video": True})
    elif content_kind == "mixed":
        conditions.append({"has_image": True})
        conditions.append({"has_video": True})
    elif content_kind == "text":
        conditions.append({"has_image": False})
        conditions.append({"has_video": False})

    if filters.get("has_image") is not None:
        conditions.append({"has_image": bool(filters["has_image"])})
    if filters.get("has_video") is not None:
        conditions.append({"has_video": bool(filters["has_video"])})

    time_start = filters.get("time_start")
    if time_start:
        if isinstance(time_start, datetime):
            from omnibox_agent.services.time_filter import normalize_time_bound
            time_start = int(normalize_time_bound(time_start).timestamp())
        conditions.append({"collected_ts": {"$gte": int(time_start)}})

    time_end = filters.get("time_end")
    if time_end:
        if isinstance(time_end, datetime):
            from omnibox_agent.services.time_filter import normalize_time_bound
            time_end = int(normalize_time_bound(time_end).timestamp())
        conditions.append({"$and": [
            {"collected_ts": {"$gt": 0}},
            {"collected_ts": {"$lte": int(time_end)}},
        ]})

    source_kind = filters.get("source_kind")
    if source_kind:
        conditions.append({"source_kind": source_kind})

    source_kinds = filters.get("source_kinds")
    if source_kinds:
        conditions.append({"source_kind": {"$in": list(source_kinds)}})

    if len(conditions) == 0:
        return None
    if len(conditions) == 1:
        return conditions[0]
    return {"$and": conditions}
