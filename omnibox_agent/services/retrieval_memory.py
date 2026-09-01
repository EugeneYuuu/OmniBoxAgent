"""P2 话题检索记忆（RAG-Agent三阶段升级方案 §19）。

用途边界（红线）：只用于候选提示、查询改写提示、排序微调；不得作为最终
事实、详情或引用来源——最终引用永远在收口层以 get_content_by_ids 在
当前用户与账户范围内重新读取（验收 #7 由结构保证 + 版本对齐双保险）。

机制：
  - 记录：QA / resume 收口成功后，记录 (user_id, 话题) → 本次 effective
    的 top content_ids 与查询词（best-effort，失败不影响主流程）；
  - 消费：
      · 候选提示 / 查询改写提示 → 检策模型的输入（近期同话题已检索的
        条目标题与检索词，帮助决策器避免重复、扩展改写方向）；
      · 排序微调 → 命中记忆的候选 rrf_score × topic_boost_factor
        （§12.2 长期记忆软加权同款模式，软信号、不硬过滤）；
  - 失效：记录时快照向量/详情双版本；读取时版本不一致（可查询状态已
    变更，可能存在已删除内容）→ 该条记忆作废，不产生提示（验收 #7）。
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Any

from omnibox_agent.core.config import get_config

log = logging.getLogger(__name__)

_TOPIC_TTL_S = 3600.0
_TOPICS_PER_USER = 16          # 每用户保留的话题数（按最近使用淘汰）
_HINT_ITEMS = 5                 # 候选提示最大条数
_HINT_QUERIES = 3               # 查询改写提示最大条数

_lock = threading.Lock()
# user_id -> {topic_norm -> {"query", "content_ids", "queries", "ts", "vv", "dv"}}
_memory: dict[str, dict[str, dict[str, Any]]] = {}


def _normalize_topic(query: str) -> str:
    from omnibox_agent.services.retrieval_loop import _normalize_query
    return _normalize_query(query)[:80]


def _keywords(query: str) -> set[str]:
    """轻量关键词集合（排序微调与话题匹配用，零 LLM）。"""
    import re
    words = re.findall(r"[\w\u4e00-\u9fff]{2,}", query or "")
    return {w.lower() for w in words}


def record_topic(user_id: str, query: str, content_ids: list) -> None:
    """收口成功后记录话题记忆（best-effort，异常只打 debug）。"""
    if not user_id or not (query or "").strip():
        return
    try:
        from omnibox_agent.services.retrieval_cache import (
            detail_version, vector_version)
        topic = _normalize_topic(query)
        if not topic:
            return
        now = time.time()
        with _lock:
            user_topics = _memory.setdefault(user_id, {})
            prev = user_topics.get(topic) or {}
            prev_queries = [q for q in (prev.get("queries") or [])
                           if q != query][:_HINT_QUERIES]
            prev_queries.insert(0, query)
            user_topics[topic] = {
                "query": query,
                "content_ids": [str(c) for c in (content_ids or [])][:20],
                "queries": prev_queries[: _HINT_QUERIES + 3],
                "ts": now,
                "vv": vector_version(user_id),
                "dv": detail_version(),
            }
            _prune_user_locked(user_topics, now)
    except Exception as e:  # noqa: BLE001 —— 记忆 best-effort，绝不阻断主流程
        log.debug("topic memory record skipped: %s", e)


def _prune_user_locked(user_topics: dict[str, dict], now: float) -> None:
    for t in [t for t, v in user_topics.items()
              if v.get("ts", 0) + _TOPIC_TTL_S < now]:
        user_topics.pop(t, None)
    if len(user_topics) > _TOPICS_PER_USER:
        oldest = sorted(user_topics.items(), key=lambda kv: kv[1].get("ts", 0))
        for t, _ in oldest[: len(user_topics) - _TOPICS_PER_USER]:
            user_topics.pop(t)


def _matching_topics(user_id: str, query: str) -> list[dict[str, Any]]:
    """版本对齐的话题命中（版本不一致 → 作废，验收 #7）。"""
    from omnibox_agent.services.retrieval_cache import (
        detail_version, vector_version)
    topic = _normalize_topic(query)
    kws = _keywords(query)
    now = time.time()
    out: list[dict[str, Any]] = []
    with _lock:
        user_topics = _memory.get(user_id) or {}
        for t, v in user_topics.items():
            if v.get("ts", 0) + _TOPIC_TTL_S < now:
                continue
            # 版本快照与当前不一致 → 可查询状态已变更，条目作废
            # （分用户版本：其他用户的摄入不作废本用户记忆，防雪崩）
            if v.get("vv") != vector_version(user_id) or v.get("dv") != detail_version():
                continue
            if t == topic or (kws and kws & _keywords(v.get("query") or "")):
                out.append(dict(v))
    out.sort(key=lambda v: v.get("ts", 0), reverse=True)
    return out[:3]


def topic_hints(user_id: str, query: str) -> dict:
    """候选提示 + 查询改写提示（决策模型输入，§19 用途边界内）。"""
    if not user_id:
        return {}
    try:
        hits = _matching_topics(user_id, query)
    except Exception as e:  # noqa: BLE001
        log.debug("topic hints skipped: %s", e)
        return {}
    if not hits:
        return {}
    queries: list[str] = []
    ids: list[str] = []
    for h in hits:
        for q in h.get("queries") or []:
            if q and q not in queries:
                queries.append(q)
        for c in h.get("content_ids") or []:
            if c not in ids:
                ids.append(c)
    return {"queries": queries[:_HINT_QUERIES], "content_ids": ids[:20]}


def topic_hit_ids(user_id: str, query: str) -> set[str]:
    """排序微调用命中集合（软信号：仅作用于候选池内已有条目）。"""
    try:
        hits = _matching_topics(user_id, query)
    except Exception as e:  # noqa: BLE001
        log.debug("topic hit ids skipped: %s", e)
        return set()
    out: set[str] = set()
    for h in hits:
        out.update(str(c) for c in h.get("content_ids") or [])
    return out


def apply_topic_boost(items: list[dict], user_id: str, query: str,
                      *, factor: float | None = None) -> int:
    """就地排序微调：命中话题记忆的候选按权威排序分 × factor。

    权威排序分 = fit_budget 实际读取的字段：有 `rerank_score` 乘它，
    否则乘 `rrf_score`——与收口层统一定序后的口径一致，避免被
    统一重算/精排覆盖（问题③修复：调用点迁至 finalize_retrieval
    统一排序之后、截断之前）。返回命中条数；只改排序分、不改成员
    （§12.2 LT 软加权同款模式）。
    """
    if factor is None:
        factor = float(get_config().retrieval_tools.topic_boost_factor)
    if not items or factor == 1.0 or not user_id:
        return 0
    hit_ids = topic_hit_ids(user_id, query)
    if not hit_ids:
        return 0
    n = 0
    for it in items:
        if str(it.get("content_id")) in hit_ids:
            if it.get("rerank_score") is not None:
                it["rerank_score"] = float(it["rerank_score"]) * factor
            else:
                it["rrf_score"] = float(it.get("rrf_score", 0.0) or 0.0) * factor
            n += 1
    if n:
        log.debug("topic memory boosted %d/%d candidates (factor=%.2f)",
                   n, len(items), factor)
    return n


def clear_topic_memory() -> None:
    """清空话题记忆（测试用）。"""
    with _lock:
        _memory.clear()


def topic_memory_size() -> int:
    with _lock:
        return sum(len(v) for v in _memory.values())
