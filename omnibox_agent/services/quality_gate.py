"""RAG 检索辅助：token 预算收口 + 查询类型判定。

v4.2（2026-08-28）：原 quality_gate（LLM judge 门控）+ refine_docs（CRAG
精炼）及配套的 judge_batch / batch_judge_sentences 判定函数已随 ask/DAG
管线整体移除——其延迟收益比不划算，相关性改由检索 rerank 精排保证。
本模块现仅保留两个仍被使用的纯工具：

  1. fit_budget —— token 预算收口（QA RetrieveStep + DAG creative_solver 用，
     按 rerank_score 优先、缺省回退 rrf_score 定序截断）
  2. is_pure_enumeration —— 纯列举/计数查询判定（QA graph 澄清快路径 /
     no_thinking 用）
"""

from __future__ import annotations

from typing import Any

from omnibox_agent.models.query import Intent


def is_pure_enumeration(perception: Any, query: str) -> bool:
    """纯列举/计数类查询判定（快路径门）。

    命中以下两类才走快路径（跳过澄清、生成 no_thinking）：
      - COUNT：计数（total_count 已由 SQL count_with_filters 给出）
      - GENERAL_LIST 且无分类/分析意图：纯列举（"我有哪些收藏"）

    显式排除需要"全量召回"的查询——它们一旦被收紧成 top-N 列举就答错：
      - want_classify（"将收藏分类/分组/整理"）
      - 分类动词（_CLASSIFY_VERBS：分类/归类/分组/盘点/梳理/整理）
      - 分析类动词（_is_analysis_query：分析/总结/偏好/趋势/对比/推荐…）
        —— 这类通常还会被复杂度分类判 complex 走 DAG 全量管线。

    注意：EXIST_CHECK 不在此列——"有没有"不能按纯列举回答（需要依赖
    检索命中的实际内容判定有/无），故不享受快路径。
    """
    if perception is None:
        return False
    intent = getattr(perception, "intent", None)
    if intent == Intent.COUNT:
        return True
    if intent != Intent.GENERAL_LIST:
        return False
    q = query or ""
    if bool(getattr(perception, "want_classify", False)):
        return False
    from omnibox_agent.services.query_understanding import (
        _CLASSIFY_VERBS, _is_analysis_query,
    )
    if _CLASSIFY_VERBS.search(q) or _is_analysis_query(q):
        return False
    return True


# ── Token budget fitting (§6) ────────────────────────────────────────────

def fit_budget(docs: list[dict], budget: int, top_k_complete: int = 1) -> list[dict]:
    """Fit docs into a token budget, sorted by relevance score.

    v4.1 §6: Top-1 always complete. Others truncated at tail if needed.
    Uses a simple char-based approximation (1 Chinese char ≈ 1.5 tokens).
    """
    if not docs:
        return []

    # Sort by relevance score descending. rerank_score 优先（RAG 两阶段检索
    # 方案 B）：精排条目按云端相关度定序；未精排条目（评论命中 / 降级回退 /
    # 非 rerank 路径）rerank_score 缺省，回退 rrf_score（RRF fusion ordering:
    # main/media primary before comment supplement）再回退 raw per-vector
    # similarity `score` —— a comment-matched note's raw similarity is often
    # higher than a primary note's, and sorting by it would let comment
    # supplements crowd out primary matches inside the token budget.
    # 注意 is not None 而非 or：relevance_score 可能为 0（相关度最低），
    # or 会误判为缺省、错误回退到 rrf_score。
    sorted_docs = sorted(
        docs,
        key=lambda d: (d.get("rerank_score")
                       if d.get("rerank_score") is not None
                       else d.get("rrf_score", d.get("score", 0.0))),
        reverse=True,
    )

    result = []
    used = 0
    for i, doc in enumerate(sorted_docs):
        content = doc.get("summary", "") or doc.get("title", "")
        char_count = len(content)
        # Rough token estimate: 1 Chinese char ≈ 1.5 tokens, 1 English word ≈ 1 token
        token_est = int(char_count * 1.2)

        if i < top_k_complete:
            # 前 top_k_complete 条无条件完整（默认 1 = 原行为，simple QA 零回归）
            result.append(doc)
            used += token_est
        elif used + token_est > budget:
            # Truncate this doc
            remaining_chars = int((budget - used) / 1.2)
            if remaining_chars > 50:  # Only include if meaningful amount left
                truncated = dict(doc)
                truncated["summary"] = content[:remaining_chars] + "..."
                result.append(truncated)
            break
        else:
            result.append(doc)
            used += token_est

    return result
