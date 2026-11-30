"""RAG 检索辅助：token 预算收口 + 查询类型判定。

  1. fit_budget —— token 预算收口（QA RetrieveStep + DAG creative_solver 用，
     按组合分 combo_score = rrf_score × rerank_score 定序截断；
     rerank_score 缺省回退 rrf_score）
  2. is_pure_enumeration —— 纯列举/计数查询判定（QA graph 澄清快路径 /
     no_thinking 用）
"""

from __future__ import annotations

from typing import Any

from omnibox_agent.chunking.tokenizer import count_tokens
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



def combo_score(item: dict) -> float:
    """组合分 = rrf_score × rerank_score，收口层唯一权威排序分。

    单信号各自有无法用线性乘法修复的病灶，相乘互相纠偏：
    - rerank 在泛化 query 给无关内容打 0.9 假高（宜昌 0.8995），但该
      无关项 rrf_score 天然低（向量池排位靠后，RRF 贡献小），乘积被压；
    - RRF×sim 边界压缩（相关最低 0.444 vs 无关最高 0.406 只差 7%，
      塞尔达倒挂：双人成行 0.461 > 守护者jio 0.449），rerank_score
      的语义区分把边界拉开、倒挂纠正。
    rerank_score 缺省（评论命中 / 降级回退 / 非 rerank 路径）→ 回退
    rrf_score（再回退 raw similarity score），保持 fail-open 口径。
    注意 is not None 而非 or：rerank_score 可能为 0（相关度最低），
    or 会误判为缺省、错误回退到 rrf_score。
    """
    rs = item.get("rerank_score")
    if rs is not None:
        rrf = item.get("rrf_score")
        if rrf is None:
            rrf = item.get("score", 0.0)
        return float(rrf or 0.0) * float(rs)
    return float(item.get("rrf_score", item.get("score", 0.0)) or 0.0)



def fit_budget(
    docs: list[dict],
    budget: int,
    top_k_complete: int = 1,
    est_keys: tuple[str, ...] = ("document", "summary", "title"),
    preserve_order: bool = False,
) -> list[dict]:
    """Fit docs into a token budget, sorted by relevance score.

    v4.1 §6: Top-1 always complete. Others truncated at tail if needed.
    Uses a simple char-based approximation (1 Chinese char ≈ 1.5 tokens).

    est_keys：字符估算的文本来源。默认 `document→summary→title`
    ——`document` 是 chunk 索引的 parent 展开正文，也是 prompt 里唯一注入的
    正文字段（`context_builder` 不再二次截断），因此按它估算才准。旧默认
    `summary→title` 在正文为空、摘要为空时会把估算压到接近 0，"看似装得下"
    全部候选，导致 solve 上下文严重超发（298 案例根因）。
    """
    if not docs:
        return []

    sorted_docs = list(docs) if preserve_order else sorted(
        docs, key=combo_score, reverse=True)

    result = []
    used = 0
    for i, doc in enumerate(sorted_docs):
        key, raw = next(
            ((k, str(doc.get(k) or "")) for k in est_keys if doc.get(k)),
            ("", ""),
        )
        token_est = count_tokens(raw)

        if i < top_k_complete:
            result.append(doc)
            used += token_est
        elif used + token_est > budget:
            remaining_tokens = max(0, budget - used)
            ratio = len(raw) / max(1, token_est)
            remaining_chars = int(remaining_tokens * ratio)
            if remaining_chars > 50:
                truncated = dict(doc)
                cut = raw[:remaining_chars].rstrip()
                if cut:
                    if key == "document":
                        truncated["document"] = cut + "…"
                    elif key:
                        truncated[key] = cut + "…"
                result.append(truncated)
            break
        else:
            result.append(doc)
            used += token_est

    return result
