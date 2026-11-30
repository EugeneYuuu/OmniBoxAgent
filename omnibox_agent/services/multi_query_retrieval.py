"""P1 多查询召回聚合器与计划协议（RAG-Agent三阶段升级方案 §15）。

多查询计划（QueryPlan/PlannedSubQuery）由调用方直接构造，不存在前置
"是否分解"的判定调用——"要不要多路召回"是调用方的决策，不是本层的
工序：
  - DAG：run_variant_group 用规划器产出的 variants 构造 plan（§15.1）；
  - P2：决策模型一轮批次内发多个检索型工具调用，各自独立成池。

``retrieve_many``：base QU 深拷贝 + 合法 filters_patch → 并行未预算候选召回
（受 §10 ticket 约束，单请求峰值 ≤ max_subqueries 个 ticket）→ content_id
去重（子查询池内去重；含补检的最终去重在收口层）→ 返回**未收口**候选池。

红线（§4/§15，验收 #6/#7）：
  - 本层**不做 rerank、不做 fit_budget**——不同子查询池内的排序分不可直接
    横比（小池头部会借池内相对分反超），统一排序归收口层（finalize_retrieval
    全局 rerank / 统一重算 RRF / 保序兜底，唯一一次）；
  - **不加载详情**——详情只在收口层排序截断后加载一次（§4 顺序）；
  - 单池失败不影响其他池（验收 #4）：异常池按空池处理，整体不抛错；
  - 子查询只收紧不放宽（``sanitize_filters_patch`` 校验，§15 校验表）；
  - user_id / account_ids 从路由层注入值透传（§14 隔离缺口修复）。

合并口径：每池 mains 在前、comments 附后；跨池按 content_id 去重，主命中
代表优先于评论命中；`_pool_ranks` 累积各池内名次（收口层统一重算 RRF 用），
`_loop_round=0`（初始轮，与 P0 循环候选共享同一排名空间）。
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from omnibox_agent.core.config import get_config
from omnibox_agent.models.query import QueryUnderstandingResult
from omnibox_agent.services.ask_orchestrator import CandidatePool

log = logging.getLogger(__name__)


# ── 多查询计划协议（§15） ───────────────────────────────────────────────

@dataclass
class PlannedSubQuery:
    """单条子查询（§15）：query + priority + 只收紧的 filters_patch。"""

    id: str = ""
    query: str = ""
    priority: int = 1
    filters_patch: dict[str, Any] = field(default_factory=dict)


@dataclass
class QueryPlan:
    """多查询召回计划（§15）：original_query + ≥1 条子查询。"""

    original_query: str = ""
    subqueries: list[PlannedSubQuery] = field(default_factory=list)
    eligible: bool = False            # 计划是否生效（由构造方决定）


# ── filters_patch 只收紧校验（§15 校验表） ──────────────────────────────

# filters_patch 闭集：未列出的维度一律丢弃（§5.3 同口径的闭集原则）
_PATCH_KEYS = (
    "platform", "time_start", "time_end", "tags", "author", "content_kind",
)


def _normalize_platform(value: Any) -> str | None:
    """平台名归一到 platform code（与 QU 的 PLATFORM_ALIASES 同口径）。"""
    if not isinstance(value, str) or not value.strip():
        return None
    raw = value.strip()
    from omnibox_agent.services.query_understanding import PLATFORM_ALIASES
    return PLATFORM_ALIASES.get(raw.lower()) or PLATFORM_ALIASES.get(raw) or raw.lower()


def _parse_dt(value: Any) -> datetime | None:
    if isinstance(value, datetime):
        return value
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        return None


def sanitize_filters_patch(
    patch: Any,
    base_qu: QueryUnderstandingResult,
) -> dict[str, Any]:
    """filters_patch 只收紧校验（§15 过滤 patch 校验表）。

    - platform：可收紧——原范围为空时任取已知平台；原范围非空时必须与原值一致；
    - 时间范围：可收紧——新区间须为原区间子集（原区间为空时任取）；
    - tags：只影响 RRF tag boost，按软信号透传（不得伪装成硬过滤）；
    - limit_count / account_ids / user_id 及未知键：一律丢弃
      （limit_count 只在最终预算处解释，不可被子查询扩大）。
    """
    out: dict[str, Any] = {}
    if not isinstance(patch, dict):
        return out

    # platform —— 不得放宽原范围
    p = _normalize_platform(patch.get("platform"))
    if p:
        base_p = _normalize_platform(getattr(base_qu, "platform", None))
        if not base_p or p == base_p:
            out["platform"] = p

    # 时间 —— 新区间须为原子集
    ts = _parse_dt(patch.get("time_start"))
    te = _parse_dt(patch.get("time_end"))
    if ts or te:
        b_ts = getattr(base_qu, "time_range_start", None)
        b_te = getattr(base_qu, "time_range_end", None)
        within = True
        if ts is not None and b_ts is not None and ts < b_ts:
            within = False
        if te is not None and b_te is not None and te > b_te:
            within = False
        if ts is not None and te is not None and ts > te:
            within = False
        if within:
            if ts is not None:
                out["time_start"] = ts
            if te is not None:
                out["time_end"] = te

    # tags —— 软信号（tag boost），去空去重
    tags = patch.get("tags")
    if isinstance(tags, (list, tuple)):
        cleaned: list[str] = []
        for t in tags:
            if isinstance(t, str) and t.strip() and t.strip() not in cleaned:
                cleaned.append(t.strip())
        if cleaned:
            out["tags"] = cleaned
    elif isinstance(tags, str) and tags.strip():
        out["tags"] = [tags.strip()]

    author = str(patch.get("author") or "").strip()
    if author:
        out["author"] = author

    content_kind = str(patch.get("content_kind") or "").strip().lower()
    if content_kind in ("text", "image", "video", "mixed"):
        out["content_kind"] = content_kind

    return {k: v for k, v in out.items() if k in _PATCH_KEYS}


# ── 并行召回与合并 ──────────────────────────────────────────────────────


def _apply_filters_patch(
    qu: QueryUnderstandingResult,
    patch: dict[str, Any],
) -> QueryUnderstandingResult:
    """把已 sanitize 的 filters_patch 施加到继承后的 QU 上（只收紧）。"""
    if not patch:
        return qu
    update: dict[str, Any] = {}
    if patch.get("platform"):
        update["platform"] = patch["platform"]
    if patch.get("time_start") is not None:
        update["time_range_start"] = patch["time_start"]
    if patch.get("time_end") is not None:
        update["time_range_end"] = patch["time_end"]
    if patch.get("tags"):
        merged = list(getattr(qu, "tags", None) or [])
        for t in patch["tags"]:
            if t not in merged:
                merged.append(t)
        update["tags"] = merged
    if patch.get("author"):
        update["author"] = patch["author"]
    if patch.get("content_kind"):
        update["content_kind"] = patch["content_kind"]
    return qu.model_copy(update=update) if update else qu


def _base_eff_top_n(qu: QueryUnderstandingResult, retrieval_cfg: Any) -> int | None:
    """与 retrieve_candidates 同口径的有界截断值（eligible 查询的分支子集）。

    分解前置规则已排除时间列举与分类汇总，这里只剩：
    limit_count（用户显式条数）→ limit_count；非 explicit_limit → 不截断
    （unbounded，交由收口层门控 + token 预算）；其余 → refine_top_n。
    """
    limit_count = getattr(qu, "limit_count", None)
    if limit_count and limit_count > 0:
        return int(limit_count)
    if not getattr(qu, "explicit_limit", False):
        return None
    return int(retrieval_cfg.refine_top_n)


def merge_candidate_pools(pools: list[list[dict]]) -> list[dict]:
    """跨池合并候选（§15）：content_id 去重 + 池内名次并入 + 主命中代表优先。

    每个输入池须已按 content_id 去重（retrieve_candidates 保证）；合并顺序 =
    池顺序（mains 在前、comments 附后），重复命中把各池内名次并入既有代表
    （`_pool_ranks` 累积，供收口层统一重算 RRF）。
    """
    merged: dict[str, dict] = {}
    for pool in pools or []:
        mains = [it for it in (pool or []) if not it.get("is_comment_match")]
        comments = [it for it in (pool or []) if it.get("is_comment_match")]
        for it in mains + comments:
            cid = str(it.get("content_id"))
            rep = merged.get(cid)
            if rep is None:
                it.setdefault("_loop_round", 0)
                it.setdefault("_query_scores", [float(it.get("rrf_score") or 0.0)])
                merged[cid] = it
                continue
            rep.setdefault("_pool_ranks", []).extend(it.get("_pool_ranks") or [])
            rep.setdefault("_query_scores", []).append(
                float(it.get("rrf_score") or 0.0))
            if rep.get("is_comment_match") and not it.get("is_comment_match"):
                # 主命中代表优先于评论命中（同一内容两通道都命中时保留主命中）
                ranks = list(rep.get("_pool_ranks") or [])
                scores = list(rep.get("_query_scores") or [])
                it.setdefault("_loop_round", rep.get("_loop_round", 0))
                it["_pool_ranks"] = ranks
                it["_query_scores"] = scores
                merged[cid] = it
    return list(merged.values())


def _apply_unified_rrf_order(items: list[dict], rrf_k: int) -> list[dict]:
    """Merge query pools without discarding per-channel weighted RRF.

    ``retrieve_candidates`` has already applied vector/sparse/entity/graph/
    profile weights inside each pool. Summing those weighted contributions
    across focused queries follows Onyx's weighted reciprocal-rank fusion:
    a candidate found by several query lanes accumulates evidence, while an
    entity-only rank-0 hit does not get rewritten to the same score as a
    vector rank-0 hit.

    ``_pool_ranks`` remains a fallback for externally constructed items that
    do not carry ``_query_scores``.
    """
    def _score(it: dict) -> float:
        weighted = it.get("_query_scores") or []
        if weighted:
            return sum(float(value or 0.0) for value in weighted)
        return sum(1.0 / (rrf_k + r + 1) for r in (it.get("_pool_ranks") or []))

    for it in items:
        it["rrf_score"] = _score(it)
    mains = sorted((it for it in items if not it.get("is_comment_match")),
                   key=_score, reverse=True)
    comments = sorted((it for it in items if it.get("is_comment_match")),
                      key=_score, reverse=True)
    return mains + comments


async def retrieve_many(
    base_qu: QueryUnderstandingResult,
    plan: Any,
    account_ids: list[str],
    request_input: dict,
    retrieval_cfg: Any = None,
) -> CandidatePool:
    """多查询候选召回（§15）：返回未收口候选池，无 rerank / 无 fit_budget。

    多查询共享一次 batch embedding 和一个 Ask executor ticket。池间执行
    顺序化，避免单请求抢占多个 ticket；单池失败按空池处理，全部失败时返回
    空池，交由后续有界补检。
    """
    from omnibox_agent.agent.loop import run_blocking
    from omnibox_agent.services.ask_orchestrator import retrieve_candidates
    from omnibox_agent.services.retrieval_loop import _inherit_qu

    if retrieval_cfg is None:
        retrieval_cfg = get_config().retrieval

    subqueries = list(getattr(plan, "subqueries", None) or [])
    if not subqueries:
        return CandidatePool(items=[], recall_meta={
            "search_query": base_qu.embedding_query
            or base_qu.resolved_query or "",
            "eff_top_n": _base_eff_top_n(base_qu, retrieval_cfg),
            "time_listing": False,
            "total_count": 0,
            "limit_count": getattr(base_qu, "limit_count", None),
        })

    # priority 升序（1 最高），稳定排序保 plan 顺序
    ordered = sorted(
        enumerate(subqueries), key=lambda p: (int(getattr(p[1], "priority", 1)), p[0]))

    def _recall_all() -> tuple[list[list[dict]], list[CandidatePool]]:
        """Execute the plan in one Ask ticket.

        Query embeddings are batched once. Retrieval itself is sequential inside
        the worker so one request cannot consume several executor tickets.
        """
        from omnibox_agent.services.embedding_service import embed_texts

        queries = [str(getattr(sq, "query", "") or "") for _, sq in ordered]
        embeddings: list[list[float] | None] = [None] * len(queries)
        try:
            batch = embed_texts(queries)
            if batch and len(batch) == len(queries):
                embeddings = list(batch)
        except Exception as e:  # noqa: BLE001
            log.warning("retrieve_many batch embedding failed: %s", e)

        pools: list[list[dict]] = []
        meta_pools: list[CandidatePool] = []
        for index, (_, sq) in enumerate(ordered):
            try:
                qu = _inherit_qu(base_qu, sq.query)
                qu = _apply_filters_patch(
                    qu, getattr(sq, "filters_patch", None) or {})
                # 会话消解词已继承到 perception；保留子查询自身词面。
                ri = {**(request_input or {}), "query": sq.query}
                ri.pop("_conv_resolved_query", None)
                pool = retrieve_candidates(
                    qu,
                    account_ids,
                    ri,
                    retrieval_cfg,
                    query_emb_override=embeddings[index],
                )
                pools.append(list(pool.items or []))
                meta_pools.append(pool)
            except Exception as e:  # noqa: BLE001
                log.warning("retrieve_many subquery '%s' failed (empty pool): %s",
                            str(getattr(sq, "query", ""))[:60], e)
                pools.append([])
                meta_pools.append(CandidatePool())
        return pools, meta_pools

    pools, meta_pools = await run_blocking(_recall_all)
    items = _apply_unified_rrf_order(
        merge_candidate_pools(pools), int(retrieval_cfg.rrf_k))

    log.info("retrieve_many: %d subqueries → %d merged unique candidates",
             len(subqueries), len(items))
    primary_meta = meta_pools[0].recall_meta if meta_pools else {}
    vec_ids: set[str] = set()
    bm25_ids: set[str] = set()
    entity_ids: set[str] = set()
    graph_ids: set[str] = set()
    profile_ids: set[str] = set()
    baseline_rrf: dict[str, float] = {}
    for pool in meta_pools:
        vec_ids.update(str(x) for x in (pool.recall_meta.get("vec_ids") or []))
        bm25_ids.update(str(x) for x in (pool.recall_meta.get("bm25_ids") or []))
        entity_ids.update(str(x) for x in (pool.recall_meta.get("entity_ids") or []))
        graph_ids.update(str(x) for x in (pool.recall_meta.get("graph_ids") or []))
        profile_ids.update(str(x) for x in (pool.recall_meta.get("profile_ids") or []))
        baseline_rrf.update({
            str(key): float(value)
            for key, value in (pool.recall_meta.get("baseline_rrf") or {}).items()
        })
    return CandidatePool(items=items, recall_meta={
        "search_query": base_qu.embedding_query
        or base_qu.resolved_query or "",
        "eff_top_n": primary_meta.get(
            "eff_top_n", _base_eff_top_n(base_qu, retrieval_cfg)),
        "time_listing": bool(primary_meta.get("time_listing", False)),
        "total_count": int(primary_meta.get("total_count", len(items)) or 0),
        "limit_count": primary_meta.get(
            "limit_count", getattr(base_qu, "limit_count", None)),
        "vec_ids": vec_ids,
        "bm25_ids": bm25_ids,
        "entity_ids": entity_ids,
        "graph_ids": graph_ids,
        "profile_ids": profile_ids,
        "baseline_rrf": baseline_rrf,
        "applied_filters": primary_meta.get("applied_filters") or {},
        "filtered_listing": bool(primary_meta.get("filtered_listing", False)),
        "subqueries": [str(getattr(sq, "query", "")) for sq in subqueries],
    })
