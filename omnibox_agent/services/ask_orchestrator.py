"""Ask Orchestrator: vector-first retrieval + RRF scoring + system prompt building.

Core flow:
  Query Understanding -> Structured Filtering -> Vector Search (embedding)
  -> RRF Scoring (tag boost + freshness) -> Prompt Assembly
"""

import json
import logging
import math
import re
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any

from omnibox_agent.core.config import get_config
from omnibox_agent.models.query import Intent, QueryUnderstandingResult
from omnibox_agent.services.vector_search import vector_search
from omnibox_agent.services.context_builder import (
    _parse_tags,
    build_system_prompt as _build_system_prompt,
)

from omnibox_agent.services.retrieval_store import (
    count_with_filters,
    count_with_filters_checked,
    get_content_by_ids,
    list_content_by_filters,
)
from omnibox_agent.services.quality_gate import combo_score
from omnibox_agent.chunking.tokenizer import count_tokens
from omnibox_agent.services.time_filter import (
    filter_items_by_time,
    has_explicit_time_window,
    normalize_time_bound,
)

log = logging.getLogger(__name__)

CST = timezone(timedelta(hours=8))

_COLLECTION_GENERIC_WORDS = {
    "收藏", "内容", "干货", "最近", "最新", "近期", "新收藏",
    "今天", "昨天", "前天", "本周", "这周", "上周", "本月",
    "上月", "这个月", "上个月", "一周", "一个月", "几天",
    "多少", "几条", "几个", "哪些", "有什么", "数量",
}


def _has_meaningful_topic(qu_result: Any) -> bool:
    """时间列举类查询是否带实质主题词。

    只检 keywords：若全部命中"收藏/时间/数量"这类泛化词，视为纯时间列举。
    """
    kws = {(w or "").strip() for w in (getattr(qu_result, "keywords", None) or [])}
    kws.discard("")
    if not kws:
        return False
    return any(w not in _COLLECTION_GENERIC_WORDS for w in kws)


def _meaningful_keywords(qu_result: Any) -> list[str]:
    return [
        str(word).strip()
        for word in (getattr(qu_result, "keywords", None) or [])
        if str(word).strip() and str(word).strip() not in _COLLECTION_GENERIC_WORDS
    ]


_FILTERED_LIST_RE = re.compile(
    r"都有哪些|有哪些|有什么|收藏了?什么|收藏了?哪些|列一下|列出|"
    r"看看[^，。！？]{0,12}(?:收藏|内容)"
)
_LISTING_FILTER_WORDS = {
    "我", "我的", "收藏", "内容", "东西", "视频", "短视频", "音视频",
    "笔记", "帖子",
    "全部", "所有", "一些", "都有", "哪些", "什么", "几", "条",
    "最近", "一周", "这周", "本周", "本月", "上个月", "今天", "昨天",
}


def _has_meaningful_filtered_topic(qu_result: Any) -> bool:
    """Whether a filtered listing still carries a real semantic topic."""
    generic = set(_LISTING_FILTER_WORDS)
    try:
        from omnibox_agent.services.query_understanding import PLATFORM_ALIASES
        generic.update(str(k).lower() for k in PLATFORM_ALIASES)
        generic.update(str(v).lower() for v in PLATFORM_ALIASES.values())
    except Exception:
        pass
    for word in getattr(qu_result, "keywords", None) or []:
        value = str(word).strip().lower()
        if not value or value in generic:
            continue
        residual = value
        for term in sorted(generic, key=len, reverse=True):
            if term:
                residual = residual.replace(term, "")
        if residual:
            return True
    return False


def _should_use_filtered_listing(
    query: str,
    qu_result: QueryUnderstandingResult,
) -> bool:
    has_filter = bool(qu_result.platform) or has_explicit_time_window(qu_result)
    if not has_filter or getattr(qu_result, "tags", None):
        return False
    if _has_meaningful_filtered_topic(qu_result):
        return False
    return (
        qu_result.intent == Intent.GENERAL_LIST
        or bool(_FILTERED_LIST_RE.search(query or ""))
    )


def rerank_skip_reason(
    candidates: list[dict],
    query: str,
    cfg: Any,
    *,
    intent: Intent | None = None,
    time_listing: bool = False,
    want_classify: bool = False,
) -> str:
    """Return a deterministic skip reason, or ``""`` when rerank may run."""
    if not cfg.rerank_enabled:
        return "disabled"
    if not cfg.rerank_api_key:
        return "missing_api_key"
    if intent in (Intent.COUNT, Intent.EXIST_CHECK):
        return "count_or_exist"
    if time_listing:
        return "time_listing"
    if want_classify:
        return "classification"
    if not str(query or "").strip():
        return "empty_query"
    if count_tokens(query) > 300:
        return "query_too_long"
    mains = [
        item for item in (candidates or [])
        if not item.get("is_comment_match")
    ]
    if len(mains) <= 1:
        return "not_enough_main_candidates"
    return ""



from omnibox_agent.agent.context import RetrievalOutput


def _enrich_fused_items(fused: list[dict], content_map: dict[int, dict]) -> None:
    """就地富化 fused item：补 summary/content，并在正文缺失时用 MySQL summary 兜底。

    - summary/content：来自 MySQL detail（str/int 双key 回退，BadCase#4 根因一）。
    - document 兜底：正文的唯一权威来源是 chunk 索引（`document` = parent 展开
      后的正文，见 `chunk_retrieval.aggregate_chunk_hits`）；MySQL
      `content_items` 无正文字段。当某条目正文缺失（索引未写 document /
      parent 展开为空）时，用 MySQL summary 充作 document，保证下游（DAG
      sub_agent 读 document、QA 渲染）的正文字段恒非空。
    """
    for item in fused:
        cid = item.get("content_id")
        detail = content_map.get(cid)
        if detail is None and isinstance(cid, str) and cid.isdigit():
            detail = content_map.get(int(cid))
        if not detail:
            continue
        summary = detail.get("summary", "") or ""
        item.setdefault("summary", summary)
        item.setdefault("content", summary)
        if not (item.get("document") or "").strip() and summary:
            item["document"] = summary


def _filter_existing_retrieval_items(
    items: list[dict],
    content_map: dict[int, dict],
) -> tuple[list[dict], int]:
    valid_ids = set(content_map.keys())
    kept = [
        item
        for item in items
        if _cid_key(item.get("content_id")) in valid_ids
    ]
    dropped = len(items) - len(kept)
    if dropped:
        log.warning("dropped %d retrieval hits missing from MySQL", dropped)
    return kept, dropped


def _orphan_hits() -> int:
    """本次进程累计的孤儿命中数（命中 chunk 但 parent 已不在索引，被丢弃）。"""
    try:
        from omnibox_agent.services.chunk_retrieval import stats

        return int(stats().get("orphan_hit", 0))
    except Exception:
        return 0


@dataclass
class CandidatePool:
    """候选层输出（三阶段方案 §4）：排序后的候选池 + 召回元信息。

    不加载详情、不精排、不 fit_budget——收口职责归收口层（finalize_retrieval）。
    items 携带 score（向量相似度）/ rrf_score / document / is_comment_match；
    `_pool_ranks` 记录池内名次（跨轮统一重算 RRF 用，§5.3）。
    """

    items: list[dict] = field(default_factory=list)
    recall_meta: dict = field(default_factory=dict)


def retrieve_candidates(
    qu_result: QueryUnderstandingResult,
    account_ids: list[str],
    request_input: dict,
    cfg: Any = None,
    *,
    candidate_n_override: int | None = None,
    query_emb_override: list[float] | None = None,
) -> CandidatePool:
    """候选召回层（§4）：粗召回 + 评论补充 + RRF + LT 软加权 + 按查询类型排序。

    返回未收口候选池（无详情、无精排、无预算截断），经 run_blocking 调用。
    candidate_n_override：补检轮（P0 循环）的粗召回预算覆盖，设置后评论通道
    预算随之缩小（补检为小池检索，无需拉满 comment_candidate_n）。
    """
    if cfg is None:
        cfg = get_config().retrieval

    if qu_result is None:
        log.warning("retrieve_pipeline: qu_result is None, using empty understanding")
        qu_result = QueryUnderstandingResult(
            resolved_query=request_input.get("query", "") or "",
        )

    favorite_only = request_input.get("favorite_only", True)
    time_start = normalize_time_bound(qu_result.time_range_start)
    time_end = normalize_time_bound(qu_result.time_range_end)
    platform = qu_result.platform

    conv_resolved = (request_input.get("_conv_resolved_query") or "").strip()
    if conv_resolved:
        search_query = conv_resolved
    else:
        search_query = qu_result.embedding_query or qu_result.resolved_query or request_input.get("query", "")

    try:
        from omnibox_agent.services.query_shape import shape_query

        search_query = shape_query(
            search_query,
            max_tokens=int(getattr(cfg, "max_query_tokens", 512) or 512),
        )
    except Exception as e:
        log.warning("query shaping skipped: %s", e)

    is_recency_or_exist = (
        qu_result.recency
        or qu_result.intent == Intent.EXIST_CHECK
        or qu_result.intent == Intent.COUNT
    )
    candidate_n = cfg.recency_top_n if is_recency_or_exist else cfg.candidate_n

    time_listing = bool(qu_result.recency or time_start or time_end)
    has_topic = _has_meaningful_topic(qu_result)
    want_classify = getattr(qu_result, "want_classify", False)
    limit_count = getattr(qu_result, "limit_count", None)

    if _should_use_filtered_listing(
        request_input.get("query", "") or qu_result.resolved_query or "",
        qu_result,
    ):
        count_result = count_with_filters_checked(
            account_ids=account_ids,
            time_start=time_start,
            time_end=time_end,
            platform=platform,
            favorite_only=favorite_only,
            author=getattr(qu_result, "author", None),
            content_kind=getattr(qu_result, "content_kind", None),
        )
        if not count_result.ok:
            raise RuntimeError(
                f"filtered listing count unavailable: {count_result.error}")
        rows = list_content_by_filters(
            account_ids,
            time_start=time_start,
            time_end=time_end,
            platform=platform,
            author=getattr(qu_result, "author", None),
            content_kind=getattr(qu_result, "content_kind", None),
            limit=limit_count if limit_count and limit_count > 0 else None,
        )
        items: list[dict] = []
        for rank, row in enumerate(rows):
            item = dict(row)
            item["channel"] = "filtered_listing"
            item["score"] = 1.0 / (rank + 1)
            item["rrf_score"] = 1.0 / (rank + 1)
            item["_pool_ranks"] = [rank]
            item["_loop_round"] = 0
            items.append(item)
        return CandidatePool(items=items, recall_meta={
            "search_query": search_query,
            "eff_top_n": limit_count,
            "time_listing": bool(time_start or time_end),
            "total_count": count_result.total,
            "limit_count": limit_count,
            "filtered_listing": True,
            "platform_dist": count_result.platform_dist,
            "applied_filters": {
                "platform": platform,
                "time_start": time_start.isoformat() if time_start else None,
                "time_end": time_end.isoformat() if time_end else None,
            },
        })

    if time_listing:
        full_count = count_with_filters(
            account_ids=account_ids,
            time_start=qu_result.time_range_start,
            time_end=qu_result.time_range_end,
            platform=platform,
            favorite_only=favorite_only,
            author=getattr(qu_result, "author", None),
            content_kind=getattr(qu_result, "content_kind", None),
        )
        if full_count > 0:
            candidate_n = max(candidate_n, full_count)

    if limit_count and limit_count > 0:
        candidate_n = max(candidate_n, limit_count)
        eff_top_n = limit_count
    elif time_listing:
        eff_top_n = cfg.refine_top_n
    elif want_classify or not qu_result.explicit_limit:
        candidate_n = max(candidate_n, cfg.unbounded_candidate_n)
        eff_top_n = None
    else:
        eff_top_n = cfg.refine_top_n

    if candidate_n_override:
        candidate_n = int(candidate_n_override)
        comment_budget = max(candidate_n * 4, 20)
    else:
        comment_budget = cfg.comment_candidate_n

    user_id = request_input.get("user_id", "")
    semantic_filters = {
        "user_id": user_id,
        "platform": platform,
        "time_start": time_start,
        "time_end": time_end,
        "author": getattr(qu_result, "author", None),
        "content_kind": getattr(qu_result, "content_kind", None),
    }

    vector_results: list[dict] = []
    comment_results: list[dict] = []
    vector_failed = False
    shared_emb: list[float] | None = None
    try:
        comment_weight = cfg.rrf_comment_weight
        from omnibox_agent.services.chunk_retrieval import (
            aggregate_chunk_hits, vector_fetch_n,
        )
        from omnibox_agent.services.embedding_service import embed_text
        shared_emb = query_emb_override or embed_text(search_query, timeout=15.0)
        if shared_emb:
            fetch_n = vector_fetch_n(candidate_n, cfg.retrieval_max_candidates)
            chunk_hits = vector_search(
                query=search_query,
                user_id=user_id,
                n_results=fetch_n,
                time_start=time_start,
                time_end=time_end,
                platform=platform,
                favorite_only=favorite_only,
                source_kinds=["body", "media"],
                query_emb=shared_emb,
                filters=semantic_filters,
                raise_errors=True,
            )
            vector_results = aggregate_chunk_hits(chunk_hits, keep_top=candidate_n)
            if comment_weight > 0:
                comment_hits = vector_search(
                    query=search_query,
                    user_id=user_id,
                    n_results=vector_fetch_n(comment_budget, cfg.retrieval_max_candidates),
                    time_start=time_start,
                    time_end=time_end,
                    platform=platform,
                    favorite_only=favorite_only,
                    source_kinds=["comment"],
                    query_emb=shared_emb,
                    filters=semantic_filters,
                    raise_errors=True,
                )
                comment_results = aggregate_chunk_hits(
                    comment_hits, keep_top=comment_budget,
                )
        else:
            vector_failed = True
            log.warning("Query embedding failed (timeout=15s), skip both retrieval channels")
        log.debug("Vector search: %d primary (body+media), %d comment-supplement",
                  len(vector_results), len(comment_results))
    except Exception as e:
        vector_failed = True
        log.warning("Vector search failed: %s", e)

    profile_results: list[dict] = []
    if shared_emb and user_id:
        try:
            from omnibox_agent.services.profile_index import search_profiles

            profile_results = search_profiles(
                shared_emb,
                user_id=user_id,
                platform=platform,
                time_start=time_start,
                time_end=time_end,
                author=getattr(qu_result, "author", None),
                content_kind=getattr(qu_result, "content_kind", None),
                top_n=min(max(candidate_n, 20), cfg.retrieval_max_candidates),
            )
        except Exception as e:
            log.warning("profile lane skipped: %r", e)

    bm25_results: list[dict] = []
    sparse_warning = ""
    bm25_forced = vector_failed and bool(account_ids)
    if (cfg.rrf_bm25_enabled or bm25_forced) and account_ids:
        try:
            from omnibox_agent.services.sparse_index import get_sparse_index

            bm25_results = get_sparse_index().search(
                search_query,
                user_id=request_input.get("user_id", ""),
                account_ids=account_ids,
                platform=platform,
                time_start=time_start,
                time_end=time_end,
                author=getattr(qu_result, "author", None),
                content_kind=getattr(qu_result, "content_kind", None),
                tags=getattr(qu_result, "tags", None),
                top_n=cfg.rrf_bm25_top_n,
            )
            if bm25_forced:
                log.warning("vector channel unavailable → degraded to sparse-only, %d hits",
                            len(bm25_results))
                try:
                    from omnibox_agent.agent.events import emit_trace

                    emit_trace("qa.vector_fallback_sparse", phase="qa",
                               data={"hits": len(bm25_results)})
                except Exception:
                    pass
            else:
                log.info("sparse supplement: %d hits", len(bm25_results))
        except Exception as e:
            sparse_warning = "sparse_index_error"
            log.warning("sparse supplement skipped: %r", e)

        try:
            from omnibox_agent.services.chroma_store import resolve_collection
            from omnibox_agent.services.sparse_index import get_sparse_index

            collection_count = int(resolve_collection().count())
            sparse_notes = int(get_sparse_index().stats(
                request_input.get("user_id", "")).get("notes", 0))
            if collection_count == 0:
                sparse_warning = sparse_warning or "vector_index_empty"
            elif sparse_notes == 0:
                sparse_warning = sparse_warning or "sparse_index_missing"
            else:
                from omnibox_agent.services.vector_search import (
                    full_candidate_budget,
                )

                expected_notes = int(full_candidate_budget(
                    request_input.get("user_id", ""),
                    source_kinds=["body", "media"],
                    fallback=0,
                ) or 0)
                if expected_notes > sparse_notes:
                    sparse_warning = sparse_warning or "sparse_index_stale"
        except Exception:
            pass
        if bm25_forced and not bm25_results:
            sparse_warning = "vector_failed_sparse_empty"

    entity_results: list[dict] = []
    if account_ids:
        try:
            from omnibox_agent.services.entity_index import (
                extract_query_entities,
                get_entity_index,
            )

            query_entities = extract_query_entities(
                getattr(qu_result, "entities", None) or [],
                search_query,
            )
            if query_entities:
                entity_results = get_entity_index().search(
                    query_entities,
                    user_id=request_input.get("user_id", ""),
                    platform=platform,
                    time_start=time_start,
                    time_end=time_end,
                    author=getattr(qu_result, "author", None),
                    content_kind=getattr(qu_result, "content_kind", None),
                    top_n=max(20, cfg.rrf_bm25_top_n // 2),
                )
        except Exception as e:
            log.warning("entity lane skipped: %r", e)

    graph_results: list[dict] = []
    if entity_results:
        try:
            from omnibox_agent.services.graph_retrieval import expand_graph

            graph_results = expand_graph(
                entity_results,
                query=search_query,
                qu=qu_result,
                user_id=request_input.get("user_id", ""),
                platform=platform,
                top_n=max(10, cfg.rrf_bm25_top_n // 3),
            )
        except Exception as e:
            log.warning("graph lane skipped: %r", e)

    if time_start is not None or time_end is not None:
        vector_results = filter_items_by_time(vector_results, time_start, time_end)
        comment_results = filter_items_by_time(comment_results, time_start, time_end)
        bm25_results = filter_items_by_time(bm25_results, time_start, time_end)

    fused = _rrf_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        entity_results=entity_results,
        graph_results=graph_results,
        profile_results=profile_results,
        comment_results=comment_results,
        qu_tags=qu_result.tags,
        k=cfg.rrf_k,
        vector_weight=cfg.rrf_vector_weight,
        bm25_weight=cfg.rrf_bm25_weight,
        entity_weight=cfg.rrf_entity_weight,
        graph_weight=cfg.rrf_graph_weight,
        profile_weight=cfg.rrf_profile_weight,
        comment_weight=cfg.rrf_comment_weight,
        tag_boost_factor=cfg.tag_boost_factor,
        freshness_lambda=cfg.freshness_lambda,
        has_time_range=time_start is not None or time_end is not None,
        is_exist_check=qu_result.intent == Intent.EXIST_CHECK,
    )

    baseline_rrf: dict[str, float] = {}
    if bm25_results:
        _base = _rrf_fusion(
            vector_results=vector_results,
            bm25_results=[],
            entity_results=entity_results,
            graph_results=graph_results,
            profile_results=profile_results,
            comment_results=comment_results,
            qu_tags=qu_result.tags,
            k=cfg.rrf_k, vector_weight=cfg.rrf_vector_weight,
            bm25_weight=cfg.rrf_bm25_weight,
            entity_weight=cfg.rrf_entity_weight,
            graph_weight=cfg.rrf_graph_weight,
            profile_weight=cfg.rrf_profile_weight,
            comment_weight=cfg.rrf_comment_weight,
            tag_boost_factor=cfg.tag_boost_factor, freshness_lambda=cfg.freshness_lambda,
            has_time_range=time_start is not None or time_end is not None,
            is_exist_check=qu_result.intent == Intent.EXIST_CHECK,
        )
        baseline_rrf = {str(it["content_id"]): float(it.get("rrf_score", 0.0)) for it in _base}

    try:
        rrf_boost = ((request_input or {}).get("long_term") or {}).get("rrf_boost") or {}
        pref_platforms = {str(p).lower() for p in (rrf_boost.get("platforms") or []) if p}
        pref_tags = {str(t).lower() for t in (rrf_boost.get("tags") or []) if t}
        if pref_platforms or pref_tags:
            for item in fused:
                pn = str(item.get("platform_name")
                         or item.get("platform") or "").lower()
                item_tags = {t.lower() for t in _parse_tags(item.get("tags", ""))}
                if pn in pref_platforms or (item_tags & pref_tags):
                    item["rrf_score"] = float(item.get("rrf_score", 0.0)) * 1.1
    except Exception as e:
        log.debug("LT rrf soft-boost skipped: %s", e)

    if time_listing:
        pool = fused
        if has_topic and pool:
            best = max((it.get("score", 0) or 0) for it in pool)
            floor = max(0.12, best - 0.30)
            pool = [it for it in pool if (it.get("score", 0) or 0) >= floor]
        pool.sort(key=lambda x: x.get("collected_at", ""), reverse=True)
        fused = pool
    else:
        fused.sort(key=lambda x: x["rrf_score"], reverse=True)

    for _idx, _it in enumerate(fused):
        _it.setdefault("_pool_ranks", []).append(_idx)

    total_count = len(fused)
    if qu_result.intent == Intent.COUNT:
        count_keywords = _meaningful_keywords(qu_result) or None
        count_result = count_with_filters_checked(
            account_ids=account_ids,
            time_start=time_start,
            time_end=time_end,
            platform=platform,
            favorite_only=favorite_only,
            keywords=count_keywords,
            author=getattr(qu_result, "author", None),
            content_kind=getattr(qu_result, "content_kind", None),
        )
        if not count_result.ok:
            raise RuntimeError(f"count unavailable: {count_result.error}")
        total_count = count_result.total

    return CandidatePool(items=fused, recall_meta={
        "search_query": search_query,
        "eff_top_n": eff_top_n,
        "time_listing": time_listing,
        "total_count": total_count,
        "limit_count": limit_count,
        "vec_ids": {str(it.get("content_id")) for it in vector_results},
        "bm25_ids": {str(it.get("content_id")) for it in bm25_results},
        "entity_ids": {str(it.get("content_id")) for it in entity_results},
        "graph_ids": {str(it.get("content_id")) for it in graph_results},
        "profile_ids": {str(it.get("content_id")) for it in profile_results},
        "baseline_rrf": baseline_rrf,
        "applied_filters": {
            "platform": platform,
            "time_start": time_start.isoformat() if time_start else None,
            "time_end": time_end.isoformat() if time_end else None,
        },
        "retrieval_warning": sparse_warning,
    })


def retrieve_pipeline(
    qu_result: QueryUnderstandingResult,
    account_ids: list[str],
    request_input: dict,
    cfg: Any = None,
) -> RetrievalOutput:
    """Vector-first retrieval pipeline (the canonical flow).

    Called by creative_solver（legacy 入口，行为逐字节保留）；
    QA 主路径 P0 起改走「候选层 → 检索循环 → 收口层」（§4/§6），
    多维度初始候选 P1 起走 retrieve_many（§15）。
    """
    if cfg is None:
        cfg = get_config().retrieval

    if qu_result is None:
        log.warning("retrieve_pipeline: qu_result is None, using empty understanding")
        qu_result = QueryUnderstandingResult(
            resolved_query=request_input.get("query", "") or "",
        )

    pool = retrieve_candidates(qu_result, account_ids, request_input, cfg)
    fused = pool.items
    search_query = pool.recall_meta["search_query"]
    time_listing = pool.recall_meta["time_listing"]
    filtered_listing = bool(pool.recall_meta.get("filtered_listing"))
    total_count = pool.recall_meta["total_count"]
    limit_count = pool.recall_meta["limit_count"]
    want_classify = getattr(qu_result, "want_classify", False)

    if not time_listing and not filtered_listing:
        intent_is_semantic = (
            qu_result.intent not in (Intent.COUNT, Intent.EXIST_CHECK)
            and not want_classify
        )
        rerank_usable = bool(
            cfg.rerank_enabled
            and cfg.rerank_api_key
            and len(fused) > 1
            and search_query.strip()
            and count_tokens(search_query) <= 300
        )
        if rerank_usable and intent_is_semantic:
            cands = [it for it in fused
                     if not it.get("is_comment_match")]
            if len(cands) > 1:
                try:
                    from omnibox_agent.services.rerank_service import rerank
                    ordered = rerank(search_query, cands, top_n=len(cands))
                    ordered.sort(key=combo_score, reverse=True)
                    _vec_ids = {str(x) for x in (pool.recall_meta.get("vec_ids") or [])}
                    _bm25_ids = {str(x) for x in (pool.recall_meta.get("bm25_ids") or [])}
                    _floor = float(cfg.rrf_bm25_rerank_floor)
                    if _bm25_ids and _floor > 0:
                        _pre = len(ordered)
                        ordered = [
                            it for it in ordered
                            if not (
                                str(it["content_id"]) in _bm25_ids
                                and str(it["content_id"]) not in _vec_ids
                                and float(it.get("rerank_score", 0.0) or 0.0) < _floor
                            )
                        ]
                        if len(ordered) < _pre:
                            log.info("bm25 rerank-floor %.2f dropped %d/%d",
                                     _floor, _pre - len(ordered), _pre)
                    ordered_ids = {str(it["content_id"]) for it in ordered}
                    cutoff = float(cfg.rerank_combo_cutoff)
                    if cutoff > 0:
                        _baseline_rrf = pool.recall_meta.get("baseline_rrf") or {}
                        _anchor = None
                        if _bm25_ids and _baseline_rrf:
                            _vals = [
                                float(_baseline_rrf.get(str(it["content_id"]),
                                       float(it.get("rrf_score", 0.0) or 0.0)))
                                * float(it.get("rerank_score", 0.0) or 0.0)
                                for it in ordered if str(it["content_id"]) in _vec_ids
                            ]
                            _anchor = max(_vals) if _vals else None
                        ordered, _dropped = filter_by_combo_cutoff(
                            ordered, cutoff, label="pipeline", max_override=_anchor)
                        if _dropped:
                            log.info("retrieve_pipeline combo cutoff %.2f dropped %d/%d",
                                     cutoff, _dropped, _dropped + len(ordered))
                        comment_items = [it for it in fused
                                         if it.get("is_comment_match")]
                        fused = ordered + comment_items
                    else:
                        fused = ordered + [it for it in fused
                                           if str(it["content_id"]) not in ordered_ids]
                    log.info("rerank applied: %d candidates reranked (limit_count=%s)",
                             len(ordered), limit_count)
                except Exception as e:
                    log.warning("rerank fallback to RRF order: %s", e)
                    from omnibox_agent.agent.events import emit_trace
                    emit_trace("qa.rerank_fallback", phase="qa",
                                data={"reason": str(e)[:200]})

    if limit_count and limit_count > 0:
        top_n = (
            [it for it in fused if not it.get("is_comment_match")][:int(limit_count)]
            + [it for it in fused if it.get("is_comment_match")]
        )
    else:
        top_n = fused
    top_ids = [item["content_id"] for item in top_n]
    content_details = get_content_by_ids(top_ids, account_ids)
    content_map = {c["id"]: c for c in content_details}
    top_n, dropped = _filter_existing_retrieval_items(top_n, content_map)
    if dropped and not filtered_listing and qu_result.intent != Intent.COUNT:
        total_count = max(0, total_count - dropped)

    _enrich_fused_items(top_n, content_map)
    platform_dist: dict[str, int] = {}
    for item in top_n:
        pn = item.get("platform_name") or item.get("platform") or "unknown"
        platform_dist[pn] = platform_dist.get(pn, 0) + 1

    from omnibox_agent.agent.events import emit_trace
    emit_trace("qa.retrieve", phase="qa",
                data={
                    "rewritten_query": (getattr(qu_result, "rewritten_query", None) or "")[:200]
                                     if qu_result else "",
                    "hit_count": len(top_n),
                    "top_k": len(top_n),
                    "platforms": platform_dist,
                })

    return RetrievalOutput(
        vector_results=[],
        fulltext_results=[],
        fused_items=top_n,
        total_count=total_count,
        platform_dist=platform_dist,
        content_map=content_map,
    )




def _rerank_score_histogram(items: list[dict], label: str) -> None:
    """打一份精排分数分布（诊断用）：按 relevance_score 分桶统计。

    观测组合分相对截断（rerank_combo_cutoff）砍掉的分段，用于调参。
    """
    if not items:
        return
    buckets = [
        (0.0, 0.01), (0.01, 0.02), (0.02, 0.05), (0.05, 0.1),
        (0.1, 0.2), (0.2, 0.3), (0.3, 0.5), (0.5, 1.01),
    ]
    counts = {f"[{a:.2f},{b:.2f})" if b < 1.01 else f"[{a:.2f},1]": 0
              for a, b in buckets}
    for it in items:
        s = float(it.get("rerank_score", 0.0))
        for a, b in buckets:
            if s >= a and s < b:
                counts[f"[{a:.2f},{b:.2f})" if b < 1.01 else f"[{a:.2f},1]"] += 1
                break
    log.info("rerank score histogram [%s] n=%d %s", label, len(items), counts)


def filter_by_combo_cutoff(
    items: list[dict],
    cutoff: float = 0.0,
    *,
    label: str = "",
    max_override: float | None = None,
) -> tuple[list[dict], int]:
    """按组合分相对截断（用户决策 2026-09-07，替代绝对阈值）。

    保留 combo ≥ max(combo) × cutoff 的候选，其余剔除——不进
    fused_items/引用角标、不给 LLM。仅对真正精排过的 item 生效
    （rerank_score 缺省的 item 组合分回退 rrf_score，见 combo_score；
    rerank 失败回退 RRF 的路径无 rerank_score，调用方按 fail-open
    决定是否调用本函数）。cutoff ≤ 0 视为停用。

    相对截断替代绝对阈值（rerank_threshold）+ 固定 top N（rerank_keep_top_n）
    的原因见 retrieve_pipeline 精排块注释；

    Returns:
        (kept, dropped)
    """
    if not items or cutoff <= 0:
        return items, 0
    _rerank_score_histogram(items, label or "filter")
    max_combo = max_override if max_override is not None else max(combo_score(it) for it in items)
    if max_combo <= 0:
        return items, 0
    cut_line = max_combo * cutoff
    kept = [it for it in items if combo_score(it) >= cut_line]
    dropped = len(items) - len(kept)
    if dropped and label:
        from omnibox_agent.agent.events import emit_trace
        emit_trace("qa.combo_cutoff", phase="qa",
                    data={"cutoff": cutoff, "max_combo": round(max_combo, 6),
                          "cut_line": round(cut_line, 6),
                          "kept": len(kept), "dropped": dropped, "label": label})
    return kept, dropped


def _merge_order_without_rerank(
    mains: list[dict],
    rrf_k: int,
    semantic: bool,
) -> list[dict]:
    """rerank 不可用时的跨轮统一分数口径（§5.3，两条路径互为兜底）。

    semantic（语义类、各候选带 _pool_rank/_loop_round）→ 统一重算 RRF：
      丢弃各轮池内原始分，以合并集内记录的池内名次重算统一 1/(k+rank)
      贡献和——所有候选共享同一排名空间，避免小池头部（补检池
      max_results_per_search 量级）借池内相对分反超初始大池；
    否则（时间列举/计数/列举/分类，或来源信息缺失）→ 保序追加 + 哨兵分：
      补检项排序分置为低于初始轮最低分的哨兵值，保证 fit_budget 收口
      重排后仍维持「初始候选在前、补检按轮次保序在后」。
    """
    can_recompute = semantic and all(
        it.get("_pool_ranks") and "_loop_round" in it for it in mains)
    if mains and can_recompute:
        for it in mains:
            weighted = it.get("_query_scores") or []
            it["rrf_score"] = (
                sum(float(value or 0.0) for value in weighted)
                if weighted
                else sum(1.0 / (rrf_k + r + 1) for r in it["_pool_ranks"])
            )
        mains.sort(key=lambda x: x["rrf_score"], reverse=True)
        return mains

    initials = [it for it in mains if it.get("_loop_round", 0) == 0]
    added = [it for it in mains if it.get("_loop_round", 0) != 0]
    if not added:
        return mains
    min_score = min(
        (float(it.get("rrf_score", 0.0) or 0.0) for it in initials),
        default=0.0)
    sentinel = min_score - 1.0
    added.sort(key=lambda x: (x.get("_loop_round", 0),
                              (x.get("_pool_ranks") or [0])[-1]))
    for i, it in enumerate(added):
        it["rrf_score"] = sentinel - i
    return initials + added


def finalize_retrieval(
    candidates: list[dict],
    original_qu: QueryUnderstandingResult,
    account_ids: list[str],
    retrieval_cfg: Any = None,
    generation_cfg: Any = None,
    *,
    initial_total_count: int | None = None,
    limit_count: int | None = None,
    user_id: str = "",
    fit_budget_field: str | None = None,
    top_k_complete: int | None = None,
    est_keys: Any = None,
) -> RetrievalOutput:
    """最终收口层（§4）：跨轮/跨查询候选 → effective RetrievalOutput。

    顺序（验收 #13）：去重 → 唯一一次全局重排（rerank 可用时用**原问题**
    精排；否则 §5.3 统一重算 / 保序兜底）→ 话题记忆微调（软信号）→
    按分数截断 → **一次**详情加载（SQL）→ **一次** fit_budget
    （详情富化之后）→ 构造输出。

    - 评论命中不进全局重排、截断后附尾、不受条数上限约束（§4 不变量，验收 #20）；
    - total_count 保留首次检索统计值（§5.3，禁止跨轮累加）；
    - 数量截断仅剩用户显式条数 limit_count；eff_top_n / refine_top_n /
      finalize_max_items 的 20/50 内部硬顶已移除（2026-09 决策：有界/无界均不限
      输送数量，由组合分相对截断 + fit_budget token 收口）；
    - user_id：话题检索记忆微调属主（user_code），空则跳过微调。

    candidates：合并候选（按轮次顺序排列；各项可带 _loop_round / _pool_ranks）。
    """
    if retrieval_cfg is None:
        retrieval_cfg = get_config().retrieval
    if generation_cfg is None:
        generation_cfg = get_config().generation
    time_start = normalize_time_bound(original_qu.time_range_start)
    time_end = normalize_time_bound(original_qu.time_range_end)
    candidates = filter_items_by_time(candidates, time_start, time_end)

    mains: list[dict] = []
    comments: list[dict] = []
    seen: set[str] = set()
    for it in candidates or []:
        cid = str(it.get("content_id"))
        if cid in seen:
            continue
        seen.add(cid)
        if it.get("is_comment_match"):
            comments.append(it)
        else:
            mains.append(it)

    time_listing = bool(original_qu.recency or original_qu.time_range_start
                        or original_qu.time_range_end)
    want_classify = bool(getattr(original_qu, "want_classify", False))
    intent_is_semantic = (
        original_qu.intent not in (Intent.COUNT, Intent.EXIST_CHECK)
        and not want_classify
    )
    search_query = (original_qu.embedding_query
                    or original_qu.resolved_query or "")
    skip_reason = rerank_skip_reason(
        mains,
        search_query,
        retrieval_cfg,
        intent=original_qu.intent,
        time_listing=time_listing,
        want_classify=want_classify,
    )
    if intent_is_semantic and not time_listing and not skip_reason:
        try:
            from omnibox_agent.services.rerank_service import rerank
            ordered = rerank(search_query, mains, top_n=len(mains))
            ordered.sort(key=combo_score, reverse=True)
            cutoff = float(retrieval_cfg.rerank_combo_cutoff)
            if cutoff > 0:
                ordered, dropped = filter_by_combo_cutoff(
                    ordered, cutoff, label="finalize")
                if dropped:
                    log.info("finalize combo cutoff %.2f dropped %d/%d candidates",
                             cutoff, dropped, dropped + len(ordered))
                mains = ordered
            else:
                ordered_ids = {str(it["content_id"]) for it in ordered}
                mains = ordered + [it for it in mains
                                   if str(it["content_id"]) not in ordered_ids]
        except Exception as e:
            log.warning("finalize rerank fallback to unified order: %s", e)
            from omnibox_agent.agent.events import emit_trace
            emit_trace("qa.rerank_fallback", phase="qa",
                        data={"reason": str(e)[:200], "stage": "finalize"})
            mains = _merge_order_without_rerank(
                mains, retrieval_cfg.rrf_k, semantic=True)
    else:
        if intent_is_semantic and not time_listing and skip_reason:
            from omnibox_agent.agent.events import emit_trace
            emit_trace("qa.rerank_skip", phase="qa", data={
                "reason": skip_reason,
                "main_candidates": len(mains),
                "stage": "finalize",
            })
        mains = _merge_order_without_rerank(
            mains, retrieval_cfg.rrf_k,
            semantic=intent_is_semantic and not time_listing)

    if user_id and mains:
        try:
            from omnibox_agent.services.retrieval_memory import apply_topic_boost
            if apply_topic_boost(mains, user_id,
                                 original_qu.resolved_query or ""):
                mains.sort(key=combo_score, reverse=True)
        except Exception:
            pass

    requirements = [
        *list(getattr(original_qu, "required_aspects", None) or []),
        *list(getattr(original_qu, "subqueries", None) or []),
    ]
    if intent_is_semantic and not time_listing and len(mains) > 1 and requirements:
        try:
            from omnibox_agent.services.context_selection import select_with_coverage

            mains, covered = select_with_coverage(mains, requirements)
            from omnibox_agent.agent.events import emit_trace

            emit_trace("qa.coverage_selection", phase="qa", data={
                "requirements": requirements[:8],
                "covered": covered,
                "selected": len(mains),
            })
        except Exception as exc:  # noqa: BLE001 - selection is best-effort
            log.warning("coverage selection skipped: %s", exc)

    if limit_count and limit_count > 0:
        mains = mains[:int(limit_count)]
    final_items = mains + comments

    total_count = (initial_total_count
                   if initial_total_count is not None else len(final_items))
    top_ids = [item["content_id"] for item in final_items]
    content_details = get_content_by_ids(top_ids, account_ids)
    content_map = {c["id"]: c for c in content_details}
    final_items, dropped = _filter_existing_retrieval_items(final_items, content_map)
    if dropped:
        total_count = max(len(final_items), total_count - dropped)
    _enrich_fused_items(final_items, content_map)
    platform_dist: dict[str, int] = {}
    for item in final_items:
        pn = item.get("platform_name") or item.get("platform") or "unknown"
        platform_dist[pn] = platform_dist.get(pn, 0) + 1

    if fit_budget_field is not None:
        budget = int(getattr(generation_cfg, fit_budget_field))
    else:
        budget = (
            generation_cfg.unbounded_context_token_budget
            if not original_qu.explicit_limit or want_classify
            else generation_cfg.context_token_budget
        )
    try:
        from omnibox_agent.services.quality_gate import fit_budget
        _fit_kwargs: dict = {
            # Coverage/MMR selection is authoritative after reranking. Re-sorting
            # here would erase the selected evidence order, as observed in the
            # 2026-11-28 retrieval test.
            "preserve_order": True,
        }
        if top_k_complete is not None:
            _fit_kwargs["top_k_complete"] = int(top_k_complete)
        if est_keys is not None:
            _fit_kwargs["est_keys"] = tuple(est_keys)
        final_items = fit_budget(final_items, budget, **_fit_kwargs)
    except Exception as e:
        log.warning("finalize fit_budget failed (keep full): %s", e)

    from omnibox_agent.agent.events import emit_trace
    emit_trace("qa.retrieve", phase="qa",
                data={
                    "rewritten_query": (getattr(original_qu, "rewritten_query", None) or "")[:200],
                    "hit_count": len(final_items),
                    "top_k": len(final_items),
                    "platforms": platform_dist,
                    "content_ids": [
                        str(it.get("content_id")) for it in final_items[:200]
                        if it.get("content_id") is not None
                    ],
                    "chunk_ids": [
                        str(cid)
                        for it in final_items[:200]
                        for cid in (it.get("hit_chunk_ids") or [])
                    ][:600],
                    "orphan_hits": _orphan_hits(),
                })

    return RetrievalOutput(
        vector_results=[],
        fulltext_results=[],
        fused_items=final_items,
        total_count=total_count,
        platform_dist=platform_dist,
        content_map=content_map,
    )


def _cid_key(cid: Any) -> Any:
    """把 content_id 归一成 int（MySQL `content_items.id` / `content_map` 的键类型）。

    两个召回通道给出的类型不一致：向量通道的 content_id 来自 Chroma metadata
    （`meta["note_id"]`，Chroma 只存 str），BM25 通道直接给 int。若直接用它当
    融合字典的键，同一条笔记会变成 `"24"` 和 `24` 两行——既重复出卡（实测
    「上海美食推荐」203 条候选里 36 组重复），又让 str 那份对不上 int 键的
    content_map（拿不到 original_url / summary）。非数字 id 原样保留。
    """
    if isinstance(cid, int):
        return cid
    s = str(cid if cid is not None else "").strip()
    return int(s) if s.lstrip("-").isdigit() else s


def _rrf_fusion(
    vector_results: list[dict],
    bm25_results: list[dict],
    qu_tags: list[str],
    k: int = 60,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.2,
    entity_results: list[dict] | None = None,
    entity_weight: float = 0.25,
    graph_results: list[dict] | None = None,
    graph_weight: float = 0.15,
    profile_results: list[dict] | None = None,
    profile_weight: float = 0.2,
    comment_results: list[dict] | None = None,
    comment_weight: float = 0.3,
    tag_boost_factor: float = 0.15,
    freshness_lambda: float = 0.01,
    has_time_range: bool = False,
    is_exist_check: bool = False,
) -> list[dict]:
    """RRF (Reciprocal Rank Fusion) with tag boost and conditional freshness.

    Comment supplement channel: comment-vector hits join the fusion with a
    lower weight (comment_weight < vector_weight) and are marked
    is_comment_match=True. Because their per-rank contribution is smaller
    than every main/media hit's, comment-only matches always rank BELOW
    primary matches — they supplement the pool, never displace it. A note
    matched by both channels keeps its primary metadata and scores higher.

    Returns list of dicts with content_id, rrf_score, and merged metadata.
    """
    scores: dict[int, float] = {}
    metadata: dict[int, dict] = {}

    from omnibox_agent.services.chunk_retrieval import MAX_RRF_HITS

    for rank, item in enumerate(vector_results):
        cid = _cid_key(item["content_id"])
        rrf = vector_weight / (k + rank + 1)
        sim = float(item.get("score", 0.0) or 0.0)
        if sim > 0:
            rrf = rrf * sim
        repeat = min(max(1, int(item.get("hit_count") or 1)), MAX_RRF_HITS)
        scores[cid] = scores.get(cid, 0.0) + rrf * repeat
        if cid not in metadata:
            metadata[cid] = item

    for rank, item in enumerate(bm25_results):
        cid = _cid_key(item["content_id"])
        rrf = bm25_weight / (k + rank + 1)
        scores[cid] = scores.get(cid, 0.0) + rrf
        if cid not in metadata:
            metadata[cid] = item

    for rank, item in enumerate(entity_results or []):
        cid = _cid_key(item["content_id"])
        rrf = entity_weight / (k + rank + 1)
        scores[cid] = scores.get(cid, 0.0) + rrf
        if cid not in metadata:
            metadata[cid] = item
        elif item.get("matched_entities"):
            metadata[cid]["matched_entities"] = item["matched_entities"]

    for rank, item in enumerate(graph_results or []):
        cid = _cid_key(item["content_id"])
        rrf = graph_weight / (k + rank + 1)
        scores[cid] = scores.get(cid, 0.0) + rrf
        if cid not in metadata:
            metadata[cid] = item
        elif item.get("matched_entities"):
            metadata[cid]["graph_entities"] = item["matched_entities"]

    for rank, item in enumerate(profile_results or []):
        cid = _cid_key(item["content_id"])
        rrf = profile_weight / (k + rank + 1)
        sim = float(item.get("score", 0.0) or 0.0)
        scores[cid] = scores.get(cid, 0.0) + rrf * sim
        if cid not in metadata:
            metadata[cid] = item

    if comment_weight > 0:
        for rank, item in enumerate(comment_results or []):
            cid = _cid_key(item["content_id"])
            rrf = comment_weight / (k + rank + 1)
            sim = float(item.get("score", 0.0) or 0.0)
            if sim > 0:
                rrf = rrf * sim
            repeat = min(max(1, int(item.get("hit_count") or 1)), MAX_RRF_HITS)
            scores[cid] = scores.get(cid, 0.0) + rrf * repeat
            comment_doc = str(item.get("document") or "").strip()
            if cid not in metadata:
                meta = dict(item)
                meta["is_comment_match"] = True
                metadata[cid] = meta
            elif comment_doc:
                existing = str(metadata[cid].get("comments_text") or "").strip()
                if comment_doc not in existing:
                    metadata[cid]["comments_text"] = (
                        f"{existing}\n\n{comment_doc}" if existing else comment_doc
                    )

    if qu_tags:
        for cid in list(scores.keys()):
            meta = metadata.get(cid, {})
            item_tags = _parse_tags(meta.get("tags", ""))
            if _any_tag_match(qu_tags, item_tags):
                scores[cid] *= (1.0 + tag_boost_factor)

    now = datetime.now(CST)
    if not has_time_range and not is_exist_check:
        for cid in list(scores.keys()):
            collected = metadata.get(cid, {}).get("collected_at", "")
            if collected:
                try:
                    dt = datetime.fromisoformat(collected)
                    if dt.tzinfo is None:
                        dt = dt.replace(tzinfo=CST)
                    days_ago = (now - dt).total_seconds() / 86400.0
                    if days_ago >= 0:
                        decay = math.exp(-freshness_lambda * days_ago)
                        scores[cid] *= decay
                except (ValueError, TypeError):
                    pass

    result = []
    for cid, rrf_score in scores.items():
        meta = dict(metadata.get(cid, {}))
        meta["content_id"] = cid
        meta["rrf_score"] = rrf_score
        result.append(meta)

    return _dedupe_dup_of(result)


def _dedupe_dup_of(items: list[dict]) -> list[dict]:
    """跨平台同内容合并成一张卡（§3.1「跨平台同内容」行的检索侧）。

    索引时 doc_hash 相同的笔记会在 metadata 里写 `dup_of=<已有笔记的 id>`；
    B 站与小红书收到同一条内容时，两行都该入索引（各自的平台元数据/回链
    不同），但检索结果只该出一条。按「dup_of or 自身 content_id」分组，
    保留 RRF 分最高的那条，首次出现的位置不变（不打乱融合顺序）。
    """
    order: list[str] = []
    best: dict[str, dict] = {}
    for it in items:
        key = str(it.get("dup_of") or it.get("content_id") or "")
        if not key:
            continue
        cur = best.get(key)
        if cur is None:
            order.append(key)
            best[key] = it
        elif float(it.get("rrf_score") or 0.0) > float(cur.get("rrf_score") or 0.0):
            best[key] = it
    return [best[k] for k in order]




def _any_tag_match(qu_tags: list[str], item_tags: list[str]) -> bool:
    """Check if any query tag matches any item tag."""
    qu_set = {t.lower() for t in qu_tags}
    item_set = {t.lower() for t in item_tags}
    return bool(qu_set & item_set)




