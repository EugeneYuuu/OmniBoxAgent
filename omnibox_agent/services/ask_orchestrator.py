"""Ask Orchestrator: vector-first retrieval + RRF scoring + system prompt building.

Core flow:
  Query Understanding -> Structured Filtering -> Vector Search (embedding)
  -> RRF Scoring (tag boost + freshness) -> Prompt Assembly
"""

import json
import logging
import math
from dataclasses import dataclass, field
from datetime import datetime, timezone, timedelta
from typing import Any

from omnibox_agent.core.config import get_config
from omnibox_agent.models.query import Intent, QueryUnderstandingResult
from omnibox_agent.services.vector_search import vector_search
# 二期 3.2：system prompt 渲染已收敛 services/context_builder.py（ContextBuilder）。
from omnibox_agent.services.context_builder import (  # noqa: F401
    _parse_tags,
    build_system_prompt as _build_system_prompt,
)

from omnibox_agent.services.retrieval_store import (
    count_with_filters,
    get_content_by_ids,
)
# 组合分（rrf_score × rerank_score）定序是收口层唯一权威口径，fit_budget /
# finalize / retrieve_pipeline / variant 池共用同一函数，避免各点口径漂移。
from omnibox_agent.services.quality_gate import combo_score

log = logging.getLogger(__name__)

CST = timezone(timedelta(hours=8))

# ── 时间列举是否"带主题" ──
# 纯时间列举（"最近收藏了什么/今天收藏的"）里没有实质主题词，语义召回抓不住
# 刚收藏的条目，必须全库召回 + 按时间排，才能兜住新收藏。
# 带主题的时间列举（"最近收藏的美食"）相反：主题约束优先于时间，得先靠语义
# 召回收敛到主题候选，再在这些候选内按时间排——不能全库一股脑按时间堆，
# 否则旧的美食会被刚收藏的无主题视频挤到更后面，主题维度被时间淹没。
_COLLECTION_GENERIC_WORDS = {
    "收藏", "内容", "干货", "最近", "最新", "近期", "新收藏",
    "今天", "昨天", "前天", "本周", "这周", "上周", "本月",
    "上月", "这个月", "上个月", "一周", "一个月", "几天",
    "多少", "几条", "几个", "哪些", "有什么",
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



from omnibox_agent.agent.context import RetrievalOutput


def _enrich_fused_items(fused: list[dict], content_map: dict[int, dict]) -> None:
    """就地富化 fused item：补 summary/content，并在 Chroma document 缺失时兜底。

    - summary/content：来自 MySQL detail（str/int 双key 回退，BadCase#4 根因一）。
    - document 兜底：正文(document/media_text/main_text)的唯一来源是 Chroma 向量库，
      MySQL content_items 无这些列。当某 fused item 缺 document（索引未写 document /
      media 向量未命中）时，用 MySQL summary 充作 document，保证下游（DAG sub_agent
      读 document、QA 渲染）的正文字段恒非空——避免 document 空且 media 命中时
      _build_section_prompt 的 `"".join(parts) or summary` 短路丢摘要正文。
    """
    for item in fused:
        cid = item.get("content_id")
        detail = content_map.get(cid)
        # str 数字 → int 回退（Chroma metadata 的 content_id 为 str，MySQL id 为 int）
        if detail is None and isinstance(cid, str) and cid.isdigit():
            detail = content_map.get(int(cid))
        if not detail:
            continue
        summary = detail.get("summary", "") or ""
        item.setdefault("summary", summary)
        item.setdefault("content", summary)
        if not (item.get("document") or "").strip() and summary:
            item["document"] = summary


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
) -> CandidatePool:
    """候选召回层（§4）：粗召回 + 评论补充 + RRF + LT 软加权 + 按查询类型排序。

    返回未收口候选池（无详情、无精排、无预算截断），经 run_blocking 调用。
    candidate_n_override：补检轮（P0 循环）的粗召回预算覆盖，设置后评论通道
    预算随之缩小（补检为小池检索，无需拉满 comment_candidate_n）。
    """
    if cfg is None:
        cfg = get_config().retrieval

    # Defensive: query understanding may be missing (e.g. ParseStep failed
    # non-critically and never wrote the artifact). Never let a None crash
    # retrieval -- fall back to an empty understanding built from the query.
    if qu_result is None:
        log.warning("retrieve_pipeline: qu_result is None, using empty understanding")
        qu_result = QueryUnderstandingResult(
            resolved_query=request_input.get("query", "") or "",
        )

    favorite_only = request_input.get("favorite_only", True)
    time_start = qu_result.time_range_start
    time_end = qu_result.time_range_end
    platform = qu_result.platform

    # R10：会话指代查询的检索词优先用 LLM 消解的 resolved_query（如
    # 「第三点有哪些推荐的」→「AI/职场 相关收藏推荐」）——编号/指代在
    # QU 的规则消解里不一定能解开，直接用消解词做向量检索最可靠。
    conv_resolved = (request_input.get("_conv_resolved_query") or "").strip()
    if conv_resolved:
        search_query = conv_resolved
    else:
        search_query = qu_result.embedding_query or qu_result.resolved_query or request_input.get("query", "")

    # Determine candidate n
    is_recency_or_exist = (
        qu_result.recency
        or qu_result.intent == Intent.EXIST_CHECK
        or qu_result.intent == Intent.COUNT
    )
    candidate_n = cfg.recency_top_n if is_recency_or_exist else cfg.candidate_n

    # Useful flags shared by candidate sizing and final sort.
    time_listing = qu_result.recency or qu_result.time_range_start or qu_result.time_range_end
    has_topic = _has_meaningful_topic(qu_result)

    # 时间列举查询的粗召回预算：
    #  - 纯时间列举（无实质主题，如"最近收藏了什么"）：语义 top-k 选候选会把
    #    "刚收藏但与泛问题语义不近"的条目截掉（实测新收藏排 71/73，进不了
    #    top-50 候选），而下游的时间排序只能在候选集内重排，救不回被截断的
    #    条目。故 n_results 抬到用户收藏总数（含时间窗/平台过滤），保证
    #    "召回全集 → 按时间排序 → 门控/token 预算收口" 的顺序成立。
    #  - 带主题的时间列举（如"最近收藏的美食"）：同样把召回预算抬到全量，
    #    保证"散步在收藏库里的所有美食"都进候选池（不被语义 top-k 截掉）；
    #    主题约束由下方排序块的"相关性地板"剪尾保证——时间排序只在这些
    #    主题候选内进行，不会把最近收藏的无主题视频卷到最前。
    if time_listing:
        full_count = count_with_filters(
            account_ids=account_ids,
            time_start=qu_result.time_range_start,
            time_end=qu_result.time_range_end,
            platform=platform,
            favorite_only=favorite_only,
        )
        if full_count > 0:
            candidate_n = max(candidate_n, full_count)

    # Unbounded mode: the user did NOT ask for a specific count or time window.
    # Aggregation / summary queries want breadth (the whole主题范畴), not a
    # hard top_n cap. Widen recall and the fusion truncation accordingly.
    # Also force unbounded when the user asks to classify the collection
    # ("将收藏分类") — classification needs the whole set, not a top_n slice.
    want_classify = getattr(qu_result, "want_classify", False)
    limit_count = getattr(qu_result, "limit_count", None)

    # ── eff_top_n（2026-09 起仅作 recall_meta 元数据，不再约束输送数量）──
    # 粗召回（candidate_n，向量召回阶段）= 50（recency/存在/计数同为 50；
    #   时间列举/分类等按查询类型抬升，见下方分支）
    # ⚠️ 输送数量已不受 eff_top_n / refine_top_n / finalize_max_items 硬顶限制
    #   （2026-09 决策：有界/无界均不限数量）：主命中由收口层 rerank 后的
    #   combo 相对截断（rerank_combo_cutoff，保留 combo ≥ max×cutoff，无固定条数）
    #   把关，最终体积由 fit_budget token 收口；唯一仍生效的条数约束是用户
    #   显式 limit_count（此时 eff_top_n=limit_count）。
    # 顺序务必是"先召回全集/全库 → 排序 → 再按 limit_count（如有）截取"，
    # 而非"先粗截取后排序"
    # （否则刚收藏的项目会在语义粗截时被挤掉，时间排序救不回）。
    # 时间列举（recency/时间窗）：纯时间列举已全库抬成 candidate_n（上方块）；
    #     带主题的时间列举保持主题候选预算（时间窗过滤后即其全集）。
    #   分类(want_classify) / 聚合 / 分析（非显式限定）：宽阔召回不限数量，
    #     由组合分截断 + token 预算收口（分类需全量分组、分析需全范畴）。
    #   用户问题自带条数（limit_count，如"给我10条"）优先级最高，是唯一数量硬顶。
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

    # 补检轮粗召回预算覆盖（P0 循环）：优先于上方一切抬升；评论通道预算
    # 随之缩小（补检是小池检索，无需拉满 comment_candidate_n=200）。
    if candidate_n_override:
        candidate_n = int(candidate_n_override)
        comment_budget = max(candidate_n * 4, 20)
    else:
        comment_budget = cfg.comment_candidate_n

    user_id = request_input.get("user_id", "")

    # Vector search: main + media primary, comments supplementary — same
    # pipeline step, but with INDEPENDENT top-k budgets (用户指令：评论向量
    # 不要限制 top-k):
    #   - 主通道: main + media，按 candidate_n 语义（主要还是看主/媒体向量）
    #   - 评论通道: 独立预算 comment_candidate_n，不与主通道共享 top-k 池，
    #     否则主/媒体命中会挤占评论召回（即"限制 top-k"的根因）
    # 评论命中标记 is_comment_match，RRF 降权 —— 只补位，不干扰主命中。
    vector_results: list[dict] = []
    comment_results: list[dict] = []
    try:
        comment_weight = cfg.rrf_comment_weight
        # 查询向量只算一次，两通道复用（主 + 评论同 search_query，
        # 旧路径各自内部 embed_text → 同一文本调两次 embedding API）。
        # timeout=15：热路径快速失败（挂死时 15s 降级返回空召回，
        # 而非默认 30s 拖满才降级）；正常往返远小于此，不触发兜底。
        from omnibox_agent.services.embedding_service import embed_text
        shared_emb = embed_text(search_query, timeout=15.0)
        if shared_emb:
            vector_results = vector_search(
                query=search_query,
                user_id=user_id,
                n_results=candidate_n,
                time_start=time_start,
                time_end=time_end,
                platform=platform,
                favorite_only=favorite_only,
                vec_types=["main", "media"],
                max_pool=False,  # main+media 不去重，各自进 RRF 后分数累加
                query_emb=shared_emb,
            )
            if comment_weight > 0:
                comment_results = vector_search(
                    query=search_query,
                    user_id=user_id,
                    n_results=comment_budget,
                    time_start=time_start,
                    time_end=time_end,
                    platform=platform,
                    favorite_only=favorite_only,
                    vec_types=["comments"],
                    max_pool=True,
                    query_emb=shared_emb,
                )
        else:
            # embedding 失败已试过一次（15s 快速失败），不再让两通道各自
            # 内部重试挂死——直接空召回走降级（与旧语义一致：失败返回 []）
            log.warning("Query embedding failed (timeout=15s), skip both retrieval channels")
        log.debug("Vector search: %d primary (main+media), %d comment-supplement (independent top-k)",
                  len(vector_results), len(comment_results))
    except Exception as e:
        log.warning("Vector search failed: %s", e)

    # ── BM25 补召回通道（实验性，RRF_BM25_ENABLED 默认关）──
    # 独立于向量召回，对用户全文做词频检索，捞向量池外/弱召回的关键词精确命中；
    # 只作补召回：由收口层 rerank 门槛把关 + baseline 锚定不抬高组合分截断线。
    bm25_results: list[dict] = []
    if cfg.rrf_bm25_enabled and account_ids:
        try:
            from omnibox_agent.services.bm25_search import bm25_search, load_corpus
            corpus = load_corpus(request_input.get("user_id", ""), account_ids)
            bm25_results = bm25_search(search_query, corpus, top_n=cfg.rrf_bm25_top_n)
            log.info("bm25 supplement: %d hits (enabled)", len(bm25_results))
        except Exception as e:
            log.warning("bm25 supplement skipped: %r", e)

    # RRF scoring（向量 + 评论 + 可选 BM25 补召回通道一并融合）
    fused = _rrf_fusion(
        vector_results=vector_results,
        bm25_results=bm25_results,
        comment_results=comment_results,
        qu_tags=qu_result.tags,
        k=cfg.rrf_k,
        vector_weight=cfg.rrf_vector_weight,
        bm25_weight=cfg.rrf_bm25_weight,
        comment_weight=cfg.rrf_comment_weight,
        tag_boost_factor=cfg.tag_boost_factor,
        freshness_lambda=cfg.freshness_lambda,
        has_time_range=time_start is not None,
        is_exist_check=qu_result.intent == Intent.EXIST_CHECK,
    )

    # baseline（无 BM25）融合：供收口层锚定截断线——BM25 只补召回、不抬高 cut_line。
    baseline_rrf: dict[str, float] = {}
    if bm25_results:
        _base = _rrf_fusion(
            vector_results=vector_results,
            bm25_results=[],
            comment_results=comment_results,
            qu_tags=qu_result.tags,
            k=cfg.rrf_k, vector_weight=cfg.rrf_vector_weight,
            bm25_weight=cfg.rrf_bm25_weight, comment_weight=cfg.rrf_comment_weight,
            tag_boost_factor=cfg.tag_boost_factor, freshness_lambda=cfg.freshness_lambda,
            has_time_range=time_start is not None,
            is_exist_check=qu_result.intent == Intent.EXIST_CHECK,
        )
        baseline_rrf = {str(it["content_id"]): float(it.get("rrf_score", 0.0)) for it in _base}

    # §12.2 长期记忆 RRF 软加权：post-fusion reweight——命中偏好平台/标签的
    # 条目 rrf_score × 1.1（±10% 软加权，不硬过滤；不动 _rrf_fusion 本体）。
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

    # Sort：时间列举（纯时间/带主题）按收藏时间倒序；其余按 RRF 相关度。
    # 精召回 topk（refine_top_n）在排序后施加，保证时间列举类结果是"最近在前"。
    #
    # 带主题的时间列举（如"最近收藏的美食"）：候选池已抬到全量以保证"所有
    # 美食都在池里"，但语义召回会带入池尾上少量与主题不近的条目。这里先用
    # 语义相关性地板把尾巴剪掉，确保时间排序只在"美食"这类主题候选内进行，
    # 而不是把最近收藏的无主题内容卷到最前（用户指令：不能一股脑按时间排序）。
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

    # ── 候选层收尾：记录池内名次（§5.3 跨轮统一重算 RRF 用），统计首次检索
    #    total_count（§5.3：跨轮合并后保留该值，禁止累加），返回未收口候选池 ──
    for _idx, _it in enumerate(fused):
        _it.setdefault("_pool_ranks", []).append(_idx)

    total_count = len(fused)
    if qu_result.intent == Intent.COUNT:
        # Pure count queries report the user's library size with filters but
        # WITHOUT keywords — a plain filtered COUNT, no FULLTEXT/LIKE — so
        # "how many" stays accurate instead of keyword-gated at 0.
        total_count = count_with_filters(
            account_ids=account_ids,
            time_start=time_start,
            time_end=time_end,
            platform=platform,
            favorite_only=favorite_only,
        )

    return CandidatePool(items=fused, recall_meta={
        "search_query": search_query,
        "eff_top_n": eff_top_n,
        "time_listing": time_listing,
        "total_count": total_count,
        "limit_count": limit_count,
        # BM25 补召回护栏所需的来源标记 + 无 BM25 基线 rrf（见 retrieve_pipeline 收口）
        "vec_ids": {str(it.get("content_id")) for it in vector_results},
        "bm25_ids": {str(it.get("content_id")) for it in bm25_results},
        "baseline_rrf": baseline_rrf,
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

    # Defensive: query understanding may be missing (e.g. ParseStep failed
    # non-critically and never wrote the artifact). Never let a None crash
    # retrieval -- fall back to an empty understanding built from the query.
    if qu_result is None:
        log.warning("retrieve_pipeline: qu_result is None, using empty understanding")
        qu_result = QueryUnderstandingResult(
            resolved_query=request_input.get("query", "") or "",
        )

    pool = retrieve_candidates(qu_result, account_ids, request_input, cfg)
    fused = pool.items
    search_query = pool.recall_meta["search_query"]
    time_listing = pool.recall_meta["time_listing"]
    total_count = pool.recall_meta["total_count"]
    limit_count = pool.recall_meta["limit_count"]
    want_classify = getattr(qu_result, "want_classify", False)

    if not time_listing:
        # ── 精召回（rerank）：RRF 融合 + LT 软加权 + 排序之后 ──
        # 门控（RAG_TWO_STAGE_RETRIEVAL_DESIGN.md §2）——精排覆盖所有语义检索，
        # 无论是否显式指定条数；「没指定条数」同样精排。仅排除：
        #   1. COUNT / EXIST_CHECK（计数/存在检查，结果只取 total_count，精排无意义）
        #   2. want_classify（分类需全量分组，精排会卷乱分组）
        # 时间列举（time_listing）由外层 if 排除（走时间排序分支，不进精排）。
        # 为何不依赖 intent==SEARCH_AND_SUMMARIZE 正向判定：线上 QU 走用户 LLM
        # （deepseek-v4-flash），实测把所有「推荐 N 条 X」都判成 GENERAL_LIST
        # （从不输出 search_and_summarize），正向判定会让精排大面积漏触发——排除法。
        intent_is_semantic = (
            qu_result.intent not in (Intent.COUNT, Intent.EXIST_CHECK)
            and not want_classify
        )
        if cfg.rerank_enabled and cfg.rerank_api_key and intent_is_semantic:
            # 评论命中不进精排：is_comment_match 附尾不变量（下方截取块）会把
            # 评论条目强制扔回队尾，精排信号对评论条目被完全废掉，行为自相
            # 矛盾——评论通道保持 RRF 降权 + 附尾不变量。
            cands = [it for it in fused
                     if not it.get("is_comment_match")]
            # 精排覆盖全部粗排召回的非评论候选（不截到 rerank_max_candidates）：
            # 分批交给 rerank_service 处理（每批 ≤ rerank_max_candidates 单次请求）。
            # 空候选短路：fused 全是评论命中（或为空）时 cands 为空，SiliconFlow
            # documents 要求 ≥1，空列表必然 4xx——不短路会白付一次必败往返。
            if cands:
                try:
                    from omnibox_agent.services.rerank_service import rerank
                    # rerank 服务内部把 relevance_score 写回 item["rerank_score"]
                    # （0~1，不覆盖 rrf_score）；随后按组合分
                    # （rrf_score × rerank_score）定序——单信号各有病灶，
                    # 相乘互相纠偏（quality_gate.combo_score docstring）。
                    ordered = rerank(search_query, cands, top_n=len(cands))
                    # 组合分定序（用户决策 2026-09-07）：rerank 返回按
                    # rerank_score 降序，此处重排为 combo 降序——后续
                    # fit_budget / finalize 均按 combo 收口，口径一致。
                    ordered.sort(key=combo_score, reverse=True)
                    # ── BM25 补召回护栏 G1：BM25-only 新候选需 rerank ≥ floor ──
                    # 只对「BM25 召回、向量未召回」的条目设语义门槛；向量命中条目
                    # 已有 embedding 语义背书，不设此门槛。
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
                    # content_id 统一 str 化后再建集合：Chroma metadata 为 str、
                    # _extract_content_id 兜底为 int，混型会让 ordered_ids 集合与
                    # rest 里的 content_id 无法 match，导致 ordered 里的条目被
                    # rest 重复追加（同一内容出现两次）。fused 本身已由
                    # _rrf_fusion 的 dict 保证 content_id 唯一，此处只对齐类型。
                    ordered_ids = {str(it["content_id"]) for it in ordered}
                    # 组合分相对截断（用户决策 2026-09-07）——DAG sub-task
                    # 检索直接消费本函数 fused_items，不经过 finalize_retrieval，
                    # 必须在此处套同一截断（finalize 侧同口径）。
                    # 相对截断替代绝对阈值（rerank_threshold）+ 固定 top N
                    # （rerank_keep_top_n）：embedding-3 相似度被压缩在窄带
                    # （0.36~0.65），绝对阈值 0.02 挡不住泛化 query 的无关尾
                    # （无关 rerank 也 0.9 假高）；固定条数无法随池规模自适应。
                    # 保留 combo ≥ max(combo) × rerank_combo_cutoff，5 query
                    cutoff = float(cfg.rerank_combo_cutoff)
                    if cutoff > 0:
                        # ⚠️ 剔除后直接以 ordered 为准：追加 rest 会把被过滤的
                        # 低置信追加回来（rest 全是 combo<阈值 的）。
                        # 但 fused 里的评论命中未参与精排（cands 已过滤），
                        # 必须保留附尾（评论附尾不变量），否则被整体丢弃。
                        # ── 护栏 G2：截断线锚定「无 BM25」基线 max ──
                        # BM25 抬 top 会把 cut_line 顶高、误杀只命中向量的边缘条目；
                        # 用无 BM25 的 baseline rrf 重算 anchor，BM25 只补召回不抬线。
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
                    # 降级可观测（设计 §4.10：禁止静默吞异常）；fused 保持原 rrf 顺序
                    from omnibox_agent.agent.events import emit_trace
                    emit_trace("qa.rerank_fallback", phase="qa",
                                data={"reason": str(e)[:200]})

    # Statistics derived from the fused set (consistent with what is shown).
    # total_count 已由候选层统计（COUNT 走 count_with_filters；§5.3 首次检索值）。
    platform_dist: dict[str, int] = {}
    for item in fused:
        pn = item.get("platform_name") or item.get("platform") or "unknown"
        platform_dist[pn] = platform_dist.get(pn, 0) + 1

    # 输送数量不再按 eff_top_n / refine_top_n / finalize_max_items 截断
    # （2026-09 决策：有界/无界均不限输送数量）：主命中已由上方组合分相对截断
    # 把关，仅当用户显式条数（limit_count）时按此截断；评论补充通道不截断、
    # 附加在主命中之后（用户指令：评论向量不要限制 top-k）。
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

    # Enrich fused items with summary text：为 Chroma document 缺失的条目补
    # summary 兜底（见 _enrich_fused_items）。
    _enrich_fused_items(top_n, content_map)

    # Ask 追踪：检索完成（§4.2 qa.retrieve）—— 记录命中数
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
        # vector_results 在候选层重构后只存在于 retrieve_candidates 内部；
        # 该字段无消费方，置空避免 NameError（与收口层返回一致）。
        vector_results=[],
        fulltext_results=[],
        fused_items=top_n,
        total_count=total_count,
        platform_dist=platform_dist,
        content_map=content_map,
    )


# ── 最终收口层（三阶段方案 §4：候选层之上的唯一收口点） ─────────────────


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
    # max_override：BM25 补召回护栏 G2 用「无 BM25 基线」锚定截断线，
    # 使 BM25 命中只补召回、不抬高 cut_line（缺省时按原逻辑取当前 max）。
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
            it["rrf_score"] = sum(
                1.0 / (rrf_k + r + 1) for r in it["_pool_ranks"])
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
    # 补检项按（轮次, 轮内名次）保序，哨兵分递减——fit_budget 按分重排后
    # 全部位于初始候选之后，且轮间/轮内顺序不变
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
    est_max_chars: int | None = None,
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

    # 1. 跨轮按 content_id 去重（按轮次顺序遍历 → 保留初始轮代表；
    #    同一 content_id 同时命中主通道与评论通道时保留主通道代表）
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

    # 2. 全局重排：排除法门控与现状精排同口径（非时间列举、非计数/存在、非分类）
    time_listing = bool(original_qu.recency or original_qu.time_range_start
                        or original_qu.time_range_end)
    want_classify = bool(getattr(original_qu, "want_classify", False))
    intent_is_semantic = (
        original_qu.intent not in (Intent.COUNT, Intent.EXIST_CHECK)
        and not want_classify
    )
    rerank_usable = bool(retrieval_cfg.rerank_enabled
                         and retrieval_cfg.rerank_api_key)
    if intent_is_semantic and not time_listing and rerank_usable and mains:
        search_query = (original_qu.embedding_query
                        or original_qu.resolved_query or "")
        try:
            from omnibox_agent.services.rerank_service import rerank
            ordered = rerank(search_query, mains, top_n=len(mains))
            # 低置信剔除（用户决策：低置信内容不召回）：精排 relevance_score
            # 低于阈值的候选直接移除——不再出现在 fused_items/引用角标、不给
            # LLM。仅对本次真正精排过的 item 生效（rerank 失败回退 RRF 的分支
            # 无 rerank_score，fail-open 保持现状）。cutoff 0 视为停用。
            # 组合分定序（用户决策 2026-09-07）：rerank 返回按 rerank_score
            # 降序，此处重排为 combo 降序——后续 fit_budget 均按 combo 收口。
            ordered.sort(key=combo_score, reverse=True)
            cutoff = float(retrieval_cfg.rerank_combo_cutoff)
            if cutoff > 0:
                # ⚠️ 剔除后直接以 ordered 为准：追加 rest 会把被过滤的
                # 低置信追加回来，等于没剔（rest 里全是 combo<阈值 的）。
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
        mains = _merge_order_without_rerank(
            mains, retrieval_cfg.rrf_k,
            semantic=intent_is_semantic and not time_listing)

    # 2.5 话题检索记忆排序微调（§19，问题③修复）：统一排序之后、截断之前——
    # 乘 fit_budget 实际读取的权威排序分（组合分 combo_score），精排 /
    # 统一重算 / 保序三条定序路径一视同仁，不再被定序覆盖。软信号只换
    # 相近分条目；加权后按同一权威分重排，使微调能影响截断边界。
    # 只改分不改成员；无 user_id 或无命中时零改动。
    if user_id and mains:
        try:
            from omnibox_agent.services.retrieval_memory import apply_topic_boost
            if apply_topic_boost(mains, user_id,
                                 original_qu.resolved_query or ""):
                mains.sort(key=combo_score, reverse=True)
        except Exception:  # noqa: BLE001 —— 微调 best-effort
            pass

    # 3. 截断（非评论）：仅用户显式条数（limit_count）生效——20/50 内部数量
    #    硬顶已移除（2026-09 决策：有界/无界都不限输送数量，主命中质量由上方
    #    组合分相对截断把关，最终体积由 fit_budget token 收口）。评论附尾不受限。
    if limit_count and limit_count > 0:
        mains = mains[:int(limit_count)]
    final_items = mains + comments

    # 4. 统计：total_count 保留首次检索统计值（§5.3）；平台分布按最终集合重算
    total_count = (initial_total_count
                   if initial_total_count is not None else len(final_items))
    platform_dist: dict[str, int] = {}
    for item in final_items:
        pn = item.get("platform_name") or item.get("platform") or "unknown"
        platform_dist[pn] = platform_dist.get(pn, 0) + 1

    # 5. 一次详情加载（SQL）+ 富化（验收 #13：详情先于预算、全程只调一次）
    top_ids = [item["content_id"] for item in final_items]
    content_details = get_content_by_ids(top_ids, account_ids)
    content_map = {c["id"]: c for c in content_details}
    _enrich_fused_items(final_items, content_map)

    # 6. 唯一一次 fit_budget（从 RetrieveStep 迁入；预算选择与现状语义一致，
    #    失败保留全量——与现状 fail-open 一致）
    if fit_budget_field is not None:
        # 组件化（规格 §3.3）：调用方注入预算档（DAG 用 creative_context_token_budget）。
        budget = int(getattr(generation_cfg, fit_budget_field))
    else:
        # 2026-09 决策：有界/无界 token 统一 12000（不因有界而压缩上下文）；
        # 分支保留读取各自字段，便于将来再分离调参。
        budget = (
            generation_cfg.unbounded_context_token_budget
            if not original_qu.explicit_limit or want_classify
            else generation_cfg.context_token_budget
        )
    try:
        from omnibox_agent.services.quality_gate import fit_budget
        _fit_kwargs: dict = {}
        if top_k_complete is not None:
            _fit_kwargs["top_k_complete"] = int(top_k_complete)
        if est_keys is not None:
            _fit_kwargs["est_keys"] = tuple(est_keys)
        if est_max_chars is not None:
            _fit_kwargs["est_max_chars"] = int(est_max_chars)
        final_items = fit_budget(final_items, budget, **_fit_kwargs)
    except Exception as e:
        log.warning("finalize fit_budget failed (keep full): %s", e)

    # Ask 追踪：检索完成（与现状 qa.retrieve 同口径）
    from omnibox_agent.agent.events import emit_trace
    emit_trace("qa.retrieve", phase="qa",
                data={
                    "rewritten_query": (getattr(original_qu, "rewritten_query", None) or "")[:200],
                    "hit_count": len(final_items),
                    "top_k": len(final_items),
                    "platforms": platform_dist,
                })

    return RetrievalOutput(
        vector_results=[],
        fulltext_results=[],
        fused_items=final_items,
        total_count=total_count,
        platform_dist=platform_dist,
        content_map=content_map,
    )


def _rrf_fusion(
    vector_results: list[dict],
    bm25_results: list[dict],
    qu_tags: list[str],
    k: int = 60,
    vector_weight: float = 0.6,
    bm25_weight: float = 0.2,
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

    # Vector channel (main/media — the primary signal)
    # main 和 media 不做 max_pool 去重，各自独立进 RRF：
    #   - 同一 content_id 的 main 向量 rank=3 → rrf_main = w/(k+4)
    #   - 同一 content_id 的 media 向量 rank=20 → rrf_media = w/(k+21)
    #   - 该内容总分 = rrf_main + rrf_media（scores dict 累加）
    # 这就是"main 和 media 放一起当一个内容计算分数"——两个视角各自匹配，
    # 都贡献分数。标题和图片都匹配查询的内容天然比只匹配标题的排更前。
    for rank, item in enumerate(vector_results):
        cid = item["content_id"]
        # RRF × 向量相似度（用户决策 2026-09-01）：纯 RRF 只编码排名、丢弃
        # Chroma 相似度，rank 10 附近相邻名次分差仅 ~0.0001（k=60 调和衰减
        # 扁平），相关/无关几乎同分（实测 印尼踩坑 rrf=0.0104 sim=0.4695 vs
        # 那远山 rrf=0.0101 sim=0.4003）。乘上 sim 后相关全部前置、无关被压后，
        # 分界清晰（相关 ≥0.0045 vs 无关 <0.0041）。sim 缺省（BM25 等）不乘。
        rrf = vector_weight / (k + rank + 1)
        sim = float(item.get("score", 0.0) or 0.0)
        if sim > 0:
            rrf = rrf * sim
        scores[cid] = scores.get(cid, 0.0) + rrf
        # 合并 document：第一条（如 main）进 metadata，后续（如 media）的
        # document 补到 media_text / main_text，供 prompt 渲染。
        if cid not in metadata:
            metadata[cid] = item
        else:
            existing = metadata[cid]
            doc = (item.get("document") or "").strip()
            vt = item.get("vec_type", "")
            if doc and vt == "media":
                existing.setdefault("media_text", doc)
            elif doc and vt == "main":
                existing.setdefault("main_text", doc)

    # BM25 channel
    for rank, item in enumerate(bm25_results):
        cid = item["content_id"]
        rrf = bm25_weight / (k + rank + 1)
        scores[cid] = scores.get(cid, 0.0) + rrf
        if cid not in metadata:
            metadata[cid] = item

    # Comment supplement channel (never primary, never displacing).
    # comment_weight <= 0 disables the channel entirely (rollback switch).
    if comment_weight > 0:
        for rank, item in enumerate(comment_results or []):
            cid = item["content_id"]
            rrf = comment_weight / (k + rank + 1)
            sim = float(item.get("score", 0.0) or 0.0)
            if sim > 0:
                rrf = rrf * sim
            scores[cid] = scores.get(cid, 0.0) + rrf
            if cid not in metadata:
                meta = dict(item)
                meta["is_comment_match"] = True
                metadata[cid] = meta
            # Note already matched via main/media → keep primary metadata and
            # do NOT flag it as a comment match (primary evidence exists).

    # Tag soft boost
    if qu_tags:
        for cid in list(scores.keys()):
            meta = metadata.get(cid, {})
            item_tags = _parse_tags(meta.get("tags", ""))
            if _any_tag_match(qu_tags, item_tags):
                scores[cid] *= (1.0 + tag_boost_factor)

    # Conditional freshness decay (only when no explicit time range and not exist_check)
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

    # Build result list
    result = []
    for cid, rrf_score in scores.items():
        meta = dict(metadata.get(cid, {}))
        meta["content_id"] = cid
        meta["rrf_score"] = rrf_score
        result.append(meta)

    return result




def _any_tag_match(qu_tags: list[str], item_tags: list[str]) -> bool:
    """Check if any query tag matches any item tag."""
    qu_set = {t.lower() for t in qu_tags}
    item_set = {t.lower() for t in item_tags}
    return bool(qu_set & item_set)




