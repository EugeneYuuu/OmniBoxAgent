"""P2 受控检索工具集（RAG-Agent三阶段升级方案 §17/§18）。

五类工具（全部只读检索型，白名单注册后才对模型暴露）：

  - semantic_search(query)：语义检索补充候选（复用候选层管线）
  - filtered_search(query, platform?, time_range?, tags?)：按平台/时间收紧
    过滤检索（tags 维持 RRF boost 语义，不引入硬过滤，§5.2/§15）
  - temporal_search(query, time_range?/time_start?/time_end?)：时间范围内
    按收藏时间排序检索（时序结果契约）
  - count_search(query?, platform?, time_range?)：count_with_filters 计数，
    返回结构化事实（写入 RetrievalLoopState.facts，不进 fused_items）
  - expand_related(anchor_content_id, limit?)：取锚点内容的现有向量为
    query，同租户（user_id）内做向量近邻召回，按相似度截断至
    max_results_per_search（串行标记：依赖锚点结果，§17.1 一票否决）

治理（§17.1 红线）：
  - 全部工具共用一个 ToolGovernance 实例（semaphore / 日预算共享，不复制
    reflective/mcp 各持独立实例的旧缺陷）；
  - 每次调用经 AgentTool.run() → before/around/after hook（tool_start/
    tool_done 审计语义保留）；
  - 每次执行先查完整检索缓存（key 携带向量/详情双版本，§19）——缓存
    命中也计入治理与预算（模型确实发生了调用动作）；
  - user_id / account_ids 强制来自路由层注入值（context 由调度器组装，
    工具不得自行解析）；工具参数转换为完整 QU 的合法收紧 patch（§18）。

执行器契约：executor(args, context) -> str；结构化结果写入
context["sink"]（{"type": "candidates"|"fact"|"error", ...}），返回值是
给决策模型的短文本反馈。业务失败不抛异常（写 error sink）；基础设施
错误（ExecutorBusyError 等）向上抛给调度器分级（§17.1 错误即消息）。

缓存键口径：canonical args + **实际生效过滤**（patch 后 QU 的 effective
filters）——查询与过滤完全一致才命中（§20 #4）。
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from typing import Any, Callable

from omnibox_agent.agent.tool import AgentTool
from omnibox_agent.core.config import get_config
from omnibox_agent.core.llm_types import ToolDefinition

log = logging.getLogger(__name__)

# ── 命名时间窗（闭集：未列出的取值 → 参数错误） ─────────────────────────

_NAMED_RANGES: dict[str, Callable[[], tuple[datetime | None, datetime | None]]] = {
    "today": lambda: (
        datetime.now().replace(hour=0, minute=0, second=0, microsecond=0), None),
    "this_week": lambda: (
        datetime.now().replace(hour=0, minute=0, second=0, microsecond=0)
        - timedelta(days=datetime.now().weekday()), None),
    "this_month": lambda: (
        datetime.now().replace(day=1, hour=0, minute=0, second=0, microsecond=0),
        None),
    "this_year": lambda: (
        datetime.now().replace(month=1, day=1, hour=0, minute=0, second=0,
                               microsecond=0), None),
    "recent_7_days": lambda: (datetime.now() - timedelta(days=7), None),
    "recent_30_days": lambda: (datetime.now() - timedelta(days=30), None),
    "recent_90_days": lambda: (datetime.now() - timedelta(days=90), None),
    "recent_365_days": lambda: (datetime.now() - timedelta(days=365), None),
}


def _iso(dt: datetime | None) -> str | None:
    return dt.isoformat() if dt is not None else None


def expand_time_range(name: Any) -> tuple[str | None, str | None]:
    """命名时间窗 → (time_start_iso, time_end_iso)；未知取值返回 (None, None)。"""
    if not isinstance(name, str) or name.strip() not in _NAMED_RANGES:
        return None, None
    ts, te = _NAMED_RANGES[name.strip()]()
    return _iso(ts), _iso(te)


def parse_iso(value: Any) -> datetime | None:
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip())
    except ValueError:
        return None


# ── 执行器公共件 ────────────────────────────────────────────────────────

def _effective_filters(qu: Any, request_input: dict | None) -> dict:
    """实际生效的检索过滤（QU 继承 + 只收紧 patch 后）——缓存 key 闭集维度。"""
    ri = request_input or {}
    return {
        "platform": (getattr(qu, "platform", None) or None),
        "time_start": _iso(getattr(qu, "time_range_start", None)),
        "time_end": _iso(getattr(qu, "time_range_end", None)),
        "favorite_only": bool(ri.get("favorite_only", True)),
        "tags": sorted(str(t) for t in (getattr(qu, "tags", None) or [])),
        "author": getattr(qu, "author", None),
        "content_kind": getattr(qu, "content_kind", None),
    }


def _items_text(items: list[dict]) -> str:
    return "\n".join(
        f"- {it.get('title') or ''} (content://{it.get('content_id')})："
        f"{str(it.get('document') or '')[:120]}"
        for it in items)


def _cap_items(items: list[dict], cap_n: int) -> list[dict]:
    mains = [it for it in items if not it.get("is_comment_match")][:cap_n]
    comments = [it for it in items if it.get("is_comment_match")][:cap_n]
    return mains + comments


def _cache_key(c: dict, tool_name: str, canonical_args: dict, qu: Any) -> tuple:
    from omnibox_agent.services.retrieval_cache import make_cache_key
    return make_cache_key(
        tool_name, canonical_args,
        _effective_filters(qu, c.get("request_input")),
        c.get("user_id", ""), c.get("account_ids") or [])


def _cache_lookup(c: dict, tool_name: str, canonical_args: dict, qu: Any) -> Any | None:
    from omnibox_agent.services.retrieval_cache import cache_get
    return cache_get(_cache_key(c, tool_name, canonical_args, qu))


def _cache_store(c: dict, tool_name: str, canonical_args: dict, qu: Any,
                 value: dict) -> None:
    from omnibox_agent.services.retrieval_cache import cache_put
    cache_put(_cache_key(c, tool_name, canonical_args, qu), value)


async def _recall_with_qu(c: dict, qu: Any, query: str) -> list[dict]:
    """候选层召回（同步检索经 run_blocking）：继承/收紧后的 QU + 剥离消解键。"""
    from omnibox_agent.agent.loop import run_blocking
    from omnibox_agent.services.ask_orchestrator import retrieve_candidates

    loop_cfg = c.get("loop_cfg")
    cap_n = int(getattr(loop_cfg, "max_results_per_search", 15)) if loop_cfg else 15
    ri = {**(c.get("request_input") or {}), "query": query}
    ri.pop("_conv_resolved_query", None)

    def _run() -> list[dict]:
        pool = retrieve_candidates(
            qu, c.get("account_ids") or [], ri,
            c.get("retrieval_cfg"),
            candidate_n_override=cap_n,
        )
        return _cap_items(list(pool.items or []), cap_n)

    return await run_blocking(_run)


def _inherit_qu(base_qu: Any, query: str) -> Any:
    from omnibox_agent.services.retrieval_loop import _inherit_qu as _inherit
    return _inherit(base_qu, query)


def _apply_patch(qu: Any, sanitized: dict) -> Any:
    from omnibox_agent.services.multi_query_retrieval import _apply_filters_patch
    return _apply_filters_patch(qu, sanitized)


def _sanitize(patch: dict, base_qu: Any) -> dict:
    from omnibox_agent.services.multi_query_retrieval import sanitize_filters_patch
    return sanitize_filters_patch(patch, base_qu)


# ── 执行器（executor(args, context) -> str，结构化结果写 sink） ──────────

async def _exec_semantic_search(args: dict, context: dict | None) -> str:
    c = context or {}
    query = str(args.get("query") or "").strip()
    qu = _inherit_qu(c["base_qu"], query)
    canonical = {"query": query}
    hit = _cache_lookup(c, "semantic_search", canonical, qu)
    if hit is not None:
        c["sink"].update(hit)
        return hit.get("text") or "命中（缓存）"
    items = await _recall_with_qu(c, qu, query)
    text = f"命中 {len(items)} 条：\n{_items_text(items)}" if items \
        else "未命中收藏内容。"
    value = {"type": "candidates", "items": items, "text": text}
    _cache_store(c, "semantic_search", canonical, qu, value)
    c["sink"].update(value)
    return text


async def _exec_comment_search(args: dict, context: dict | None) -> str:
    """评论向量补检：以改写词在收藏评论向量中检索（正文未命中时优先），
    命中以 is_comment_match 标记并入合并池（组件化规格 §3.2，承接原
    _retrieve_comments_fallback 语义；收口层规则不变：comment-only 最高 sparse）。"""
    c = context or {}
    query = str(args.get("query") or "").strip()
    canonical = {"query": query}
    qu = _inherit_qu(c["base_qu"], query)
    hit = _cache_lookup(c, "comment_search", canonical, qu)
    if hit is not None:
        c["sink"].update(hit)
        return hit.get("text") or "命中（缓存）"

    from omnibox_agent.agent.loop import run_blocking
    from omnibox_agent.services.vector_search import vector_search
    from omnibox_agent.services.chunk_retrieval import aggregate_chunk_hits
    from omnibox_agent.services.retrieval_store import get_content_by_ids

    user_id = c.get("user_id", "")
    account_ids = c.get("account_ids") or []
    platform = getattr(qu, "platform", None)
    ri = c.get("request_input") or {}
    favorite_only = bool(ri.get("favorite_only", True))
    filters = {
        "user_id": user_id,
        "platform": platform,
        "time_start": getattr(qu, "time_range_start", None),
        "time_end": getattr(qu, "time_range_end", None),
        "author": getattr(qu, "author", None),
        "content_kind": getattr(qu, "content_kind", None),
        "source_kinds": ["comment"],
    }
    try:
        results = await run_blocking(
            vector_search,
            query=query, user_id=user_id, n_results=20 * 4,
            time_start=getattr(qu, "time_range_start", None),
            time_end=getattr(qu, "time_range_end", None),
            platform=platform, favorite_only=favorite_only,
            source_kinds=["comment"],
            filters=filters,
        )
    except Exception as e:  # noqa: BLE001 —— 检索失败 → isError 反馈
        c["sink"] = {"type": "error", "message": f"comment_search 执行失败：{str(e)[:200]}"}
        return "评论向量检索失败"
    if not results:
        value = {"type": "candidates", "items": [],
                 "text": "评论向量未命中收藏内容。"}
        _cache_store(c, "comment_search", canonical, qu, value)
        c["sink"].update(value)
        return value["text"]

    items = await run_blocking(aggregate_chunk_hits, results, keep_top=20)
    for it in items:
        it["is_comment_match"] = True
    top_ids = [d.get("content_id") for d in items if d.get("content_id")]
    if top_ids:
        try:
            details = await run_blocking(get_content_by_ids, top_ids, account_ids)
            content_map = {dd.get("id"): dd for dd in details}
            for it in items:
                _cid = it.get("content_id")
                detail = content_map.get(_cid)
                if detail is None and isinstance(_cid, str) and _cid.isdigit():
                    detail = content_map.get(int(_cid))
                if detail:
                    summary = detail.get("summary", "") or ""
                    it.setdefault("summary", summary)
                    it.setdefault("content", summary)
        except Exception:  # noqa: BLE001 —— 详情富化 best-effort
            pass
    text = (f"评论向量命中 {len(items)} 条：\n{_items_text(items)}" if items
            else "评论向量未命中收藏内容。")
    value = {"type": "candidates", "items": items, "text": text}
    _cache_store(c, "comment_search", canonical, qu, value)
    c["sink"].update(value)
    return text


async def _exec_filtered_search(args: dict, context: dict | None) -> str:
    c = context or {}
    base_qu = c["base_qu"]
    query = str(args.get("query") or "").strip()
    sanitized = _sanitize({
        "platform": args.get("platform"),
        "time_start": args.get("time_start"),
        "time_end": args.get("time_end"),
        "tags": args.get("tags"),
        "author": args.get("author"),
        "content_kind": args.get("content_kind"),
    }, base_qu)                                    # 只收紧（§18）
    canonical = {"query": query, **sanitized}
    qu = _apply_patch(_inherit_qu(base_qu, query), sanitized)
    hit = _cache_lookup(c, "filtered_search", canonical, qu)
    if hit is not None:
        c["sink"].update(hit)
        return hit.get("text") or "命中（缓存）"
    items = await _recall_with_qu(c, qu, query)
    text = f"命中 {len(items)} 条：\n{_items_text(items)}" if items \
        else "未命中收藏内容。"
    value = {"type": "candidates", "items": items, "text": text}
    _cache_store(c, "filtered_search", canonical, qu, value)
    c["sink"].update(value)
    return text


async def _exec_temporal_search(args: dict, context: dict | None) -> str:
    c = context or {}
    base_qu = c["base_qu"]
    query = str(args.get("query") or "").strip()
    sanitized = _sanitize({
        "platform": None,
        "time_start": args.get("time_start"),
        "time_end": args.get("time_end"),
    }, base_qu)
    if not (sanitized.get("time_start") or sanitized.get("time_end")):
        c["sink"] = {"type": "error",
                     "message": "temporal_search 需要至少一个有效时间边界"
                                "（time_range / time_start / time_end，且须为"
                                "原时间范围的子集）"}
        return "参数错误：缺少有效时间边界"
    canonical = {"query": query, **sanitized}
    qu = _apply_patch(_inherit_qu(base_qu, query), sanitized)
    hit = _cache_lookup(c, "temporal_search", canonical, qu)
    if hit is not None:
        c["sink"].update(hit)
        return hit.get("text") or "命中（缓存）"
    items = await _recall_with_qu(c, qu, query)
    lines = [
        f"- {it.get('title') or ''} (content://{it.get('content_id')})："
        f"收藏于 {it.get('collected_at') or '未知时间'}"
        for it in items
    ]
    text = (f"按时间排序命中 {len(items)} 条：\n" + "\n".join(lines)) \
        if items else "时间范围内未命中收藏内容。"
    value = {"type": "candidates", "items": items, "text": text}
    _cache_store(c, "temporal_search", canonical, qu, value)
    c["sink"].update(value)
    return text


async def _exec_count_search(args: dict, context: dict | None) -> str:
    c = context or {}
    base_qu = c["base_qu"]
    sanitized = _sanitize({
        "platform": args.get("platform"),
        "time_start": args.get("time_start"),
        "time_end": args.get("time_end"),
        "author": args.get("author"),
        "content_kind": args.get("content_kind"),
    }, base_qu)                                    # 只收紧（§18）
    # 计数过滤 = base QU 范围 ∩ patch（QU 语义：patch 只收紧）
    qu = _apply_patch(base_qu, sanitized)
    canonical = {
        "query": args.get("query") or "",
        "platform": getattr(qu, "platform", None),
        "time_start": _iso(getattr(qu, "time_range_start", None)),
        "time_end": _iso(getattr(qu, "time_range_end", None)),
        "author": getattr(qu, "author", None),
        "content_kind": getattr(qu, "content_kind", None),
    }
    hit = _cache_lookup(c, "count_search", canonical, qu)
    if hit is not None:
        c["sink"].update(hit)
        return hit.get("text") or "计数（缓存）"
    from omnibox_agent.agent.loop import run_blocking
    from omnibox_agent.services.retrieval_store import count_with_filters_checked
    result = await run_blocking(
        count_with_filters_checked,
        account_ids=c.get("account_ids") or [],
        time_start=getattr(qu, "time_range_start", None),
        time_end=getattr(qu, "time_range_end", None),
        platform=getattr(qu, "platform", None),
        favorite_only=bool((c.get("request_input") or {}).get("favorite_only", True)),
        keywords=list(getattr(qu, "keywords", []) or []),
        author=getattr(qu, "author", None),
        content_kind=getattr(qu, "content_kind", None),
    )
    if not result.ok:
        raise RuntimeError(f"count unavailable: {result.error}")
    total = result.total
    fact = {
        "tool": "count_search",
        "query": args.get("query") or "",
        "filters": {
            "platform": getattr(qu, "platform", None),
            "time_start": _iso(getattr(qu, "time_range_start", None)),
            "time_end": _iso(getattr(qu, "time_range_end", None)),
            "keywords": list(getattr(qu, "keywords", []) or []),
            "author": getattr(qu, "author", None),
            "content_kind": getattr(qu, "content_kind", None),
        },
        "total_count": int(total),
    }
    text = (f"符合过滤条件的内容共 {int(total)} 条"
            f"（platform={getattr(qu, 'platform', None) or '全部'}，"
            f"时间窗={_iso(getattr(qu, 'time_range_start', None)) or '不限'}"
            f" ~ {_iso(getattr(qu, 'time_range_end', None)) or '不限'}）")
    value = {"type": "fact", "fact": fact, "text": text}
    _cache_store(c, "count_search", canonical, qu, value)
    c["sink"].update(value)
    return text


async def _exec_expand_related(args: dict, context: dict | None) -> str:
    c = context or {}
    base_qu = c["base_qu"]
    loop_cfg = c.get("loop_cfg")
    cap_n = int(getattr(loop_cfg, "max_results_per_search", 15)) if loop_cfg else 15
    anchor = int(args.get("anchor_content_id") or 0)
    limit = min(int(args.get("limit") or cap_n), cap_n)
    canonical = {"anchor_content_id": anchor, "limit": limit}
    user_id = c.get("user_id", "")
    hit = _cache_lookup(c, "expand_related", canonical, base_qu)
    if hit is not None:
        c["sink"].update(hit)
        return hit.get("text") or "扩展命中（缓存）"
    if not user_id:
        c["sink"] = {"type": "error", "message": "缺少 user_id，无法定位锚点向量"}
        return "参数错误：缺少 user_id"

    from omnibox_agent.agent.loop import run_blocking
    from omnibox_agent.services.vector_search import vector_search
    from omnibox_agent.services.chunk_retrieval import aggregate_chunk_hits
    emb = await run_blocking(_fetch_anchor_embedding, anchor, user_id)
    if emb is None:
        c["sink"] = {"type": "error",
                     "message": f"锚点内容 content://{anchor} 不存在或无可用向量"}
        return f"锚点 content://{anchor} 不存在"

    def _run_search() -> list[dict]:
        # 同租户向量近邻召回：锚点现有 chunk 向量作 query（§17 算法定义）。
        # n_results 按 chunk 口径放大，聚合后取前 limit 条笔记。
        hits = vector_search(
            query="", user_id=user_id, n_results=(limit + 2) * 4,
            time_start=getattr(base_qu, "time_range_start", None),
            time_end=getattr(base_qu, "time_range_end", None),
            platform=getattr(base_qu, "platform", None),
            query_emb=emb, source_kinds=["body", "media"])
        return aggregate_chunk_hits(hits, keep_top=limit + 2)

    hits = await run_blocking(_run_search)
    items: list[dict] = []
    for it in hits or []:
        if str(it.get("content_id")) == str(anchor):
            continue                                 # 剔除锚点自身
        it = dict(it)
        it["_pool_ranks"] = [len(items)]              # 按相似度序记名次
        items.append(it)
        if len(items) >= limit:
            break
    text = f"扩展命中 {len(items)} 条：\n{_items_text(items)}" if items \
        else "锚点周围无相关内容。"
    value = {"type": "candidates", "items": items,
             "anchor_content_id": anchor, "text": text}
    _cache_store(c, "expand_related", canonical, base_qu, value)
    c["sink"].update(value)
    return text


def _fetch_anchor_embedding(anchor_content_id: int, user_id: str) -> list[float] | None:
    """取锚点内容在本租户内的某个 chunk 向量（优先正文块 body）。

    同步函数，经 run_blocking 调用。找不到（内容不存在 / 无向量 / 跨租户）
    返回 None —— expand_related 的锚点 schema（入参 anchor_content_id）。
    """
    from omnibox_agent.services.chroma_store import resolve_collection

    try:
        coll = resolve_collection()
        # 索引侧统一写 note_id（不再写 content_id）；这里若继续用旧键，
        # 锚点向量恒取不到，expand_related 会一直返回「无相关内容」。
        fetched = coll.get(
            where={"$and": [{"note_id": str(anchor_content_id)},
                            {"user_id": user_id}]},
            include=["embeddings", "metadatas"],
        )
        # 注意：Chroma 返回的 embeddings / metadatas 是 numpy 数组或 None，
        # **不能**写 `x or []`——对多维数组做真值判断会抛
        # "truth value of an array ... is ambiguous"，被下面的兜底吞成
        # 「锚点不存在」，于是 expand_related 永远返回「无相关内容」。
        raw_embs = fetched.get("embeddings")
        embs = list(raw_embs) if raw_embs is not None else []
        raw_metas = fetched.get("metadatas")
        metas = list(raw_metas) if raw_metas is not None else []
        body_idx = None
        first_idx = None
        for i, meta in enumerate(metas):
            if first_idx is None:
                first_idx = i
            if (meta or {}).get("source_kind") == "body":
                body_idx = i
                break
        idx = body_idx if body_idx is not None else first_idx
        if idx is None or idx >= len(embs) or embs[idx] is None:
            return None
        return list(embs[idx])
    except Exception as e:  # noqa: BLE001 —— 锚点取回失败按不存在处理
        log.warning("expand_related: anchor %s embedding fetch failed: %s",
                    anchor_content_id, e)
        return None


# ── 工具规格（schema + 串行标记 + prompt 文案） ──────────────────────────

TOOL_SPECS: dict[str, dict[str, Any]] = {
    "semantic_search": {
        "executor": _exec_semantic_search,
        "serial": False,   # 只读检索型 → 可并行（§17.1）
        "description": "语义检索：按改写检索词补充收藏候选内容",
        "schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "改写后的检索词"},
            },
            "required": ["query"],
        },
        "prompt": "semantic_search(query)：语义检索补充候选",
    },
    "filtered_search": {
        "executor": _exec_filtered_search,
        "serial": False,
        "description": "过滤检索：按平台/时间窗收紧过滤后检索（tags 只作加权）",
        "schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索词"},
                "platform": {"type": "string",
                              "description": "平台代码（douyin/kuaishou/"
                                             "xiaohongshu/bilibili/weibo/zhihu/"
                                             "wechat/toutiao）"},
                "time_range": {"type": "string",
                                "description": "命名时间窗（today/this_week/"
                                               "this_month/this_year/"
                                               "recent_7_days/recent_30_days/"
                                               "recent_90_days/recent_365_days）"},
                "tags": {"type": "array", "items": {"type": "string"},
                          "description": "标签（软加权，非硬过滤）"},
                "author": {"type": "string", "description": "作者/博主名称"},
                "content_kind": {
                    "type": "string",
                    "enum": ["text", "image", "video", "mixed"],
                    "description": "内容类型",
                },
            },
            "required": ["query"],
        },
        "prompt": "filtered_search(query, platform?, time_range?, tags?, author?, content_kind?)："
                  "按平台/时间/作者/内容类型收紧过滤检索",
    },
    "temporal_search": {
        "executor": _exec_temporal_search,
        "serial": False,
        "description": "时间检索：时间范围内按收藏时间排序检索",
        "schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "检索词"},
                "time_range": {"type": "string",
                                "description": "命名时间窗（同 filtered_search）"},
                "time_start": {"type": "string",
                                "description": "起始日期（YYYY-MM-DD）"},
                "time_end": {"type": "string",
                              "description": "结束日期（YYYY-MM-DD）"},
            },
            "required": ["query"],
        },
        "prompt": "temporal_search(query, time_range?/time_start?/time_end?)："
                  "时间范围内按收藏时间排序检索",
    },
    "count_search": {
        "executor": _exec_count_search,
        "serial": False,
        "description": "计数检索：统计符合过滤条件的收藏数量（返回事实，不产生候选）",
        "schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "主题描述（仅记录）"},
                "platform": {"type": "string", "description": "平台代码"},
                "time_range": {"type": "string", "description": "命名时间窗"},
                "time_start": {"type": "string",
                                "description": "起始日期（YYYY-MM-DD）"},
                "time_end": {"type": "string",
                              "description": "结束日期（YYYY-MM-DD）"},
                "author": {"type": "string", "description": "作者/博主名称"},
                "content_kind": {
                    "type": "string",
                    "enum": ["text", "image", "video", "mixed"],
                    "description": "内容类型",
                },
            },
        },
        "prompt": "count_search(query?, platform?, time_range?, author?, content_kind?)："
                  "统计符合条件的收藏数量",
    },
    "expand_related": {
        "executor": _exec_expand_related,
        "serial": True,    # 依赖锚点结果 → 批内一票否决（§17.1）
        "description": "相关扩展：以指定收藏内容为锚点，向量近邻扩展相关内容",
        "schema": {
            "type": "object",
            "properties": {
                "anchor_content_id": {"type": "integer",
                                        "description": "锚点内容的 content_id"},
                "limit": {"type": "integer",
                           "description": "返回条数上限（默认 5）"},
            },
            "required": ["anchor_content_id"],
        },
        "prompt": "expand_related(anchor_content_id)："
                  "以指定内容为锚点扩展相关内容（批内强制串行）",
    },
    "comment_search": {
        "executor": _exec_comment_search,
        "serial": False,
        "phases": {"creative"},   # 组件化 §3.2：DAG 专用（QA 协议原文案不变，QA-②）
        "description": "评论向量补检：以改写词在收藏评论向量中检索，命中标记为评论匹配素材",
        "schema": {
            "type": "object",
            "properties": {
                "query": {"type": "string", "description": "改写后的检索词"},
            },
            "required": ["query"],
        },
        "prompt": "comment_search(query)：评论向量补检（正文未命中时优先使用）",
    },
}


# ── 共享治理实例 + 注册表（白名单，§17.1/§20 #1/#6） ─────────────────────

_governance = None
_registry: dict[str, AgentTool] | None = None


def get_shared_governance():
    """P2 检索工具共用的治理实例（semaphore / 日预算共享，惰性建）。"""
    global _governance
    if _governance is None:
        from omnibox_agent.agent.tool_hooks import ToolGovernance
        cfg = get_config().retrieval_tools
        _governance = ToolGovernance(
            label="retrieval_tools",
            max_concurrent=int(cfg.governance_max_concurrent),
            daily_budget=int(cfg.governance_daily_budget),
            max_retries=0,   # 基础设施错误立即终止（§17.1），不退避重试
        )
    return _governance


def _tool_names_for_phase(phase: str | None) -> list[str]:
    """按 phase 过滤工具名：spec 未声明 phases 视为通用工具（所有 phase 可见）；
    phase=None/空 = QA 通用集（与升级前历史全量一致，QA-②：不含 creative-only 工具）。"""
    if not phase:
        phase = "qa"
    out: list[str] = []
    for name, spec in TOOL_SPECS.items():
        phases = spec.get("phases")
        if phases is None or phase in phases:
            out.append(name)
    return out


def get_tool_registry(phase: str | None = None) -> dict[str, AgentTool]:
    """白名单注册表：只有注册进本表的工具才对模型暴露（§20 #6）。

    phase=None → 全量注册表（既有调用方零变化）；phase 给定 → 只返回该
    phase 暴露清单（组件化规格 §3.2 phase 级暴露）。
    """
    global _registry
    if _registry is None:
        _registry = {
            name: AgentTool(
                definition=ToolDefinition(
                    name=name,
                    description=spec["description"],
                    parameters=spec["schema"],
                ),
                executor=spec["executor"],
                budget={"max_calls": int(
                    get_config().retrieval_tools.request_budget_max)},
                audit={"source": "builtin", "owner": "retrieval"},
                hook=get_shared_governance(),
            )
            for name, spec in TOOL_SPECS.items()
        }
    names = _tool_names_for_phase(phase)
    return {n: _registry[n] for n in names if n in _registry}


def tool_is_serial(name: str) -> bool:
    return bool(TOOL_SPECS.get(name, {}).get("serial"))


def tool_protocol_text(phase: str | None = None) -> str:
    """决策模型 prompt 的工具清单（§18 协议）。

    phase=None / 'qa' 与升级前全量 join 逐字节一致（QA-② 守门：同顺序、
    同文案、同分隔符）；phase 给定只渲染该 phase 暴露清单（规格 §3.1/§3.2）。
    """
    names = _tool_names_for_phase(phase)
    return chr(10).join(f"- {TOOL_SPECS[n]['prompt']}" for n in names)
