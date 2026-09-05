"""有界迭代检索循环（检索循环组件化规格：组件通用、差异注入）。

三条路线统一的循环机制：
  - QA / resume：质量门（loop_gate_hit，纯计算）命中 → 决策模型逐轮判定
    stop / search / tool / batch → 补检候选并入合并池 → 收口层统一收口；
  - DAG（SOLVE）：子任务粗召回后复用同一循环补检（phase=creative、DAG
    决策 prompt、请求级共享轮次预算）。
  决策上下文经 DecisionContext 注入（QA/DAG 各自构造）；决策 prompt /
  工具协议（phase 级暴露）/ 模型策略 / phase 均为调用方注入项。

红线（§5.1/§7/§9）：
  - raw pool 不喂正文模型、不加载详情（详情只在收口层一次）；
  - 每轮至多一个 search；预算 / deadline 显式封顶；
  - 单轮超时捕获为该轮失败（deadline），真取消（CancelledError）
    原样上抛——不得泄漏成轮失败被误判；
  - 循环期间每轮至少发一次事件（进度帧），保证取消检测粒度。
"""

from __future__ import annotations

import asyncio
import json
import logging
import re
import time
from dataclasses import dataclass, field
from typing import Any, Awaitable, Callable

from omnibox_agent.core.config import get_config
from omnibox_agent.models.query import Intent, QueryUnderstandingResult

log = logging.getLogger(__name__)

ProgressCb = Callable[[str, str], Awaitable[None]] | None


def _request_id(request_input: dict | None) -> str:
    """解析当前请求 id：request_input.request_id/requestId → trace_recorder.request_id。"""
    if request_input:
        rid = request_input.get("request_id") or request_input.get("requestId")
        if rid:
            return str(rid)
    try:
        from omnibox_agent.core.trace_recorder import get_recorder
        rec = get_recorder()
        if rec is not None and getattr(rec, "request_id", None):
            return str(rec.request_id)
    except Exception:
        pass
    return ""


# ── 数据契约（§5.1） ────────────────────────────────────────────────────


@dataclass
class RetrievalLoopRound:
    index: int
    # initial | search | tool | stop | no_gain | invalid | failed | deadline
    # | cancelled | budget（P2：整批拒绝/预算耗尽）
    action: str
    query: str | None = None
    added_content_ids: list = field(default_factory=list)
    elapsed_ms: int = 0
    error: str | None = None


@dataclass
class RetrievalLoopState:
    original_qu: QueryUnderstandingResult
    # 未收口合并候选池：str(content_id) → 候选 dict（含 document 供精排；
    # 不加载详情，详情的唯一事实来源是 effective.content_map，§5.1）。
    # dict 保序：初始轮在前、补检轮按次追加（保序兜底路径依赖此顺序）。
    raw_items_by_content_id: dict = field(default_factory=dict)
    rounds: list[RetrievalLoopRound] = field(default_factory=list)
    max_additional_searches: int = 1
    additional_searches_used: int = 0
    stopped_by: str = "gate_skip"
    facts: list[dict] = field(default_factory=list)
    effective: Any = None          # finalization 后写入（= ctx.artifacts["retrieval"]）
    initial_total_count: int = 0   # §5.3：total_count 保留首次检索统计值
    initial_subqueries: int = 0     # P1 §15：初始多查询召回的子查询数（0=单查询）
    # P2 §17.1：请求级工具动作预算（挂载点之一；与 ctx.artifacts 共享同一对象）
    tool_budget: Any = None
    # P2 §18：上轮工具结果消息（isError 反馈），喂给下一轮决策
    last_tool_results: list[str] = field(default_factory=list)
    # 已尝试的工具调用签名（tool+args 规范化 JSON），用于去重防止同调用空转（组件化修复）
    tried_tools: list[str] = field(default_factory=list)
    elapsed_ms: int = 0


def new_loop_state(
    original_qu: QueryUnderstandingResult,
    initial_items: list[dict],
    *,
    max_additional_searches: int,
    initial_total_count: int = 0,
) -> RetrievalLoopState:
    """以初始轮候选构建循环状态（按 content_id 去重，标记 _loop_round=0）。"""
    pool: dict[str, dict] = {}
    for it in initial_items or []:
        cid = str(it.get("content_id"))
        if cid in pool:
            continue
        it.setdefault("_loop_round", 0)
        pool[cid] = it
    return RetrievalLoopState(
        original_qu=original_qu,
        raw_items_by_content_id=pool,
        max_additional_searches=max_additional_searches,
        initial_total_count=initial_total_count,
    )


def merged_items(state: RetrievalLoopState) -> list[dict]:
    """合并候选池列表（初始轮在前，补检轮保序追加）——收口层输入。"""
    return list(state.raw_items_by_content_id.values())


def loop_metadata(state: RetrievalLoopState | None,
                  *, degraded: bool = False) -> dict:
    """done.data.metadata 检索循环指标（§9 形状）。"""
    meta: dict[str, Any] = {}
    if state is not None:
        meta["retrieval_loop"] = {
            "additional_searches_used": state.additional_searches_used,
            "effective_unique_count": len(state.raw_items_by_content_id),
            "stopped_by": state.stopped_by,
            "elapsed_ms": state.elapsed_ms,
        }
        if state.initial_subqueries:
            meta["retrieval_loop"]["subqueries_used"] = state.initial_subqueries
        if state.tool_budget is not None and state.tool_budget.used:
            meta["retrieval_loop"]["tool_actions_used"] = state.tool_budget.used
    if degraded:
        meta["retrieval_degraded"] = True
    return meta


# ── 质量门（§6：循环入口，纯计算、零调用） ──────────────────────────────


def _is_time_listing(qu: QueryUnderstandingResult) -> bool:
    return bool(getattr(qu, "recency", False)
                or getattr(qu, "time_range_start", None)
                or getattr(qu, "time_range_end", None))


def loop_gate_hit(
    items: list[dict],
    qu: QueryUnderstandingResult,
    loop_cfg: Any,
    *,
    degraded: bool = False,
) -> tuple[bool, str]:
    """检索循环入口判定：只裁定结构性例外，是否补搜交由决策模型。

    本函数不判断候选质量——是否值得补搜是语义判断，交由
    decide_next_action 的 LLM 按候选内容决策（stop / search / tool）。

    只保留与候选质量无关的结构性例外，命中则不进循环：
      - degraded：检索降级 → 不进循环（fail-open）
      - COUNT / EXIST_CHECK：答案来自 count_with_filters，与候选数无关
      - 时间列举：答案来自时间排序
    want_classify（分类汇总）欠召回高发，允许进循环。
    其余语义检索一律进循环，是否补搜由 LLM 决策。
    """
    if degraded:
        return False, "degraded"
    if getattr(qu, "intent", None) in (Intent.COUNT, Intent.EXIST_CHECK):
        return False, "count_intent"
    if _is_time_listing(qu):
        return False, "time_listing"
    return True, "llm_decision"


# ── 决策协议（§7 + P2 §18 受限工具动作） ────────────────────────────────

DECISION_SYSTEM = (
    "你是收藏问答系统的检索决策器。判断当前候选资料是否足以回答用户问题，不足则决定补充方式。\n"
    "本循环的工具只做收藏库内检索（换词重搜 / 平台时间过滤 / 计数 / 近邻扩展），"
    "不补充收藏库外的信息——外部事实（位置/价格/避坑等）缺失由作答阶段的工具循环补充。\n"
    "决策流程：先判断用户问题需要什么类型的结果，再检查当前候选是否已直接包含该结果。\n"
    "问题需求 → 动作映射：\n"
    "- 需要计数（多少条/几个）→ tool: count_search；\n"
    "- 需要按平台过滤（B站/小红书/抖音等）→ tool: filtered_search(platform=...)；\n"
    "- 需要按时间范围/时间排序 → tool: temporal_search 或 filtered_search(time_range=...)；\n"
    "- 需要以某条内容扩展相似内容 → tool: expand_related(anchor_content_id=...)；\n"
    "- 需要其他主题角度的更多候选 → search(改写后的检索词)；\n"
    "- 候选已直接给出问题所需结果 → stop。\n"
    "输出格式（严格遵守）：只输出一行 JSON，禁止任何其他文字或解释。\n"
    "  action 字段只能是 stop / search / tool / batch 四个值之一；\n"
    "  tool 动作必须是 {\"action\":\"tool\",\"tool\":\"工具名\",\"args\":{...}} 的形状，\n"
    "  工具名只能取「可用工具」清单里的名字，绝不能把工具名写进 action 字段。\n"
    "要求：\n"
    "- 需要统计/平台过滤/时间排序/近邻扩展时，优先用对应工具，不要用 search 碰运气；\n"
    "- search 的 query 必须是对原问题的改写或细化，且不得与已尝试检索词语义重复；\n"
    "- 工具调用同理：同一工具 + 同一检索词之前已调用过的不要重复调用（无新信息），换参数/词或直接 stop；\n"
    "- batch 调用数不得超过剩余工具预算（见输入），超限整批拒绝；\n"
    "- 候选已直接给出问题所需的具体结果时 stop（例如候选列表本身就是答案、或问题只是让推荐候选内已有内容）；"
    "反之若问题要的是统计/过滤/时间/扩展结果，即使候选很多也必须调用对应工具。\n"
    "可用工具：\n{tool_protocol}"
)


def _normalize_query(q: str) -> str:
    return re.sub(r"[^\w\u4e00-\u9fff]+", "", (q or "").lower())


def _build_candidate_brief(items: list[dict], *,
                           max_items: int = 8, frag_chars: int = 120) -> str:
    """候选摘要（标题 / document 片段；条数受控）。

    决策输入只用候选池已有字段（§7/验收 #21）——不触发详情加载。
    """
    lines: list[str] = []
    seen: set[str] = set()
    for it in items or []:
        if it.get("is_comment_match"):
            continue
        cid = str(it.get("content_id"))
        if cid in seen:
            continue
        seen.add(cid)
        title = str(it.get("title") or f"content://{cid}")[:60]
        frag = str(it.get("document") or "")[:frag_chars]
        lines.append(f"- {title}：{frag}" if frag else f"- {title}")
        if len(lines) >= max_items:
            break
    return "\n".join(lines) if lines else "（无候选资料）"


def _parse_decision(text: str, tried_queries: list[str]) -> dict:
    m = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not m:
        return {"action": "invalid", "reason": "unparseable"}
    try:
        obj = json.loads(m.group(0))
    except (ValueError, TypeError):
        return {"action": "invalid", "reason": "bad_json"}
    action = str(obj.get("action") or "").strip().lower()
    if action == "stop":
        return {"action": "stop", "reason": str(obj.get("reason") or "")[:200]}
    if action == "search":
        q = str(obj.get("query") or "").strip()
        if not q:
            return {"action": "invalid", "reason": "empty_query"}
        tried_norm = {_normalize_query(t) for t in tried_queries}
        if _normalize_query(q) in tried_norm:
            return {"action": "invalid", "reason": "duplicate_query"}
        return {"action": "search", "query": q}
    if action == "tool":
        # P2 §18：受限工具动作（白名单/Schema 校验归调度器五段管道）
        tool = str(obj.get("tool") or "").strip()
        if not tool:
            return {"action": "invalid", "reason": "missing_tool"}
        args = obj.get("args")
        return {"action": "tool", "tool": tool,
                "args": args if isinstance(args, dict) else {}}
    if action == "batch":
        # P2 §17.1：每轮至多一个批次（调用数 ≤ 剩余预算，超限整批拒绝）
        calls = obj.get("calls")
        if not isinstance(calls, list) or not calls:
            return {"action": "invalid", "reason": "empty_batch"}
        norm = []
        for c in calls:
            if not isinstance(c, dict):
                continue
            t = str(c.get("tool") or "").strip()
            if not t:
                continue
            a = c.get("args")
            norm.append({"tool": t, "args": a if isinstance(a, dict) else {}})
        if not norm:
            return {"action": "invalid", "reason": "empty_batch"}
        return {"action": "batch", "calls": norm}
    return {"action": "invalid", "reason": f"unknown_action:{action[:30]}"}


@dataclass
class DecisionContext:
    """决策模型上下文（检索循环组件化规格 §3.1）：decide_next_action 只读此结构，
    QA / DAG 各自构造，组件本体不再直接触碰 RetrievalLoopState 的 QA 专属字段。
    """

    query: str = ""
    brief: str = ""                       # 候选摘要（_build_candidate_brief 产物）
    facts_txt: str = "[]"                 # 已确认事实（JSON 截断后文本）
    budget_lines: list = field(default_factory=list)   # 预算余量 + 上轮工具结果
    hints_txt: str = ""                   # 话题检索记忆提示（QA 启用）
    # 可选：候选 items（供 expand_related 锚点可见等；QA 保持 None 不使用）
    candidate_items: list | None = None


def build_qa_decision_context(
    state: RetrievalLoopState,
    *,
    user_id: str = "",
) -> DecisionContext:
    """QA 决策上下文构造器（QA-③ 守门：与升级前 decide_next_action 内部
    逐字节一致——brief/facts/budget/hints 的口径与截断完全复刻）。"""
    query = state.original_qu.resolved_query or ""
    brief = _build_candidate_brief(merged_items(state))
    facts_txt = json.dumps(state.facts, ensure_ascii=False)[:500] if state.facts else "[]"

    # P2 §17.1/§18：预算余量 + 上轮工具结果反馈（错误即消息）
    budget_lines: list[str] = []
    budget = state.tool_budget
    if budget is not None:
        budget_lines.append(f"剩余工具预算：{budget.remaining()} 次调用")
    if state.last_tool_results:
        feedback = "\n".join(f"- {m[:300]}" for m in state.last_tool_results[:6])
        budget_lines.append(f"上轮工具结果：\n{feedback}")
    # 已尝试工具调用清单（去重约束喂给决策模型，降低同工具+同词重复概率）
    if getattr(state, "tried_tools", None):
        _tt = []
        for _s in state.tried_tools:
            try:
                _v = json.loads(_s)
                if _v and _v[0] == "q":
                    _tt.append(f"- {_v[1]}({_v[2]})")
                elif _v and _v[0] == "a":
                    _tt.append(f"- {_v[1]}({json.dumps(_v[2], ensure_ascii=False)[:120]})")
            except Exception:
                continue
        if _tt:
            budget_lines.append("已尝试工具调用：\n" + "\n".join(_tt[:6]))

    # P2 §19：话题检索记忆（候选提示 / 查询改写提示，best-effort；QA 专属）
    hints_txt = ""
    if user_id:
        try:
            from omnibox_agent.services.retrieval_memory import topic_hints
            hints = topic_hints(user_id, query)
            if hints and (hints.get("queries") or hints.get("content_ids")):
                hq = "、".join(hints.get("queries") or [])
                hc = "、".join(hints.get("content_ids") or [])
                hints_txt = (f"\n该话题近期检索记录：检索词（{hq}）"
                             f"；命中过 content_id（{hc}）——仅作改写参考")
        except Exception:  # noqa: BLE001 —— 记忆提示 best-effort
            pass
    return DecisionContext(query=query, brief=brief, facts_txt=facts_txt,
                           budget_lines=budget_lines, hints_txt=hints_txt)


def build_dag_decision_context(
    state: RetrievalLoopState,
    *,
    user_id: str = "",
) -> DecisionContext:
    """DAG 决策上下文构造器（组件化规格 §3.1）：与 QA 分属两个构造器，但同样
    启用话题记忆；额外暴露候选 items（供 expand_related 锚点等后续使用）。
    复用的字段组装（query/brief/facts/budget/hints）与 QA 构造器同源，保证一致。"""
    ctx = build_qa_decision_context(state, user_id=user_id)
    ctx.candidate_items = list(merged_items(state))
    return ctx


async def decide_next_action(
    decision_ctx: DecisionContext,
    loop_cfg: Any,
    decision_system: str,
    phase: str = "qa",
    request_id: str = "",
    *,
    tried_queries: list[str],
) -> dict:
    """决策模型（§7 + P2 §18）：stop / search / tool / batch。

    组件化后只读 DecisionContext；no_thinking、temperature=0.2；
    决策 prompt 与工具协议按 phase/decision_system 注入（规格 §3.1）。
    """
    from omnibox_agent.services.llm_service import generate
    from omnibox_agent.services.retrieval_tools import tool_protocol_text
    from omnibox_agent.agent.events import emit as _emit

    tried = "\n".join(f"- {q}" for q in tried_queries) or "（无）"
    user = (
        f"用户原问题：{decision_ctx.query}{decision_ctx.hints_txt}\n"
        f"已尝试检索词：\n{tried}\n"
        f"当前候选资料：\n{decision_ctx.brief}\n"
        f"已确认事实：{decision_ctx.facts_txt}\n"
        + ("\n".join(decision_ctx.budget_lines) if decision_ctx.budget_lines else "")
    )
    messages = [{"role": "system",
                 "content": decision_system.replace(
                     "{tool_protocol}", tool_protocol_text(phase))},
                {"role": "user", "content": user}]

    # 小模型优先（用户决策 2026-09-07）：决策任务形态简单（四选一动作 +
    # 一句话改写），先走 4B 小模型（决策配置，QA-① 守门：新字段未配置时
    # 回退 intent_router 同源、零回归），输出非法或异常回退默认大模型。
    small_model_enabled = bool(getattr(loop_cfg, "decision_small_model_enabled", True))
    if small_model_enabled:
        try:
            from omnibox_agent.services.llm_langchain import generate as lg_generate
            model_name = str(getattr(loop_cfg, "decision_small_model_name", "") or "")
            base_url = str(getattr(loop_cfg, "decision_small_model_base_url", "") or "")
            api_key = str(getattr(loop_cfg, "decision_small_model_api_key", "") or "")
            if not (model_name and api_key):
                # QA-① 回退：与升级前同源（intent_router 的 4B 小模型/系统 key）
                l2_cfg = get_config().intent_router
                model_name = l2_cfg.model_name or ""
                base_url = l2_cfg.base_url or ""
                api_key = l2_cfg.api_key or ""
            if model_name and api_key:
                small_text = await lg_generate(
                    messages,
                    ai_config={"modelName": model_name,
                               "baseUrl": base_url,
                               "apiKey": api_key},
                    temperature=0.2,
                    max_tokens=loop_cfg.decision_max_tokens,
                    no_thinking=True,
                )
                small_dec = _parse_decision(small_text, tried_queries)
                if small_dec.get("action") != "invalid":
                    await _emit("decision", phase=phase, request_id=request_id,
                                model="small", action=small_dec.get("action"))
                    return small_dec
                await _emit("decision_fallback", phase=phase, request_id=request_id,
                            model="small", reason=str(small_dec.get("reason")))
        except Exception as e:  # noqa: BLE001 —— 小模型异常回退大模型
            await _emit("decision_fallback", phase=phase, request_id=request_id,
                        model="small", reason=str(e))

    text = await generate(
        messages,
        temperature=0.2,
        max_tokens=loop_cfg.decision_max_tokens,
        no_thinking=True,
    )
    dec = _parse_decision(text, tried_queries)
    await _emit("decision", phase=phase, request_id=request_id,
                model="big", action=dec.get("action"))
    return dec


# ── 主循环（§5.2/§5.3/§7/§9） ───────────────────────────────────────────


def _inherit_qu(original_qu: QueryUnderstandingResult, query: str) -> QueryUnderstandingResult:
    """补检查询继承（§5.2）：深拷贝完整 QU，只替换 query 相关字段。

    禁止最小 QU 写法——platform/时间/tags/intent/limit_count 等必须保留。
    """
    from omnibox_agent.services.query_understanding import _extract_keywords
    return original_qu.model_copy(deep=True, update={
        "resolved_query": query,
        "embedding_query": query,
        "keywords": _extract_keywords(query),
    })


def _merge_into_pool(state: RetrievalLoopState,
                     round_items: list[dict]) -> list:
    """跨轮按 content_id 去重合并（§5.3）：重复命中把轮内名次并入既有代表。"""
    added: list = []
    for it in round_items:
        cid = str(it.get("content_id"))
        rep = state.raw_items_by_content_id.get(cid)
        if rep is not None:
            rep.setdefault("_pool_ranks", []).extend(it.get("_pool_ranks") or [])
            continue
        state.raw_items_by_content_id[cid] = it
        added.append(it.get("content_id"))
    return added


async def _loop_round(
    state: RetrievalLoopState,
    tried_queries: list[str],
    *,
    account_ids: list[str],
    request_input: dict,
    retrieval_cfg: Any,
    loop_cfg: Any,
    decision_system: str = DECISION_SYSTEM,
    phase: str = "qa",
    decision_ctx_builder: Any = None,
) -> dict:
    """单轮：决策 →（可选）补检 / 工具批次 → 轮内截断合并。

    返回 {"result": stop|invalid|search|tool|no_gain|failed|budget_rejected, ...}。
    异常只捕 Exception——CancelledError（真取消）必须原样上抛（§9）。
    """
    from omnibox_agent.agent.events import emit as emit_event
    from omnibox_agent.agent.loop import run_blocking
    from omnibox_agent.services.ask_orchestrator import retrieve_candidates

    try:
        builder = decision_ctx_builder or build_qa_decision_context
        decision_ctx = builder(
            state, user_id=str((request_input or {}).get("user_id", "")))
        decision = await decide_next_action(
            decision_ctx, loop_cfg, decision_system, phase,
            request_id=_request_id(request_input),
            tried_queries=tried_queries)
    except Exception as e:  # noqa: BLE001 —— LLM 失败归类为轮失败（§7）
        return {"result": "failed", "error": f"decision: {str(e)[:150]}"}

    if decision["action"] == "stop":
        return {"result": "stop", "reason": decision.get("reason")}
    if decision["action"] == "invalid":
        return {"result": "invalid", "error": decision.get("reason")}

    # ── P2 §18：受限工具动作（单调用 / 批次），经五段受控管道 ──
    if decision["action"] in ("tool", "batch"):
        return await _tool_round(
            state, tried_queries, decision,
            account_ids=account_ids, request_input=request_input,
            retrieval_cfg=retrieval_cfg, loop_cfg=loop_cfg,
            phase=phase)

    q = decision["query"]
    tried_queries.append(q)
    await emit_event("tool_start", phase=phase, tool="retrieve_search",
                     query=q[:200], round=len(state.rounds) + 1)
    try:
        qu = _inherit_qu(state.original_qu, q)
        # 剥离会话指代消解键：补检词是决策模型对消解语义的改写，
        # 不剥离会让 retrieve_candidates 用旧消解词覆盖补检词（§5.2）
        ri = {**(request_input or {}), "query": q}
        ri.pop("_conv_resolved_query", None)
        pool = await run_blocking(
            retrieve_candidates, qu, account_ids, ri,
            retrieval_cfg,
            candidate_n_override=loop_cfg.max_results_per_search,
        )
        items = pool.items
    except Exception as e:  # noqa: BLE001 —— 含 ExecutorBusyError（§10）
        await emit_event("tool_done", phase=phase, tool="retrieve_search",
                         ok=False, error=str(e)[:150])
        return {"result": "failed", "query": q, "error": str(e)[:200]}
    await emit_event("tool_done", phase=phase, tool="retrieve_search",
                     ok=True, hits=len(items))

    return _merge_round_items(state, [q], items, loop_cfg)


def _merge_round_items(
    state: RetrievalLoopState,
    queries: list[str],
    items: list,
    loop_cfg: Any,
    *,
    kind: str = "search",
) -> dict:
    """轮内截断 + 合并（search 轮与 tool 轮共用收尾）。

    话题检索记忆微调不在此处：统一在收口层（finalize_retrieval）统一
    排序之后执行，避免被统一重算/精排覆盖（问题③）。
    """
    # 每轮先截断再合并（§5.3）：轮内按分取前 max_results_per_search
    cap = loop_cfg.max_results_per_search
    mains = [it for it in items if not it.get("is_comment_match")][:cap]
    comments = [it for it in items if it.get("is_comment_match")][:cap]
    round_idx = len(state.rounds) + 1
    for it in mains + comments:
        it["_loop_round"] = round_idx

    added = _merge_into_pool(state, mains + comments)
    state.additional_searches_used += 1
    q = "; ".join(queries)[:200] if queries else None
    if not added:
        return {"result": "no_gain", "query": q, "added": []}
    return {"result": kind, "query": q, "added": added}


async def _tool_round(
    state: RetrievalLoopState,
    tried_queries: list[str],
    decision: dict,
    *,
    account_ids: list[str],
    request_input: dict,
    retrieval_cfg: Any,
    loop_cfg: Any,
    phase: str = "qa",
) -> dict:
    """P2 §17/§18 工具轮：批次经调度器五段管道，结果并入循环状态。

    - 检索型工具返回候选增量（items → 合并池）；count 型事实写入
      state.facts（不进 fused_items）；
    - 业务错误（isError）回给下一轮决策（剩余预算内可改写重试）；
      基础设施错误 / 整批拒绝 → 终止（failed / budget）；
    - 工具轮计入 additional_searches_used（轮次预算，与 P0 search 同口径）；
      工具动作另扣 RequestToolBudget（调度器预扣+按实际执行记账）。
    """
    from omnibox_agent.services.retrieval_tool_dispatcher import (
        dispatch_tool_batch, ensure_request_tool_budget)

    calls = [decision] if decision["action"] == "tool" else decision["calls"]
    if state.tool_budget is None:
        state.tool_budget = ensure_request_tool_budget(None)

    # 工具去重（同 tool + 同 query 视为重复，对齐 search 的 duplicate_query 语义）；
    # 无 query 的工具按全参签名去重。
    def _sig(c: dict) -> str:
        _q = str((c.get("args") or {}).get("query") or "").strip()
        if _q:
            return json.dumps(["q", c.get("tool"), _normalize_query(_q)], ensure_ascii=False)
        return json.dumps(["a", c.get("tool"), c.get("args") or {}], ensure_ascii=False, sort_keys=True)

    _sigs = [_sig(c) for c in calls]
    _queries = [str(c.get("args", {}).get("query") or "").strip()
                for c in calls if str(c.get("args", {}).get("query") or "").strip()]
    if _sigs and all(s in state.tried_tools for s in _sigs):
        state.additional_searches_used += 1
        return {"result": "no_gain",
                "query": "; ".join(_queries)[:200] or None, "added": []}

    _rid = _request_id(request_input)
    try:
        from omnibox_agent.agent.events import emit as _emit
        await _emit("tool_turn_start", phase=phase, request_id=_rid,
                    tools=[c.get("tool") for c in calls], queries=_queries)
    except Exception:  # noqa: BLE001
        pass
    outcome = await dispatch_tool_batch(
        calls,
        base_qu=state.original_qu,
        account_ids=account_ids,
        request_input=request_input,
        retrieval_cfg=retrieval_cfg,
        loop_cfg=loop_cfg,
        budget=state.tool_budget,
        phase=phase,
    )
    try:
        from omnibox_agent.agent.events import emit as _emit
        await _emit("tool_turn_end", phase=phase, request_id=_rid,
                    tools=[c.get("tool") for c in calls],
                    executed=outcome.executed,
                    budget_rejected=outcome.budget_rejected,
                    infra=outcome.infra_error is not None,
                    candidates=len(outcome.candidate_items or []),
                    facts=len(outcome.facts or []))
    except Exception:  # noqa: BLE001
        pass

    if outcome.budget_rejected:
        return {"result": "budget_rejected",
                "error": f"batch size > remaining budget "
                         f"({state.tool_budget.remaining()})"}
    if outcome.infra_error is not None:
        from omnibox_agent.services.retrieval_tool_dispatcher import _unwrap_error
        return {"result": "failed",
                "error": str(_unwrap_error(outcome.infra_error))[:200]}

    # 记录本次成功执行的工具签名（去重依据）；查询词计入已尝试；结果消息喂下一轮决策
    for _s in _sigs:
        if _s not in state.tried_tools:
            state.tried_tools.append(_s)
    queries = _queries
    for q in queries:
        if q not in tried_queries:
            tried_queries.append(q)
    state.last_tool_results = [f"{r.tool}: {r.message}"
                               for r in outcome.results if r.message]
    for fact in outcome.facts:
        state.facts.append(fact)          # count 事实 → facts（§18，不进 fused_items）

    if outcome.candidate_items:
        return _merge_round_items(
            state, queries, outcome.candidate_items, loop_cfg, kind="tool")

    # 无候选增量：有事实或错误反馈 → 有进展，轮次记账后继续（剩余预算内
    # 改写重试，#9）；既无候选也无事实也无错误 → no_gain 终止（对齐 P0）
    state.additional_searches_used += 1
    if outcome.facts or any(r.is_error for r in outcome.results):
        return {"result": "tool", "query": "; ".join(queries)[:200] or None,
                "added": []}
    return {"result": "no_gain",
            "query": "; ".join(queries)[:200] or None, "added": []}


async def run_retrieval_loop(
    state: RetrievalLoopState,
    *,
    account_ids: list[str],
    request_input: dict,
    retrieval_cfg: Any = None,
    loop_cfg: Any = None,
    progress_cb: ProgressCb = None,
    seed_queries: list[str] | None = None,
    decision_system: str | None = None,
    phase: str = "qa",
    decision_ctx_builder: Any = None,
    round_budget: Any = None,
) -> RetrievalLoopState:
    """有界迭代检索循环（§7）：进入循环 ≠ 执行补检（stop/no_gain 零检索）。

    终止优先级（轮末）：llm_stop → invalid → no_gain → budget → failed；
    deadline 经 asyncio.wait_for 显式实现（单轮/整体），超时捕获为该轮
    失败——真取消（CancelledError）不捕，直接上抛终止循环（§9）。

    seed_queries（P1 §15）：初始候选已用过的检索词（多查询召回的子查询），
    计入"已尝试检索词"，防止决策模型重复提出已执行过的补检词。
    """
    cfg = get_config()
    from omnibox_agent.agent.events import emit as _emit
    if retrieval_cfg is None:
        retrieval_cfg = cfg.retrieval
    if loop_cfg is None:
        loop_cfg = cfg.retrieval_loop
    if decision_system is None:
        decision_system = DECISION_SYSTEM

    _rid = _request_id(request_input)
    try:
        from omnibox_agent.agent.events import emit as _emit
        await _emit("retrieve_turn_start", phase=phase, request_id=_rid,
                    query=(state.original_qu.resolved_query or "")[:100],
                    pool=len(state.raw_items_by_content_id),
                    max=state.max_additional_searches)
    except Exception:  # noqa: BLE001 —— 事件 best-effort
        pass
    t0 = time.monotonic()
    deadline = t0 + float(loop_cfg.total_deadline_s)
    tried_queries = [
        state.original_qu.embedding_query
        or state.original_qu.resolved_query or ""]
    for _sq in seed_queries or []:
        _sq = (_sq or "").strip()
        if _sq and _sq not in tried_queries:
            tried_queries.append(_sq)

    entered = False
    while state.additional_searches_used < state.max_additional_searches:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            state.stopped_by = "deadline"
            break
        # 请求级共享轮次预算（组件化规格 §3.5：DAG 各子任务共池；QA 不传 → 零介入）
        if round_budget is not None:
            _rem = getattr(round_budget, "remaining", None)
            if callable(_rem) and int(_rem() or 0) <= 0:
                state.stopped_by = "budget"
                break
            _cons = getattr(round_budget, "consume", None)
            if callable(_cons):
                try:
                    _cons(1)
                except Exception as _be:  # noqa: BLE001
                    try:
                        await _emit("loop_budget_error", phase=phase,
                                    request_id=_rid, reason=str(_be))
                    except Exception:  # noqa: BLE001
                        pass
        entered = True
        # 每轮至少一次事件 = 取消检测粒度（§9/#19）
        if progress_cb is not None:
            try:
                await progress_cb(
                    "filtering",
                    f"正在补充检索（{state.additional_searches_used + 1}/"
                    f"{state.max_additional_searches}）…")
            except Exception as _pe:  # noqa: BLE001 —— 发帧失败不影响检索
                try:
                    await _emit("loop_progress_error", phase=phase,
                                request_id=_rid, reason=str(_pe))
                except Exception:  # noqa: BLE001
                    pass

        r_start = time.monotonic()
        rec = RetrievalLoopRound(index=len(state.rounds) + 1, action="search")
        try:
            outcome = await asyncio.wait_for(
                _loop_round(
                    state, tried_queries,
                    account_ids=account_ids, request_input=request_input,
                    retrieval_cfg=retrieval_cfg,
                    loop_cfg=loop_cfg,
                    decision_system=decision_system, phase=phase,
                    decision_ctx_builder=decision_ctx_builder),
                timeout=min(float(loop_cfg.per_search_deadline_s), remaining),
            )
        except asyncio.TimeoutError:
            # 单轮/整体超时：捕获为该轮失败，不得让 CancelledError 泄漏（§7）
            rec.action = "deadline"
            rec.error = "round deadline exceeded"
            rec.elapsed_ms = int((time.monotonic() - r_start) * 1000)
            state.rounds.append(rec)
            state.stopped_by = "deadline"
            break

        res = outcome["result"]
        rec.query = outcome.get("query")
        rec.added_content_ids = list(outcome.get("added") or [])
        rec.error = outcome.get("error")
        rec.elapsed_ms = int((time.monotonic() - r_start) * 1000)
        try:
            await _emit("loop_round", phase=phase, request_id=_rid,
                        index=len(state.rounds) + 1, result=res,
                        query=(rec.query or "")[:90],
                        added=len(rec.added_content_ids),
                        pool=len(state.raw_items_by_content_id))
        except Exception:  # noqa: BLE001
            pass
        if res == "stop":
            rec.action = "stop"
            state.stopped_by = "llm_stop"
        elif res == "invalid":
            rec.action = "invalid"
            state.stopped_by = "invalid"
        elif res == "failed":
            rec.action = "failed"
            state.stopped_by = "failed"
        elif res == "no_gain":
            rec.action = "no_gain"
            state.stopped_by = "no_gain"
        elif res == "budget_rejected":
            # P2 §17.1：批大小超剩余预算/ticket 余量 → 整批拒绝，终止
            rec.action = "budget"
            state.stopped_by = "budget"
        else:  # search / tool（有新增）
            rec.action = "search" if res == "search" else "tool"
            state.rounds.append(rec)
            if state.additional_searches_used >= state.max_additional_searches:
                state.stopped_by = "budget"
                break
            continue
        state.rounds.append(rec)
        break

    if entered and state.stopped_by == "gate_skip":
        # while 条件正常退出（预算耗尽路径在分支内已置 budget 的情况外）
        state.stopped_by = "budget"
    state.elapsed_ms = int((time.monotonic() - t0) * 1000)
    try:
        from omnibox_agent.agent.events import emit as _emit
        await _emit("retrieve_turn_end", phase=phase, request_id=_rid,
                    stopped_by=state.stopped_by,
                    rounds=state.additional_searches_used,
                    unique=len(state.raw_items_by_content_id),
                    elapsed_ms=state.elapsed_ms)
    except Exception:  # noqa: BLE001
        pass
    return state
