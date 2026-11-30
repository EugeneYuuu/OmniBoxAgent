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

from omnibox_agent.chunking.tokenizer import count_tokens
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




@dataclass
class RetrievalLoopRound:
    index: int
    action: str
    query: str | None = None
    added_content_ids: list = field(default_factory=list)
    elapsed_ms: int = 0
    error: str | None = None
    decision_attempts: int = 0
    decision_repaired: bool = False
    decision_invalid_reason: str = ""
    matched_chunk_ids: list[str] = field(default_factory=list)
    used_chunk_ids: list[str] = field(default_factory=list)
    new_usable_chunk_ids: list[str] = field(default_factory=list)


@dataclass
class RetrievalLoopState:
    original_qu: QueryUnderstandingResult
    raw_items_by_content_id: dict = field(default_factory=dict)
    rounds: list[RetrievalLoopRound] = field(default_factory=list)
    max_additional_searches: int = 1
    additional_searches_used: int = 0
    stopped_by: str = "gate_skip"
    facts: list[dict] = field(default_factory=list)
    effective: Any = None
    initial_total_count: int = 0
    initial_subqueries: int = 0
    tool_budget: Any = None
    last_tool_results: list[str] = field(default_factory=list)
    tried_tools: list[str] = field(default_factory=list)
    seen_matched_chunk_ids: set[str] = field(default_factory=set)
    seen_used_chunk_ids: set[str] = field(default_factory=set)
    decision_calls_used: int = 0
    decision_repairs: int = 0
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
    seen_matched: set[str] = set()
    seen_used: set[str] = set()
    for it in initial_items or []:
        cid = str(it.get("content_id"))
        if cid in pool:
            continue
        it.setdefault("_loop_round", 0)
        pool[cid] = it
        seen_matched.update(str(x) for x in (it.get("matched_chunk_ids") or []) if x)
        seen_used.update(str(x) for x in (it.get("used_chunk_ids") or []) if x)
    return RetrievalLoopState(
        original_qu=original_qu,
        raw_items_by_content_id=pool,
        max_additional_searches=max_additional_searches,
        initial_total_count=initial_total_count,
        seen_matched_chunk_ids=seen_matched,
        seen_used_chunk_ids=seen_used,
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
            "decision_calls_used": state.decision_calls_used,
            "decision_repairs": state.decision_repairs,
        }
        if state.initial_subqueries:
            meta["retrieval_loop"]["subqueries_used"] = state.initial_subqueries
        if state.tool_budget is not None and state.tool_budget.used:
            meta["retrieval_loop"]["tool_actions_used"] = state.tool_budget.used
    if degraded:
        meta["retrieval_degraded"] = True
    return meta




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



DECISION_SYSTEM = (
    "你是收藏问答系统的检索决策器。判断当前候选资料是否足以回答用户问题，不足则决定补充方式。\n"
    "本循环的工具只做收藏库内检索（换词重搜 / 平台时间过滤 / 计数 / 近邻扩展），"
    "不补充收藏库外的信息——外部事实（位置/价格/避坑等）缺失由作答阶段的工具循环补充。\n"
    "决策流程：先判断用户问题需要什么类型的结果，再检查当前候选是否已直接包含该结果。\n"
    "问题需求 → 动作映射：\n"
    "- 需要计数（多少条/几个）→ tool: count_search；\n"
    "- 需要按平台过滤（B站/小红书/抖音等）→ tool: filtered_search(platform=...)；\n"
    "- 需要按作者或内容类型过滤（视频/图文/某博主）→ tool: filtered_search(author?/content_kind?)；\n"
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


def _truncate_tokens(text: str, max_tokens: int) -> str:
    text = (text or "").strip()
    if not text or max_tokens <= 0:
        return ""
    total = count_tokens(text)
    if total <= max_tokens:
        return text
    ratio = max_tokens / max(1, total)
    cut = max(1, int(len(text) * ratio))
    prefix = text[:cut]
    floor = int(cut * 0.65)
    positions = [prefix.rfind(ch) for ch in "。！？.!?\n；;"]
    boundary = max(positions)
    if boundary >= floor:
        prefix = prefix[:boundary + 1]
    return prefix.rstrip()


def _query_terms(query: str) -> list[str]:
    terms: list[str] = []
    for value in re.findall(r"[\u4e00-\u9fff]{2,}|[A-Za-z0-9_]{2,}", query or ""):
        if value not in terms:
            terms.append(value)
        if re.fullmatch(r"[\u4e00-\u9fff]{3,}", value):
            for i in range(len(value) - 1):
                term = value[i:i + 2]
                if term not in terms:
                    terms.append(term)
    return terms


def _query_window(text: str, query: str, max_tokens: int) -> str:
    text = (text or "").strip()
    if not text or max_tokens <= 0:
        return ""
    total = count_tokens(text)
    if total <= max_tokens:
        return text
    positions = [
        text.lower().find(term.lower())
        for term in _query_terms(query)
        if text.lower().find(term.lower()) >= 0
    ]
    if not positions:
        return _truncate_tokens(text, max_tokens)
    ratio = max_tokens / max(1, total)
    approx_chars = max(1, int(len(text) * ratio))
    focus = min(positions)
    start = max(0, focus - max(1, approx_chars // 3))
    window = text[start:start + approx_chars]
    return _truncate_tokens(window, max_tokens)


def _candidate_snippet(item: dict, query: str, max_tokens: int) -> tuple[str, str]:
    chunks = list(item.get("matched_chunks") or [])
    if chunks:
        chunk = chunks[0]
        return (
            str(chunk.get("chunk_id") or ""),
            _query_window(str(chunk.get("text") or ""), query, max_tokens),
        )
    best = item.get("best_chunk") or {}
    return (
        str(best.get("chunk_id") or ""),
        _query_window(str(item.get("document") or ""), query, max_tokens),
    )


def _build_candidate_brief(
    items: list[dict],
    *,
    query: str = "",
    body_items: int = 5,
    body_tokens: int = 300,
    title_items: int = 8,
    total_tokens: int = 2400,
) -> str:
    """Build a token-bounded, query-focused candidate brief."""
    lines: list[str] = []
    seen: set[str] = set()
    used_tokens = 0
    for it in items or []:
        if it.get("is_comment_match"):
            continue
        cid = str(it.get("content_id"))
        if cid in seen:
            continue
        seen.add(cid)
        title = str(it.get("title") or f"content://{cid}")[:60]
        index = len(lines)
        if index < body_items:
            chunk_id, frag = _candidate_snippet(it, query, body_tokens)
            score = float(it.get("score") or 0.0)
            head = f"- [content_id={cid}][score={score:.4f}] {title}"
            if chunk_id:
                head += f" [chunk_id={chunk_id}]"
            line = f"{head}\n  {frag}" if frag else head
        else:
            line = f"- [content_id={cid}] {title}"
        cost = count_tokens(line)
        if lines and used_tokens + cost > total_tokens:
            break
        lines.append(line)
        used_tokens += cost
        if len(lines) >= title_items:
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
            return {"action": "stop", "reason": "duplicate_query"}
        return {"action": "search", "query": q}
    if action == "tool":
        tool = str(obj.get("tool") or "").strip()
        if not tool:
            return {"action": "invalid", "reason": "missing_tool"}
        args = obj.get("args")
        return {"action": "tool", "tool": tool,
                "args": args if isinstance(args, dict) else {}}
    if action == "batch":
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
    brief: str = ""
    facts_txt: str = "[]"
    budget_lines: list = field(default_factory=list)
    hints_txt: str = ""
    candidate_items: list | None = None


def build_qa_decision_context(
    state: RetrievalLoopState,
    *,
    user_id: str = "",
    loop_cfg: Any = None,
) -> DecisionContext:
    """QA 决策上下文构造器（QA-③ 守门：与升级前 decide_next_action 内部
    逐字节一致——brief/facts/budget/hints 的口径与截断完全复刻）。"""
    query = state.original_qu.resolved_query or ""
    loop_cfg = loop_cfg or get_config().retrieval_loop
    brief = _build_candidate_brief(
        merged_items(state),
        query=query,
        body_items=loop_cfg.brief_body_items,
        body_tokens=loop_cfg.brief_body_tokens,
        title_items=loop_cfg.brief_title_items,
        total_tokens=loop_cfg.brief_total_tokens,
    )
    facts_txt = json.dumps(state.facts, ensure_ascii=False)[:500] if state.facts else "[]"

    budget_lines: list[str] = []
    aspects = list(getattr(state.original_qu, "required_aspects", None) or [])
    if aspects:
        budget_lines.append("问题要求覆盖的方面：" + "、".join(aspects[:8]))
    budget = state.tool_budget
    if budget is not None:
        budget_lines.append(f"剩余工具预算：{budget.remaining()} 次调用")
    if state.last_tool_results:
        feedback = "\n".join(f"- {m[:300]}" for m in state.last_tool_results[:6])
        budget_lines.append(f"上轮工具结果：\n{feedback}")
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
        except Exception:
            pass
    return DecisionContext(query=query, brief=brief, facts_txt=facts_txt,
                           budget_lines=budget_lines, hints_txt=hints_txt)


def build_dag_decision_context(
    state: RetrievalLoopState,
    *,
    user_id: str = "",
    loop_cfg: Any = None,
) -> DecisionContext:
    """DAG 决策上下文构造器（组件化规格 §3.1）：与 QA 分属两个构造器，但同样
    启用话题记忆；额外暴露候选 items（供 expand_related 锚点等后续使用）。
    复用的字段组装（query/brief/facts/budget/hints）与 QA 构造器同源，保证一致。"""
    ctx = build_qa_decision_context(state, user_id=user_id, loop_cfg=loop_cfg)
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
    state: RetrievalLoopState | None = None,
) -> dict:
    """Decide with structured JSON and a request-level repair budget."""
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

    max_calls = max(1, int(getattr(loop_cfg, "decision_max_calls", 2) or 2))
    repair_budget = max(0, int(getattr(loop_cfg, "decision_repair_budget", 1) or 0))
    response_format = {"type": "json_object"}

    def _remaining() -> int:
        used = state.decision_calls_used if state is not None else 0
        return max(0, max_calls - used)

    def _consume() -> None:
        if state is not None:
            state.decision_calls_used += 1

    def _repair_messages(raw: str, reason: str) -> list[dict]:
        return [
            *messages,
            {"role": "assistant", "content": (raw or "")[:2000]},
            {"role": "user", "content": (
                f"上一条输出不符合协议，错误原因：{reason}。"
                "只输出一个符合 JSON Schema 的 JSON 对象，不要 Markdown，不要解释。"
            )},
        ]

    async def _emit_decision(model: str, decision: dict, repaired: bool) -> None:
        await _emit(
            "decision",
            phase=phase,
            request_id=request_id,
            model=model,
            action=decision.get("action"),
            repaired=repaired,
            reason=decision.get("reason"),
        )

    small_text = ""
    small_reason = ""
    small_available = False
    small_model_enabled = bool(getattr(loop_cfg, "decision_small_model_enabled", True))
    if small_model_enabled and _remaining() > 0:
        try:
            from omnibox_agent.services.llm_langchain import generate as lg_generate
            model_name = str(getattr(loop_cfg, "decision_small_model_name", "") or "")
            base_url = str(getattr(loop_cfg, "decision_small_model_base_url", "") or "")
            api_key = str(getattr(loop_cfg, "decision_small_model_api_key", "") or "")
            if not (model_name and api_key):
                l2_cfg = get_config().intent_router
                model_name = l2_cfg.model_name or ""
                base_url = l2_cfg.base_url or ""
                api_key = l2_cfg.api_key or ""
            if model_name and api_key:
                small_available = True
                _consume()
                small_text = await lg_generate(
                    messages,
                    ai_config={"modelName": model_name,
                               "baseUrl": base_url,
                               "apiKey": api_key},
                    temperature=0,
                    max_tokens=loop_cfg.decision_max_tokens,
                    no_thinking=True,
                    response_format=response_format,
                )
                small_dec = _parse_decision(small_text, tried_queries)
                if small_dec.get("action") != "invalid":
                    await _emit_decision("small", small_dec, False)
                    return small_dec
                small_reason = str(small_dec.get("reason") or "invalid")
                await _emit("decision_fallback", phase=phase, request_id=request_id,
                            model="small", reason=small_reason)
        except Exception as e:
            small_reason = str(e)
            await _emit("decision_fallback", phase=phase, request_id=request_id,
                        model="small", reason=str(e))

    repaired = bool(small_available and small_text and repair_budget > 0 and _remaining() > 0)
    big_messages = _repair_messages(small_text, small_reason or "invalid") if repaired else messages
    if _remaining() <= 0:
        return {"action": "budget", "reason": "decision_budget_exhausted"}

    _consume()
    text = await generate(
        big_messages,
        temperature=0,
        max_tokens=loop_cfg.decision_max_tokens,
        no_thinking=True,
        response_format=response_format,
    )
    dec = _parse_decision(text, tried_queries)
    if repaired and state is not None:
        state.decision_repairs += 1
    if dec.get("action") != "invalid":
        await _emit_decision("big", dec, repaired)
        if repaired:
            dec["repaired"] = True
        return dec

    invalid_reason = str(dec.get("reason") or "invalid")
    if repaired or repair_budget <= 0 or _remaining() <= 0:
        await _emit_decision("big", dec, repaired)
        return dec

    repair_messages = _repair_messages(text, invalid_reason)
    _consume()
    if state is not None:
        state.decision_repairs += 1
    repaired_text = await generate(
        repair_messages,
        temperature=0,
        max_tokens=min(int(loop_cfg.decision_max_tokens), 256),
        no_thinking=True,
        response_format=response_format,
    )
    repaired_dec = _parse_decision(repaired_text, tried_queries)
    if repaired_dec.get("action") != "invalid":
        repaired_dec["repaired"] = True
    await _emit_decision("big", repaired_dec, True)
    return repaired_dec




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
            rep["matched_chunk_ids"] = sorted({
                *(rep.get("matched_chunk_ids") or []),
                *(it.get("matched_chunk_ids") or []),
            })
            rep["used_chunk_ids"] = sorted({
                *(rep.get("used_chunk_ids") or []),
                *(it.get("used_chunk_ids") or []),
            })
            merged_chunks = {
                str(chunk.get("chunk_id") or ""): chunk
                for chunk in (rep.get("matched_chunks") or [])
                if chunk.get("chunk_id")
            }
            for chunk in it.get("matched_chunks") or []:
                chunk_id = str(chunk.get("chunk_id") or "")
                if chunk_id:
                    merged_chunks[chunk_id] = chunk
            rep["matched_chunks"] = list(merged_chunks.values())
            if float(it.get("score") or 0.0) > float(rep.get("score") or 0.0):
                rep["best_chunk"] = dict(it.get("best_chunk") or {})
                rep["score"] = it.get("score")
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

    返回 {"result": stop|invalid|budget|search|tool|no_gain|failed|budget_rejected, ...}。
    异常只捕 Exception——CancelledError（真取消）必须原样上抛（§9）。
    """
    from omnibox_agent.agent.events import emit as emit_event
    from omnibox_agent.agent.loop import run_blocking
    from omnibox_agent.services.ask_orchestrator import retrieve_candidates

    decision_calls_before = state.decision_calls_used
    try:
        builder = decision_ctx_builder or build_qa_decision_context
        decision_ctx = builder(
            state,
            user_id=str((request_input or {}).get("user_id", "")),
            loop_cfg=loop_cfg,
        )
        decision = await decide_next_action(
            decision_ctx, loop_cfg, decision_system, phase,
            request_id=_request_id(request_input),
            tried_queries=tried_queries,
            state=state)
    except Exception as e:
        return {
            "result": "failed",
            "error": f"decision: {str(e)[:150]}",
            "decision_attempts": state.decision_calls_used - decision_calls_before,
            "decision_repaired": False,
        }

    def _with_decision_stats(payload: dict) -> dict:
        payload["decision_attempts"] = state.decision_calls_used - decision_calls_before
        payload["decision_repaired"] = bool(decision.get("repaired"))
        if decision.get("action") == "invalid":
            payload["decision_invalid_reason"] = decision.get("reason")
        return payload

    if decision["action"] == "stop":
        return _with_decision_stats({"result": "stop", "reason": decision.get("reason")})
    if decision["action"] == "invalid":
        return _with_decision_stats({"result": "invalid", "error": decision.get("reason")})
    if decision["action"] == "budget":
        return _with_decision_stats({
            "result": "budget",
            "error": decision.get("reason") or "decision_budget_exhausted",
        })

    if decision["action"] in ("tool", "batch"):
        payload = await _tool_round(
            state, tried_queries, decision,
            account_ids=account_ids, request_input=request_input,
            retrieval_cfg=retrieval_cfg, loop_cfg=loop_cfg,
            phase=phase)
        return _with_decision_stats(payload)

    q = decision["query"]
    tried_queries.append(q)
    await emit_event("tool_start", phase=phase, tool="retrieve_search",
                     query=q[:200], round=len(state.rounds) + 1)
    try:
        qu = _inherit_qu(state.original_qu, q)
        ri = {**(request_input or {}), "query": q}
        ri.pop("_conv_resolved_query", None)
        pool = await run_blocking(
            retrieve_candidates, qu, account_ids, ri,
            retrieval_cfg,
            candidate_n_override=loop_cfg.max_results_per_search,
        )
        items = pool.items
    except Exception as e:
        await emit_event("tool_done", phase=phase, tool="retrieve_search",
                         ok=False, error=str(e)[:150])
        return {"result": "failed", "query": q, "error": str(e)[:200]}
    await emit_event("tool_done", phase=phase, tool="retrieve_search",
                     ok=True, hits=len(items))

    return _with_decision_stats(_merge_round_items(state, [q], items, loop_cfg))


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
    cap = loop_cfg.max_results_per_search
    mains = [it for it in items if not it.get("is_comment_match")][:cap]
    comments = [it for it in items if it.get("is_comment_match")][:cap]
    round_idx = len(state.rounds) + 1
    for it in mains + comments:
        it["_loop_round"] = round_idx

    added = _merge_into_pool(state, mains + comments)
    round_matched = {
        str(chunk_id)
        for it in mains + comments
        for chunk_id in (it.get("matched_chunk_ids") or [])
        if chunk_id
    }
    round_used = {
        str(chunk_id)
        for it in mains + comments
        for chunk_id in (it.get("used_chunk_ids") or [])
        if chunk_id
    }
    new_matched = round_matched - state.seen_matched_chunk_ids
    new_usable = new_matched & round_used
    state.seen_matched_chunk_ids.update(round_matched)
    state.seen_used_chunk_ids.update(round_used)
    state.additional_searches_used += 1
    q = "; ".join(queries)[:200] if queries else None
    chunk_gain_enabled = bool(getattr(loop_cfg, "chunk_gain_enabled", True))
    has_gain = bool(added)
    if chunk_gain_enabled and (round_matched or round_used):
        has_gain = has_gain or bool(new_usable)
    if not has_gain:
        return {
            "result": "no_gain",
            "query": q,
            "added": [],
            "matched_chunk_ids": sorted(round_matched),
            "used_chunk_ids": sorted(round_used),
            "new_usable_chunk_ids": [],
        }
    return {
        "result": kind,
        "query": q,
        "added": added,
        "matched_chunk_ids": sorted(round_matched),
        "used_chunk_ids": sorted(round_used),
        "new_usable_chunk_ids": sorted(new_usable),
    }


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
    except Exception:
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
    except Exception:
        pass

    if outcome.budget_rejected:
        return {"result": "budget_rejected",
                "error": f"batch size > remaining budget "
                         f"({state.tool_budget.remaining()})"}
    if outcome.infra_error is not None:
        from omnibox_agent.services.retrieval_tool_dispatcher import _unwrap_error
        return {"result": "failed",
                "error": str(_unwrap_error(outcome.infra_error))[:200]}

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
        state.facts.append(fact)

    if outcome.candidate_items:
        return _merge_round_items(
            state, queries, outcome.candidate_items, loop_cfg, kind="tool")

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

    终止优先级（轮末）：llm_stop → invalid → budget → no_gain → failed；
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
    except Exception:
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
        decision_max_calls = max(
            1, int(getattr(loop_cfg, "decision_max_calls", 2) or 2))
        if state.decision_calls_used >= decision_max_calls:
            state.stopped_by = "budget"
            break
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            state.stopped_by = "deadline"
            break
        if round_budget is not None:
            _rem = getattr(round_budget, "remaining", None)
            if callable(_rem) and int(_rem() or 0) <= 0:
                state.stopped_by = "budget"
                break
            _cons = getattr(round_budget, "consume", None)
            if callable(_cons):
                try:
                    _cons(1)
                except Exception as _be:
                    try:
                        await _emit("loop_budget_error", phase=phase,
                                    request_id=_rid, reason=str(_be))
                    except Exception:
                        pass
        entered = True
        if progress_cb is not None:
            try:
                await progress_cb(
                    "filtering",
                    f"正在补充检索（{state.additional_searches_used + 1}/"
                    f"{state.max_additional_searches}）…")
            except Exception as _pe:
                try:
                    await _emit("loop_progress_error", phase=phase,
                                request_id=_rid, reason=str(_pe))
                except Exception:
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
        rec.decision_attempts = int(outcome.get("decision_attempts") or 0)
        rec.decision_repaired = bool(outcome.get("decision_repaired"))
        rec.decision_invalid_reason = str(outcome.get("decision_invalid_reason") or "")
        rec.matched_chunk_ids = list(outcome.get("matched_chunk_ids") or [])
        rec.used_chunk_ids = list(outcome.get("used_chunk_ids") or [])
        rec.new_usable_chunk_ids = list(outcome.get("new_usable_chunk_ids") or [])
        rec.elapsed_ms = int((time.monotonic() - r_start) * 1000)
        try:
            await _emit("loop_round", phase=phase, request_id=_rid,
                        index=len(state.rounds) + 1, result=res,
                        query=(rec.query or "")[:90],
                        added=len(rec.added_content_ids),
                        decision_attempts=rec.decision_attempts,
                        decision_repaired=rec.decision_repaired,
                        decision_invalid_reason=rec.decision_invalid_reason,
                        matched_chunks=len(rec.matched_chunk_ids),
                        used_chunks=len(rec.used_chunk_ids),
                        new_usable_chunks=len(rec.new_usable_chunk_ids),
                        pool=len(state.raw_items_by_content_id))
        except Exception:
            pass
        if res == "stop":
            rec.action = "stop"
            state.stopped_by = "llm_stop"
        elif res == "invalid":
            rec.action = "invalid"
            state.stopped_by = "invalid"
        elif res == "budget":
            rec.action = "budget"
            state.stopped_by = "budget"
        elif res == "failed":
            rec.action = "failed"
            state.stopped_by = "failed"
        elif res == "no_gain":
            rec.action = "no_gain"
            state.stopped_by = "no_gain"
        elif res == "budget_rejected":
            rec.action = "budget"
            state.stopped_by = "budget"
        else:
            rec.action = "search" if res == "search" else "tool"
            state.rounds.append(rec)
            if state.additional_searches_used >= state.max_additional_searches:
                state.stopped_by = "budget"
                break
            continue
        state.rounds.append(rec)
        break

    if entered and state.stopped_by == "gate_skip":
        state.stopped_by = "budget"
    state.elapsed_ms = int((time.monotonic() - t0) * 1000)
    try:
        from omnibox_agent.agent.events import emit as _emit
        await _emit("retrieve_turn_end", phase=phase, request_id=_rid,
                    stopped_by=state.stopped_by,
                    rounds=state.additional_searches_used,
                    unique=len(state.raw_items_by_content_id),
                    elapsed_ms=state.elapsed_ms)
    except Exception:
        pass
    return state
