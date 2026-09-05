"""P2 检索工具调度器（RAG-Agent三阶段升级方案 §17.1/§18）。

``RetrievalToolDispatcher`` + ``RequestToolBudget``（挂载 ctx / loop state）。

每次工具批次按固定五段受控管道处理（§17.1）：

    参数预处理 → Schema 校验 → 白名单 + RequestToolBudget 拦截
    → 工具执行 → 结果后处理（归一化 / isError 标记）

规则（红线）：
  - 批大小 ≤ 剩余 RequestToolBudget 且 ≤ §10 的 ticket 余量，超限**整批拒绝**
    （验收 #8）——预扣按批大小、记账按实际执行数（业务错误算执行、
    基础设施错误不算），无预算泄漏；
  - **串并行一票否决**：批内任一工具标记串行（expand_related 依赖锚点结果）
    则整批顺序执行；否则只读检索型工具并行执行（校验/钩子先序 →
    并行 execute → 结果按原调用顺序回填，§17.1 三阶段）；
  - **错误即消息（分级）**：业务错误（参数错误、空命中、工具内部异常）
    转为 isError 标记的结果消息回给决策模型（剩余预算内可改写重试）；
    基础设施错误（ExecutorBusyError / deadline）立即终止（上抛给循环按
    P0 §7 降级）；
  - 各工具经 AgentTool.run() 与共享 ToolGovernance hook（tool_start/
    tool_done 审计语义保留，验收 #1）；
  - P0 的 stop/search 单动作协议不变，批次是 P2 专属协议扩展（§18）。

结果契约（§18）：检索型返回候选增量（items）、count 型返回结构化事实
（fact，写入 RetrievalLoopState.facts，不进 fused_items）；未知键与
非法取值在参数预处理/Schema 阶段判业务错误。
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from typing import Any

from omnibox_agent.core.config import get_config
from omnibox_agent.models.query import QueryUnderstandingResult

log = logging.getLogger(__name__)


# ── RequestToolBudget（§17.1：请求级总动作预算） ─────────────────────────

@dataclass
class RequestToolBudget:
    """单请求工具动作预算（批次预扣、按实际执行记账、无泄漏）。"""

    max: int = 3
    used: int = 0

    def remaining(self) -> int:
        return max(0, int(self.max) - int(self.used))


def ensure_request_tool_budget(holder: dict | None) -> RequestToolBudget:
    """从 ctx.artifacts / loop state 惰性获取请求级工具预算（挂载点，§17.1）。"""
    if holder is None:
        return RequestToolBudget(
            max=int(get_config().retrieval_tools.request_budget_max))
    budget = holder.get("retrieval_tool_budget")
    if budget is None:
        budget = RequestToolBudget(
            max=int(get_config().retrieval_tools.request_budget_max))
        holder["retrieval_tool_budget"] = budget
    return budget


# ── 批次结果契约 ────────────────────────────────────────────────────────

@dataclass
class ToolCallResult:
    """单次工具调用的后处理结果（按原调用顺序回填轮次记录）。"""

    tool: str = ""
    ok: bool = False            # 是否成功执行（业务错误=False）
    is_error: bool = False      # isError 标记（业务错误消息回给决策模型）
    message: str = ""           # 给决策模型的反馈文本
    items: list = field(default_factory=list)   # 候选增量（检索型）
    fact: dict | None = None                     # 结构化事实（count 型）


@dataclass
class BatchOutcome:
    """批次调度结果。"""

    results: list[ToolCallResult] = field(default_factory=list)
    candidate_items: list = field(default_factory=list)   # 候选增量（按调用顺序）
    facts: list[dict] = field(default_factory=list)
    budget_rejected: bool = False                        # 整批拒绝（#8）
    infra_error: Exception | None = None                  # 基础设施错误（终止）
    executed: int = 0                                     # 实际执行数（记账口径）


# ── 错误分级（§17.1：错误即消息） ───────────────────────────────────────

def _unwrap_error(exc: Exception) -> Exception:
    """剥 ToolRetryExhaustedError 的包装（max_retries=0 时一切异常都被包一层）。"""
    from omnibox_agent.agent.tool_hooks import ToolRetryExhaustedError
    if isinstance(exc, ToolRetryExhaustedError) and exc.last_error is not None:
        return exc.last_error
    return exc


def _is_infra_error(exc: Exception) -> bool:
    """基础设施错误：ExecutorBusyError / 超时 → 立即终止（§17.1 / P0 §7）。"""
    from omnibox_agent.agent.loop import ExecutorBusyError
    cause = _unwrap_error(exc)
    return isinstance(cause, (ExecutorBusyError, asyncio.TimeoutError, TimeoutError))


# ── 参数预处理 + Schema 校验（五段管道第 1/2 段） ───────────────────────

_ALLOWED_KEYS: dict[str, set[str]] = {
    "semantic_search": {"query"},
    "filtered_search": {"query", "platform", "time_range", "tags"},
    "temporal_search": {"query", "time_range", "time_start", "time_end"},
    "count_search": {"query", "platform", "time_range", "time_start", "time_end"},
    "expand_related": {"anchor_content_id", "limit"},
    "comment_search": {"query"},
}


def preprocess_args(tool: str, raw: dict) -> tuple[dict | None, str | None]:
    """规范化参数（命名时间窗展开、平台归一、未知键报错）。

    返回 (canonical_args, None) 或 (None, 错误消息)。canonical args 即缓存
    key 的组成部分（§19 canonical tool args）。
    """
    if not isinstance(raw, dict):
        return None, "args 必须是 JSON 对象"
    from omnibox_agent.services.retrieval_tools import expand_time_range

    allowed = _ALLOWED_KEYS.get(tool, set())
    unknown = [k for k in raw if k not in allowed]
    if unknown:
        return None, f"未知参数：{', '.join(sorted(unknown))}（允许：{sorted(allowed)}）"

    out: dict[str, Any] = {}
    for k, v in raw.items():
        if k == "query":
            q = str(v or "").strip()
            if not q:
                return None, "query 不能为空"
            out["query"] = q
        elif k == "platform":
            if v is None or v == "":
                continue
            from omnibox_agent.services.multi_query_retrieval import _normalize_platform
            p = _normalize_platform(v)
            if not p:
                return None, "platform 无效"
            out["platform"] = p
        elif k == "time_range":
            if v is None or v == "":
                continue
            ts, te = expand_time_range(v)
            if ts is None and te is None:
                return None, (f"time_range 无效：{v}（允许 today/this_week/"
                              "this_month/this_year/recent_7_days/recent_30_days/"
                              "recent_90_days/recent_365_days）")
            if ts:
                out["time_start"] = ts
            if te:
                out["time_end"] = te
        elif k in ("time_start", "time_end"):
            if v is None or v == "":
                continue
            from omnibox_agent.services.retrieval_tools import parse_iso
            if parse_iso(v) is None:
                return None, f"{k} 无效：{v}（须为 YYYY-MM-DD 或 ISO 日期时间）"
            out[k] = str(v).strip()
        elif k == "tags":
            if v is None:
                continue
            tags = [str(t).strip() for t in (v if isinstance(v, list) else [v])
                    if str(t).strip()]
            if tags:
                out["tags"] = tags
        elif k == "anchor_content_id":
            try:
                out["anchor_content_id"] = int(v)
            except (ValueError, TypeError):
                return None, f"anchor_content_id 无效：{v}（须为整数）"
        elif k == "limit":
            try:
                out["limit"] = max(1, int(v))
            except (ValueError, TypeError):
                return None, f"limit 无效：{v}（须为整数）"
    return out, None


# ── 调度器（五段受控管道） ───────────────────────────────────────────────

async def dispatch_tool_batch(
    calls: list[dict],
    *,
    base_qu: QueryUnderstandingResult,
    account_ids: list[str],
    request_input: dict,
    retrieval_cfg: Any = None,
    loop_cfg: Any = None,
    budget: RequestToolBudget | None = None,
    phase: str = "qa",
) -> BatchOutcome:
    """调度一个工具调用批次（QA/DAG 检索循环工具轮共用；白名单按 phase 过滤）。

    calls：[{"tool": name, "args": {...}}, ...]（决策模型输出或 DAG 补检词
    转换而来）。串并行一票否决、整批拒绝、错误分级见模块 docstring。
    """
    from omnibox_agent.agent.loop import ask_executor_tickets_available
    from omnibox_agent.services.retrieval_tools import (
        get_tool_registry, tool_is_serial)

    if budget is None:
        budget = ensure_request_tool_budget(None)
    registry = get_tool_registry(phase)   # 组件化：白名单按 phase 暴露清单

    # ── 第 1/2 段：参数预处理 + Schema 校验（先序执行，业务错误不执行不记账）
    prepared: list[tuple[int, str, dict]] = []
    error_results: dict[int, ToolCallResult] = {}
    for idx, call in enumerate(calls or []):
        if not isinstance(call, dict):
            continue
        tool = str(call.get("tool") or "").strip()
        # 第 3 段的白名单检查前置合并：未注册工具 = 业务错误消息
        if tool not in registry:
            error_results[idx] = ToolCallResult(
                tool=tool, is_error=True,
                message=f"未知工具：{tool or '（空）'}（不在白名单）")
            continue
        canonical, err = preprocess_args(tool, call.get("args") or {})
        if err is not None or canonical is None:
            error_results[idx] = ToolCallResult(
                tool=tool, is_error=True, message=f"{tool} 参数错误：{err}")
            continue
        if tool == "semantic_search" and not canonical.get("query"):
            error_results[idx] = ToolCallResult(
                tool=tool, is_error=True,
                message=f"{tool} 参数错误：query 不能为空")
            continue
        prepared.append((idx, tool, canonical))

    if not prepared:
        return BatchOutcome(results=[error_results[i] for i in sorted(error_results)])

    # ── 第 3 段：RequestToolBudget + ticket 余量拦截（整批拒绝，验收 #8）
    tickets = ask_executor_tickets_available()
    if len(prepared) > budget.remaining() or len(prepared) > tickets:
        log.warning("tool batch rejected: size=%d, budget_remaining=%d, tickets=%d",
                    len(prepared), budget.remaining(), tickets)
        return BatchOutcome(budget_rejected=True)

    budget.used += len(prepared)     # 批次预扣

    common_ctx: dict[str, Any] = {
        "base_qu": base_qu,
        "account_ids": list(account_ids or []),
        "request_input": dict(request_input or {}),
        "user_id": (request_input or {}).get("user_id", ""),
        "retrieval_cfg": retrieval_cfg,
        "loop_cfg": loop_cfg,
    }

    outcome = BatchOutcome()
    executed = 0
    results: dict[int, ToolCallResult] = dict(error_results)

    def _post_process(idx: int, tool: str, text: str, sink: dict) -> None:
        nonlocal executed
        executed += 1
        sink_type = sink.get("type")
        if sink_type == "candidates":
            results[idx] = ToolCallResult(
                tool=tool, ok=True, message=text or "",
                items=list(sink.get("items") or []))
        elif sink_type == "fact":
            fact = dict(sink.get("fact") or {})
            results[idx] = ToolCallResult(
                tool=tool, ok=True, message=text or "", fact=fact)
        elif sink_type == "error":
            results[idx] = ToolCallResult(
                tool=tool, is_error=True,
                message=sink.get("message") or text or "工具执行失败")
        else:
            results[idx] = ToolCallResult(tool=tool, ok=True, message=text or "")

    # ── 第 4 段：工具执行（串并行一票否决，§17.1）
    serial = any(tool_is_serial(t) for _, t, _ in prepared)

    async def _run_one(idx: int, tool: str, canonical: dict) -> Exception | None:
        ctxd = {**common_ctx, "sink": {}}
        try:
            text = await registry[tool].run(canonical, ctxd)
        except Exception as e:  # noqa: BLE001 —— 分级在调用侧
            return e
        _post_process(idx, tool, text, ctxd.get("sink") or {})
        return None

    if serial:
        # 一票否决：整批顺序执行；基础设施错误立即中止后续调用
        for idx, tool, canonical in prepared:
            exc = await _run_one(idx, tool, canonical)
            if exc is not None:
                if _is_infra_error(exc):
                    outcome.infra_error = exc
                    break
                executed += 1    # 工具内部异常 → 业务错误（isError 消息）
                results[idx] = ToolCallResult(
                    tool=tool, is_error=True,
                    message=f"{tool} 执行失败：{str(_unwrap_error(exc))[:200]}")
    else:
        # 并行 execute；结果按原调用顺序回填（results 按 idx 记录天然有序）
        raw = await asyncio.gather(
            *[_run_one(idx, tool, canonical)
              for idx, tool, canonical in prepared],
            return_exceptions=True)
        for (idx, tool, _), r in zip(prepared, raw):
            if isinstance(r, BaseException) and not isinstance(r, Exception):
                # CancelledError 等穿透（P0 §9 真取消语义）
                budget.used -= (len(prepared) - executed)
                raise r
            if r is not None:
                if _is_infra_error(r):
                    if outcome.infra_error is None:
                        outcome.infra_error = r
                    continue
                executed += 1
                results[idx] = ToolCallResult(
                    tool=tool, is_error=True,
                    message=f"{tool} 执行失败：{str(_unwrap_error(r))[:200]}")

    # ── 第 5 段：结果后处理（按原调用顺序归一化 + 预算对账，无泄漏）
    budget.used -= (len(prepared) - executed)
    outcome.executed = executed
    outcome.results = [results[i] for i in sorted(results)]
    for r in outcome.results:
        if r.items:
            outcome.candidate_items.extend(r.items)
        if r.fact is not None:
            outcome.facts.append(r.fact)
    if outcome.infra_error is not None:
        log.warning("tool batch infra error (terminate): %s",
                    _unwrap_error(outcome.infra_error))
    return outcome
