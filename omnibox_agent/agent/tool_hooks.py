"""工具治理 hook（三期 4.1）：semaphore + 日预算 + 指数退避。

把 services/mcp_wrapper.mcp_limited_call（v4.1）的治理语义平移抽象为
AgentTool 的 before / around / after hook：

  before ：日预算检查（超限 → ToolVetoError，快速失败不占并发位）
  around ：全局 semaphore（持有跨越全部重试）+ 指数退避重试
  after  ：成功审计（attempts / duration_ms，经事件总线发 tool_done）

平移语义（与旧 mcp_limited_call 逐条等价，行为兼容基线）：
  - 预算检查在 semaphore 之前
  - 计数在每次尝试**前**递增（失败尝试也计数——当日熔断口径不变）
  - 退避 2**attempt 秒（1s, 2s, 4s...），仅在还有剩余尝试时睡眠
  - 全部尝试失败 → ToolRetryExhaustedError（RuntimeError 子类，
    兼容旧调用方的 `except RuntimeError` 链）
  - "manager 未初始化"类前置校验不归治理层——由 executor 所属的
    包装模块（mcp_wrapper）在进 hook 前自查，保持旧异常顺序

事件（4.1×4.2 交汇点）：tool_start / tool_done 经 agent.events 总线
发布；未挂载总线时零开销 no-op（eval / 测试路径不受影响）。
"""

from __future__ import annotations

import asyncio
import logging
import time
from collections import defaultdict
from datetime import date
from typing import TYPE_CHECKING, Any, Protocol

from omnibox_agent.agent.events import emit as emit_event

if TYPE_CHECKING:
    from omnibox_agent.agent.tool import AgentTool

log = logging.getLogger(__name__)


# 工具/审计事件的管线 phase（问题⑤：不再硬编码 ask）。
# 管线入口（stream_qa_pipeline / _stream_creative_run / _simple_resume）
# 设置；未设置时保持历史值 "ask"，向后兼容。
import contextvars  # noqa: E402

_pipeline_phase: "contextvars.ContextVar[str]" = contextvars.ContextVar(
    "pipeline_phase", default="ask")


def set_pipeline_phase(phase: str) -> None:
    """设置当前管线内工具/审计事件的 phase 标识（qa / creative / resume）。"""
    _pipeline_phase.set(phase)


def _current_phase() -> str:
    return _pipeline_phase.get()


class ToolVetoError(RuntimeError):
    """before hook 否决（如日预算耗尽）。RuntimeError 子类兼容旧 except 链。"""


class ToolRetryExhaustedError(RuntimeError):
    """around 内全部重试失败。携带最后一次异常。"""

    def __init__(self, message: str, last_error: Exception | None = None):
        super().__init__(message)
        self.last_error = last_error


class ToolHook(Protocol):
    """AgentTool 的治理 hook 协议（before / around / after 三段）。"""

    async def before(self, tool: "AgentTool", args: dict) -> dict:
        """执行前校验/改写参数；可抛 ToolVetoError 否决本次调用。"""

    async def around(self, tool: "AgentTool", args: dict,
                     context: dict | None) -> str:
        """包裹 executor：并发控制 + 重试策略。"""

    async def after(self, tool: "AgentTool", result: str | None,
                    meta: dict) -> None:
        """执行后审计（成功与失败路径都会经过，best-effort）。"""


class ToolGovernance:
    """通用工具治理：semaphore + 日预算 + 指数退避（mcp 语义的抽象版）。

    config 参数由构造方注入（services 层读 core.config 后实例化），
    本类不 import config——保持 agent 层零业务依赖。
    """

    def __init__(
        self,
        *,
        label: str = "tool",
        max_concurrent: int = 3,
        daily_budget: int = 2000,
        max_retries: int = 2,
        backoff_base: float = 2.0,
    ) -> None:
        self.label = label
        self.max_concurrent = max_concurrent
        self.daily_budget = daily_budget
        self.max_retries = max_retries
        self.backoff_base = backoff_base
        # 日预算记账（date_str → 次数 / 是否已打熔断告警）
        self._daily_counts: dict[str, int] = defaultdict(int)
        self._budget_hit: dict[str, bool] = {}
        # semaphore 惰性建：绑定首个使用它的 event loop（与旧实现一致）
        self._sem: asyncio.Semaphore | None = None

    # ── 日预算（对齐 mcp_wrapper 旧口径） ──────────────────────────

    @staticmethod
    def _today() -> str:
        return date.today().isoformat()

    def budget_available(self) -> bool:
        today = self._today()
        if self._daily_counts[today] >= self.daily_budget:
            if not self._budget_hit.get(today):
                log.warning("[%s] daily budget hit: %d/%d calls today",
                            self.label, self._daily_counts[today],
                            self.daily_budget)
                self._budget_hit[today] = True
            return False
        return True

    def daily_usage(self) -> dict[str, int]:
        return dict(self._daily_counts)

    def _incr_count(self) -> None:
        today = self._today()
        self._daily_counts[today] += 1

    def _ensure_sem(self) -> asyncio.Semaphore | None:
        """并发闸：max_concurrent <= 0 表示不限制（对齐 Pi agent-loop 不限流）。"""
        if self.max_concurrent <= 0:
            return None
        if self._sem is None:
            self._sem = asyncio.Semaphore(self.max_concurrent)
        return self._sem

    # ── ToolHook 协议实现 ─────────────────────────────────────────

    async def before(self, tool: "AgentTool", args: dict) -> dict:
        if not self.budget_available():
            raise ToolVetoError(
                f"{self.label} daily budget exhausted "
                f"({self._daily_counts[self._today()]} calls)")
        return args

    async def around(self, tool: "AgentTool", args: dict,
                     context: dict | None) -> str:
        sem = self._ensure_sem()
        last_err: Exception | None = None

        async def _run() -> str:
            nonlocal last_err
            for attempt in range(self.max_retries + 1):
                try:
                    self._incr_count()
                    return await tool.executor(args, context)
                except Exception as e:  # noqa: BLE001 —— 旧语义：一切异常可重试
                    last_err = e
                    if attempt < self.max_retries:
                        backoff = self.backoff_base ** attempt  # 1s, 2s, 4s...
                        log.warning(
                            "[%s] tool %s failed (attempt %d/%d): %s — retry in %.0fs",
                            self.label, tool.name, attempt + 1,
                            self.max_retries + 1, e, backoff)
                        await asyncio.sleep(backoff)
                    else:
                        log.error("[%s] tool %s failed after %d attempts: %s",
                                  self.label, tool.name,
                                  self.max_retries + 1, e)
            raise ToolRetryExhaustedError(
                f"{self.label} tool {tool.name} failed after "
                f"{self.max_retries + 1} attempts: {last_err}", last_err)

        # 不限制并发（max_concurrent<=0）时直连执行，保留日预算/重试语义
        if sem is None:
            return await _run()
        async with sem:
            return await _run()

    async def after(self, tool: "AgentTool", result: str | None,
                    meta: dict) -> None:
        """best-effort 审计（仅观测，失败不影响主流程）。"""
        # 目前经 tool_done 事件外推（无总线时 no-op）
        await emit_event(
            "tool_done", phase=_current_phase(),
            tool=tool.name, ok=meta.get("ok", result is not None),
            attempts=meta.get("attempts"), duration_ms=meta.get("duration_ms"),
        )


async def run_with_hook(tool: "AgentTool", args: dict,
                        context: dict | None = None) -> str:
    """按 before → around → after 编排执行（AgentTool.run 委托到此）。

    after 在成功与失败路径都触发（ok=False 审计），异常原样上抛。
    """
    hook: ToolHook | None = tool.hook
    if hook is None:
        return await tool.executor(args, context)

    start = time.monotonic()
    await emit_event("tool_start", phase=_current_phase(), tool=tool.name)
    args = await hook.before(tool, args)
    ok = False
    result: str | None = None
    try:
        result = await hook.around(tool, args, context)
        ok = True
        return result
    finally:
        await hook.after(tool, result, {
            "ok": ok,
            "duration_ms": int((time.monotonic() - start) * 1000),
        })
