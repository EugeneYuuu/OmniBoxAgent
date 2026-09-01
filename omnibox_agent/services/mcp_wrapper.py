"""v4.1 MCP limited call wrapper with global semaphore + daily budget + retry.

三期 4.1 收编：semaphore / 日预算 / 指数退避平移至 agent 层 ToolGovernance
（agent/tool_hooks.py），本模块只保留：
  - MCP manager 引用管理与治理实例构建（init_mcp_wrapper）
  - mcp_limited_call：AgentTool executor 路径的薄封装（对外签名与异常
    语义不变，ingestion / video_worker 调用方零改动）
  - mcp_agent_tool 工厂：把一个 MCP 工具包装成 AgentTool（definition +
    executor + 治理 hook），供后续 LLM 工具调用（三期 4.3）复用

行为兼容基线（与 v4.1 实现逐条对齐，见 tests/test_tool_hooks.py）：
  - 未初始化 → RuntimeError("MCP wrapper not initialized ...")
  - 日预算耗尽 → RuntimeError（ToolVetoError 子类）
  - 每次尝试前计数（失败尝试也计数）；退避 2**attempt 秒
  - 全部重试失败 → RuntimeError（ToolRetryExhaustedError 子类）
"""

from __future__ import annotations

import logging
from typing import Any

from omnibox_agent.agent.tool import AgentTool, ToolExecutor
from omnibox_agent.agent.tool_hooks import ToolGovernance
from omnibox_agent.core.config import get_config
from omnibox_agent.core.llm_types import ToolDefinition

log = logging.getLogger(__name__)

# ── MCP manager reference (set during harness startup) ──
_mcp_manager: Any = None

# ── 治理实例（semaphore + 日预算 + 指数退避；init 时按 config 构建） ──
_governance: ToolGovernance | None = None


def init_mcp_wrapper(mcp_manager: Any) -> None:
    """Set the MCP manager reference and build the governance hook."""
    global _mcp_manager, _governance
    _mcp_manager = mcp_manager
    cfg = get_config()
    if _governance is None:
        _governance = ToolGovernance(
            label="mcp",
            max_concurrent=cfg.ingestion.max_concurrent_mcp,
            daily_budget=cfg.ingestion.mcp_daily_budget,
            max_retries=cfg.ingestion.mcp_retry_max,
        )
    log.info("MCP wrapper initialized (concurrency=%d, daily_budget=%d)",
             cfg.ingestion.max_concurrent_mcp, cfg.ingestion.mcp_daily_budget)


def _governance_or_build() -> ToolGovernance:
    """取治理实例；init 前被调用时按当前 config 现建（对齐旧惰性 semaphore）。"""
    global _governance
    if _governance is None:
        cfg = get_config()
        _governance = ToolGovernance(
            label="mcp",
            max_concurrent=cfg.ingestion.max_concurrent_mcp,
            daily_budget=cfg.ingestion.mcp_daily_budget,
            max_retries=cfg.ingestion.mcp_retry_max,
        )
    return _governance


def _make_executor(tool: str) -> ToolExecutor:
    """把 `_mcp_manager.call(tool, **kwargs)` 闭包为 AgentTool executor。"""

    async def _execute(args: dict, context: dict | None) -> str:
        if _mcp_manager is None:
            # 前置校验（旧顺序：未初始化优先于预算/重试，不进退避循环）
            raise RuntimeError(
                "MCP wrapper not initialized — call init_mcp_wrapper() first")
        return await _mcp_manager.call(tool, **args)

    return _execute


async def mcp_limited_call(tool: str, **kwargs) -> str:
    """Global rate-limited + budget-protected MCP call with exponential backoff.

    薄封装：kwargs 作为 args 交给临时 AgentTool，治理（预算/并发/重试）
    由 ToolGovernance hook 执行。

    Args:
        tool: Prefixed tool name (server__tool)
        **kwargs: Tool arguments

    Returns:
        Tool result string

    Raises:
        RuntimeError: If MCP manager not initialized, budget exhausted, or all retries fail
    """
    # 前置校验保持旧顺序：未初始化 → 立即失败，不进预算/退避循环
    if _mcp_manager is None:
        raise RuntimeError(
            "MCP wrapper not initialized — call init_mcp_wrapper() first")
    at = AgentTool(
        definition=ToolDefinition(
            name=tool, description="MCP tool call (ephemeral)"),
        executor=_make_executor(tool),
        audit={"source": "mcp", "ephemeral": True},
        hook=_governance_or_build(),
    )
    return await at.run(kwargs)


def mcp_agent_tool(
    tool: str,
    *,
    description: str = "",
    parameters: dict | None = None,
) -> AgentTool:
    """把一个 MCP 工具包装为可注册给 LLM 的 AgentTool（含治理 hook）。

    三期 4.3 反射式 agent 及后续 MCP 工具直曝消费；调用仍经
    ToolGovernance（semaphore / 日预算 / 指数退避）。
    """
    return AgentTool(
        definition=ToolDefinition(
            name=tool,
            description=description or f"MCP tool {tool}",
            parameters=parameters or {"type": "object", "properties": {}},
        ),
        executor=_make_executor(tool),
        budget={"source_budget": "ingestion.mcp_daily_budget"},
        audit={"source": "mcp"},
        hook=_governance_or_build(),
    )


def get_mcp_daily_usage() -> dict[str, int]:
    """Get daily MCP call counts (for monitoring/dashboard)."""
    if _governance is None:
        return {}
    return _governance.daily_usage()


def is_mcp_budget_available() -> bool:
    """Check if MCP daily budget still allows calls."""
    if _governance is None:
        return True
    return _governance.budget_available()
