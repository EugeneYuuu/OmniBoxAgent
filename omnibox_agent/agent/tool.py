"""AgentTool：工具执行原语（二期 3.4 类型层，三期 4.1 hook 接管执行）。

组成：ToolDefinition（core，schema 声明）+ executor（执行体）+ 预算/审计
元数据 + 治理 hook。

归属：住 agent/ 框架层，依赖 core.llm_types.ToolDefinition（agent → core
合法）。
  - 三期 4.1：mcp_wrapper.mcp_limited_call 的 semaphore/日预算/指数退避
    平移为 ToolGovernance（agent/tool_hooks），mcp_limited_call 收编为
    executor 实现之一；run() 经 before/around/after hook 编排执行。
  - 三期 4.3：反射式 agent 经 call_with_tools 消费 ToolDefinition 列表，
    retrieve_again 工具经本类 + ToolGovernance 执行（有界）。

executor 签名：async (args: dict, context: dict | None) -> str
hook 协议（agent.tool_hooks.ToolHook）：before(args) → around(executor)
→ after(result, meta)；二期占位的同步 before_hook/after_hook 字段已被
该协议取代（此前无任何赋值方，属纯占位演进）。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any, Awaitable, Callable

from omnibox_agent.core.llm_types import ToolDefinition

if TYPE_CHECKING:
    from omnibox_agent.agent.tool_hooks import ToolHook

# executor：args（LLM 给出的工具参数）+ context（调用上下文，可空）→ 工具结果文本
ToolExecutor = Callable[[dict, dict | None], Awaitable[str]]


@dataclass
class AgentTool:
    """一个可被 LLM 调用的工具（schema + 执行 + 治理元数据）。"""

    definition: ToolDefinition
    executor: ToolExecutor

    # 治理元数据（hook 层消费）
    budget: dict[str, Any] = field(default_factory=dict)
    #   约定键：daily_limit / max_concurrent / max_calls（单请求调用上限）/
    #   timeout_s（可缺省）
    audit: dict[str, Any] = field(default_factory=dict)
    #   约定键：owner / enabled / source（"mcp" | "builtin" | ...）/ calls

    # 治理 hook（三期 4.1；None = 直连 executor，无并发/预算/重试治理）
    hook: "ToolHook | None" = None

    @property
    def name(self) -> str:
        return self.definition.name

    def to_definition_dict(self) -> dict:
        """render 阶段：转 llm 层 tools 参数元素（OpenAI function 定义）。"""
        return self.definition.to_dict()

    async def run(self, args: dict, context: dict | None = None) -> str:
        """执行工具：有 hook 时经 before/around/after 治理编排。"""
        if self.hook is None:
            return await self.executor(args, context)
        from omnibox_agent.agent.tool_hooks import run_with_hook
        return await run_with_hook(self, args, context)
