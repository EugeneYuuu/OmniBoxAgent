"""意图路由层（统一意图识别器 + 复杂度路由）。

阶段一（纯接线）：
  - IntentRoute：四路线枚举（greeting/conversation/ask/dag），统一意图识别器
    直接输出该枚举，ask.py 按枚举分发到各管线。
  - ComplexityRouter：历史兼容壳（仅含 ask/dag），保留以供旧 import 路径，
    新代码一律使用 IntentRoute + recognize_intent（见 intent_recognizer.py）。

统一识别器实现见 omnibox_agent/agent/orchestration/intent_recognizer.py。
"""

from __future__ import annotations

from enum import Enum
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from omnibox_agent.agent.context import AgentContext


class IntentRoute(str, Enum):
    """四路线枚举：统一意图识别器的直接输出。

    greeting    — 寒暄（不检索、不依赖记忆，独立路线）
    conversation— 会话指代纯回顾（答案在会话记忆，不需检索）
    ask         — 简单路线（单步检索 + 生成）
    dag         — 复杂路线（多步编排 + 多次检索）
    """

    GREETING = "greeting"
    CONVERSATION = "conversation"
    ASK = "ask"
    DAG = "dag"

    @property
    def is_retrieval(self) -> bool:
        """是否需要检索收藏库（greeting/conversation 否，ask/dag 是）。"""
        return self in (IntentRoute.ASK, IntentRoute.DAG)


class ComplexityRouter:
    """历史兼容壳（仅 ask/dag）。

    新阶段一律改用 IntentRoute + recognize_intent（intent_recognizer.py）。
    保留仅防止旧 import 路径断裂；本类不再被 ask.py 调用。
    """

    def route(self, ctx: AgentContext) -> str:
        """兼容旧签名：返回 "ask" | "dag"。

        新代码不应再依赖 ctx.artifacts["complexity"]；统一识别器直接输出
        IntentRoute。此处保留为 safe default 以便回退场景不报错。
        """
        complexity = ctx.artifacts.get("complexity")
        if complexity is not None:
            return "dag" if getattr(complexity, "type", "simple") == "complex" else "ask"
        return "ask"
