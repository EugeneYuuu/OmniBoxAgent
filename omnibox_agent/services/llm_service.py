"""Backward-compat shim（模型层统一入口的旧 import 路径）。

模型层在 llm_langchain.py（传输为 llm_transport.py）；业务函数已迁至
职责层归各自 service。此处统一
re-export，旧 import 路径不断裂。
"""

from __future__ import annotations

from omnibox_agent.services.llm_langchain import (
    LLMReply,
    ToolRejectError,
    _call_llm,
    call_with_tools,
    generate,
    stream_chat,
    stream_chat_with_tools,
)

__all__ = [
    "LLMReply",
    "ToolRejectError",
    "_call_llm",
    "generate",
    "stream_chat",
    "stream_chat_with_tools",
    "call_with_tools",
]
