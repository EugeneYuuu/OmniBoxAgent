"""LLM 基础类型（二期 3.4 类型层）。

对照 PiAgent `pi-ai` 的类型分层转写：
  - Message / ToolDefinition —— provider wire 格式一比一对齐的纯类型，
    `to_dict()` 产物即 OpenAI 兼容请求体片段；无业务语义，故下沉 core
    （与 llm_compat 同理；传输实现住 services/，类型为两层共享）。
  - ThinkingLevel —— 思考级别统一枚举（R4：起步只实现 OFF/DEFAULT 两档
    映射，其余档位保留枚举值向前兼容 Pi 六档）。
  - LLMEventType / LLMEvent —— 统一事件协议（对齐 pi-ai 12 种
    AssistantMessageEvent）。R3 裁剪：不实现 partial 快照，事件只携带
    增量与终态信息。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any


# ── 消息（provider wire 格式） ──────────────────────────────────────────

@dataclass
class Message:
    """OpenAI 兼容 wire 格式消息。to_dict() 即 chat.completions 请求体元素。"""

    role: str                                 # user | assistant | tool
    content: str = ""
    tool_calls: list[dict] | None = None       # assistant: OpenAI tool_calls 格式
    tool_call_id: str | None = None            # role=tool: 对应的调用 id
    name: str | None = None

    def to_dict(self) -> dict:
        d: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls is not None:
            d["tool_calls"] = self.tool_calls
        if self.tool_call_id is not None:
            d["tool_call_id"] = self.tool_call_id
        if self.name is not None:
            d["name"] = self.name
        return d

    @classmethod
    def from_dict(cls, d: dict) -> "Message":
        return cls(
            role=d.get("role", "user"),
            content=d.get("content") or "",
            tool_calls=d.get("tool_calls"),
            tool_call_id=d.get("tool_call_id"),
            name=d.get("name"),
        )


def messages_to_dicts(messages: list["Message"]) -> list[dict]:
    return [m.to_dict() for m in messages]


def dicts_to_messages(dicts: list[dict]) -> list["Message"]:
    return [Message.from_dict(d) for d in dicts]


# ── 工具定义（provider wire 格式） ──────────────────────────────────────

@dataclass
class ToolDefinition:
    """工具 schema 声明。to_dict() 即 OpenAI function 定义（含 type 包裹）。"""

    name: str
    description: str = ""
    parameters: dict = field(default_factory=dict)   # JSON Schema

    def to_dict(self) -> dict:
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": self.parameters,
            },
        }


# ── 思考级别（R4：起步两档） ────────────────────────────────────────────

class ThinkingLevel(str, Enum):
    """统一思考级别枚举（对齐 Pi ThinkingLevel；本项目仅实现 OFF/DEFAULT）。"""

    OFF = "off"
    MINIMAL = "minimal"   # 预留（R4：翻译表不填）
    LOW = "low"           # 预留
    MEDIUM = "medium"     # 预留
    HIGH = "high"         # 预留
    XHIGH = "xhigh"       # 预留
    DEFAULT = "default"   # 不干预：provider 默认行为


# ── 统一事件协议（R3：无 partial 快照） ─────────────────────────────────

class LLMEventType(str, Enum):
    """模型调用统一事件（对齐 pi-ai AssistantMessageEvent 12 种）。"""

    START = "start"
    TEXT_START = "text_start"
    TEXT_DELTA = "text_delta"
    TEXT_END = "text_end"
    THINKING_START = "thinking_start"
    THINKING_DELTA = "thinking_delta"
    THINKING_END = "thinking_end"
    TOOLCALL_START = "toolcall_start"
    TOOLCALL_DELTA = "toolcall_delta"
    TOOLCALL_END = "toolcall_end"
    DONE = "done"
    ERROR = "error"


@dataclass
class LLMEvent:
    """单次模型调用事件。

    R2：错误以 ERROR 事件流出翻译器（对齐 Pi StreamFunction 不 throw），
    由 llm 层适配边界（generate/_call_llm/stream_chat）转回异常，保持
    本项目既有 except 链（Gate fail-open / ParseStep 降级等）语义不变。

    R3：不携带 partial Message 快照——业务层只消费 delta 与终态。
    """

    type: LLMEventType
    delta: str = ""                # text_delta / thinking_delta / toolcall_delta 增量
    text: str = ""                 # text_end：本次调用累计正文（终态快照，仅一处）
    thinking: str = ""             # thinking_end：累计思考（终态快照）
    tool_calls: list[dict] = field(default_factory=list)   # toolcall_end / done
    finish_reason: str | None = None
    error: Exception | None = None  # type=ERROR 时携带原始异常
