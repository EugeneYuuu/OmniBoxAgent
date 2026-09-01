"""AgentMessage：双层消息 IR（对齐 Pi ch06 两层消息：role 判别联合类型）。

职责：跨轮会话历史的权威内部格式（"内富"层）——树重放/前端注入历史
升格为 IR 后，在两个边界各做一次转换（services/message_pipeline.py）：

  - LLM 边界 convert_to_llm：IR → wire dict（"外严"，3 种标准角色）
  - UI 边界 convert_to_ui：IR → 白名单投影（历史回放 API；实时帧由管线直接生成
    ndjson，不经此转换——两套独立字段契约）

消息分类（role 字段即判别字段，等价 Pi 的
`AgentMessage = Message | CustomAgentMessages[keyof CustomAgentMessages]`）：
  - Message（标准消息，可直接发送给 LLM）：UserMessage / AssistantMessage /
    ToolResultMessage（role 依次为 user / assistant / tool）
  - CustomAgentMessages（仅 Agent 内部使用的扩展消息，LLM 边界折叠为 user 或过滤）：
    CustomMessage（通用扩展槽）/ BranchSummaryMessage / CompactionSummaryMessage
    注：Pi 文档的自定义 role 写作 toolResult，本系统内层复用 wire 口径 "tool"
    （OpenAI 兼容边界要求 tool，同名透传零映射）。

kind 是 role 之内的附加值（assistant 分化 text/tool_call/reasoning/clarify、
tool 默认 tool_result 等），供 UI 投影按 kind 分派渲染，不再承担类型判别。

单轮运行时消息（ReasoningOutput.messages、reflective 工具往返）保持
wire dict，不经 IR（技术方案 §3.4 边界：两个读者的冲突在跨轮历史）。

归属：住 agent/ 框架层；ContextBuilder/message_pipeline（services/）依赖本类型，
方向 services → agent 合法。
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


class Role:
    """AgentMessage.role 取值（判别字段，等价 Pi Message | CustomAgentMessages 联合）。"""

    # ── 标准角色（Message：可直接发送给 LLM） ──
    USER = "user"
    ASSISTANT = "assistant"
    TOOL = "tool"  # Pi 文档写作 toolResult；OpenAI 兼容 wire 需 tool，边界同名透传

    # ── 自定义角色（CustomAgentMessages：仅 Agent 内部使用） ──
    CUSTOM = "custom"  # 通用扩展槽（对应 Pi CustomMessage）
    BRANCH_SUMMARY = "branchSummary"  # 分支切换摘要（对应 Pi BranchSummaryMessage）
    COMPACTION_SUMMARY = "compactionSummary"  # 上下文压缩摘要（对应 Pi CompactionSummaryMessage）


class MessageKind:
    """AgentMessage.kind 附加值（UI 投影按 kind 分派渲染；assistant 内部分化）。"""

    TEXT = "text"                # 普通对话内容
    REASONING = "reasoning"      # 模型思考（convert_to_llm 过滤）
    TOOL_CALL = "tool_call"      # assistant 发起的工具调用
    TOOL_RESULT = "tool_result"  # 工具执行结果
    CLARIFY = "clarify"          # 澄清气泡（assistant 提问 + options 富 meta；UI 特殊渲染）
    COMPACTION_SUMMARY = "compaction_summary"  # 上下文压缩摘要（历史被压缩后的一等公民消息）
    BRANCH_SUMMARY = "branch_summary"          # 分支切换摘要（被放弃分支的"遗言"）


def is_custom_role(role: str) -> bool:
    """自定义角色判定：LLM 边界不直通，折叠为 user 或按 exclude_from_context 过滤。"""
    return role in (Role.CUSTOM, Role.BRANCH_SUMMARY, Role.COMPACTION_SUMMARY)


@dataclass
class AgentMessage:
    """带元数据的消息 IR 基类（role 为判别字段）。meta 承载 kind/成本/时间戳等管线决策依据。"""

    role: str                        # 判别字段：Role.*（user | assistant | tool | custom | ...）
    content: str = ""
    kind: str = MessageKind.TEXT
    meta: dict[str, Any] = field(default_factory=dict)
    # meta 约定键：
    #   kind        见 MessageKind（冗余存 meta 便于管线过滤）
    #   cost        {"input_tokens": int, "output_tokens": int}（可缺省）
    #   ts          创建时间戳（单调时间，便于排序/淘汰）
    #   truncated   内容被截断的标记（历史遗留，UI 投影仍透出）
    #   exclude_from_context  对 UI 可见、对 LLM 不可见（convert_to_llm 过滤，Pi excludeFromContext）
    #   reasoning   assistant 附带的思考全文（ReasoningStream 累积，上树供回放折叠）
    #   tool_calls / tool_call_id  TOOL_CALL / TOOL_RESULT 的 wire 配对字段

    def __post_init__(self) -> None:
        if "kind" not in self.meta:
            self.meta["kind"] = self.kind
        if "ts" not in self.meta:
            self.meta["ts"] = time.monotonic()

    # ── 序列化（持久化上树 / session_context 传递 / UI 投影基础） ──────

    def to_dict(self) -> dict[str, Any]:
        """IR → dict（agent_session_entry.meta 与 session_context.recent 的形态）。"""
        return {"role": self.role, "content": self.content,
                "kind": self.kind, "meta": dict(self.meta)}

    @classmethod
    def from_dict(cls, d: dict[str, Any]) -> "AgentMessage":
        """dict → IR（按 role 判别升级为对应子类）。旧数据兼容映射：
        - 无 kind → text（前端注入 history / 改造前的树条目）
        - meta.type == "clarify" → CLARIFY（改造前 clarify 上树的形态）
        - kind=compaction_summary / branch_summary 且 role 仍为 user → 升级为自定义
          角色（改造前的两种富消息未用角色判别，这里补全判别口径）
        """
        if not isinstance(d, dict):
            raise TypeError(f"AgentMessage.from_dict expects dict, got {type(d).__name__}")
        meta = dict(d.get("meta") or {})
        # kind 回退链：顶层 kind → meta.kind（IR 冗余存储）→ 兼容映射
        kind = d.get("kind") or meta.get("kind")
        if not kind:
            kind = (MessageKind.CLARIFY if meta.get("type") == "clarify"
                    else MessageKind.TEXT)
        role = d.get("role") or Role.USER
        # 旧数据规范化：kind 标记的两种富消息 → 自定义角色（判别口径统一）
        if kind == MessageKind.COMPACTION_SUMMARY:
            role, cls_ = Role.COMPACTION_SUMMARY, CompactionSummaryMessage
        elif kind == MessageKind.BRANCH_SUMMARY:
            role, cls_ = Role.BRANCH_SUMMARY, BranchSummaryMessage
        else:
            cls_ = _ROLE_CLASS.get(role, AgentMessage)
        return cls_(role=role, content=d.get("content") or "",
                    kind=kind, meta=meta)


# ── Message：标准消息（可直接发送给 LLM） ──────────────────────────────
# 子类显式 __init__：content 作为首个位置参数（dataclass 默认把基类首字段
# role 排最前，位置构造会错位），role 仅允许关键字覆盖（对齐 Pi 定死 role）。

@dataclass(init=False)
class UserMessage(AgentMessage):
    """用户输入（role=user）。"""
    role: str = Role.USER

    def __init__(self, content: str = "", kind: str = MessageKind.TEXT,
                 meta: dict[str, Any] | None = None, *,
                 role: str = Role.USER) -> None:
        AgentMessage.__init__(self, role=role, content=content, kind=kind,
                              meta={} if meta is None else meta)


@dataclass(init=False)
class AssistantMessage(AgentMessage):
    """LLM 回复（role=assistant）；kind 分化 text / tool_call / reasoning / clarify。"""
    role: str = Role.ASSISTANT

    def __init__(self, content: str = "", kind: str = MessageKind.TEXT,
                 meta: dict[str, Any] | None = None, *,
                 role: str = Role.ASSISTANT) -> None:
        AgentMessage.__init__(self, role=role, content=content, kind=kind,
                              meta={} if meta is None else meta)


@dataclass(init=False)
class ToolResultMessage(AgentMessage):
    """工具执行结果（role=tool + meta.tool_call_id）。"""
    role: str = Role.TOOL
    kind: str = MessageKind.TOOL_RESULT

    def __init__(self, content: str = "", kind: str = MessageKind.TOOL_RESULT,
                 meta: dict[str, Any] | None = None, *,
                 role: str = Role.TOOL) -> None:
        AgentMessage.__init__(self, role=role, content=content, kind=kind,
                              meta={} if meta is None else meta)


# ── CustomAgentMessages：仅 Agent 内部使用的扩展消息 ───────────────────

@dataclass(init=False)
class CustomMessage(AgentMessage):
    """通用扩展槽（role=custom，对应 Pi CustomMessage）。

    应用层需要新增内部消息类型时，继承本类并固定 role 值即可——核心层零依赖，
    边界把新 role 折叠为 user 或按 exclude_from_context 过滤（对齐 Pi 声明合并思路）。
    """
    role: str = Role.CUSTOM

    def __init__(self, content: str = "", kind: str = MessageKind.TEXT,
                 meta: dict[str, Any] | None = None, *,
                 role: str = Role.CUSTOM) -> None:
        AgentMessage.__init__(self, role=role, content=content, kind=kind,
                              meta={} if meta is None else meta)


@dataclass(init=False)
class BranchSummaryMessage(AgentMessage):
    """分支切换摘要（role=branchSummary，被放弃分支的"遗言"）。"""
    role: str = Role.BRANCH_SUMMARY
    kind: str = MessageKind.BRANCH_SUMMARY

    def __init__(self, content: str = "", kind: str = MessageKind.BRANCH_SUMMARY,
                 meta: dict[str, Any] | None = None, *,
                 role: str = Role.BRANCH_SUMMARY) -> None:
        AgentMessage.__init__(self, role=role, content=content, kind=kind,
                              meta={} if meta is None else meta)


@dataclass(init=False)
class CompactionSummaryMessage(AgentMessage):
    """上下文压缩摘要（role=compactionSummary，历史被压缩后的一等公民消息）。"""
    role: str = Role.COMPACTION_SUMMARY
    kind: str = MessageKind.COMPACTION_SUMMARY

    def __init__(self, content: str = "", kind: str = MessageKind.COMPACTION_SUMMARY,
                 meta: dict[str, Any] | None = None, *,
                 role: str = Role.COMPACTION_SUMMARY) -> None:
        AgentMessage.__init__(self, role=role, content=content, kind=kind,
                              meta={} if meta is None else meta)


# role → 具体子类（from_dict 判别表；未知角色回退基类）
_ROLE_CLASS: dict[str, type[AgentMessage]] = {
    Role.USER: UserMessage,
    Role.ASSISTANT: AssistantMessage,
    Role.TOOL: ToolResultMessage,
    Role.CUSTOM: CustomMessage,
    Role.BRANCH_SUMMARY: BranchSummaryMessage,
    Role.COMPACTION_SUMMARY: CompactionSummaryMessage,
}