"""消息管线（双层消息的两个转换边界，对照 ch06 两层消息 / convertToLlm 设计）。

IR（AgentMessage）的权威层 = **跨轮会话历史**：agent_session_entry 树重放出
session_context.recent（IR dict 列表），前端注入 history 也在此升格为 IR。
IR 以 role 字段判别（3 种标准角色 user/assistant/tool + 自定义扩展角色
custom/branchSummary/compactionSummary），两个读者在边界上各做一次转换：

  to_agent_messages   入口：dict（树条目 / 前端注入 history）→ IR（role 判别子类）
  convert_to_llm      LLM 边界翻译：IR → wire dict（"外严"，三类标准角色；自定义
                      角色折叠为 user / 按 exclude_from_context 过滤）
  convert_to_ui       UI 边界投影：IR → 白名单字段（历史回放 API 消费；自定义角色
                      投影回 user，前端仍按 kind 分派压缩/分支气泡渲染）

单轮运行时消息（ReasoningOutput.messages、reflective 工具往返）保持 wire
dict，不经本管线——两个读者的冲突（LLM 要扁平 wire / UI 要结构化富信息）
只存在于跨轮历史。

依赖方向：services → agent（agent/message.py）合法；estimate_tokens 延迟
导入避免 session_store → message_pipeline → compaction → session_store 环。
"""

from __future__ import annotations

from omnibox_agent.agent.message import (
    AgentMessage,
    BranchSummaryMessage,
    CompactionSummaryMessage,
    MessageKind,
    is_custom_role,
)

# UI 投影的 meta 白名单（其余键一律不透出，防内部字段泄漏给前端）
_UI_META_WHITELIST = (
    "options", "recommended_key", "recommendedKey", "importance",
    "content_ids", "contentIds", "reasoning", "truncated",
)

# 白名单键 → UI 契约键（camelCase，对齐 done 帧 contentIds / clarify 帧
# recommendedKey 的既有前端惯例）
_UI_META_KEY_MAP = {
    "content_ids": "contentIds",
    "recommended_key": "recommendedKey",
}


def to_agent_messages(items: list[dict] | None) -> list[AgentMessage]:
    """入口：dict 列表 → IR 列表。

    输入兼容三种形态（from_dict 内做兼容映射）：
      - 树重放 IR dict（含 kind/meta）
      - 前端注入 history（仅 role/content，kind 缺省 → text）
      - 旧 clarify 条目（meta.type=clarify → CLARIFY）
    非 dict 条目静默跳过。
    """
    if not items:
        return []
    out: list[AgentMessage] = []
    for m in items:
        if not isinstance(m, dict):
            continue
        try:
            out.append(AgentMessage.from_dict(m))
        except TypeError:
            continue
    return out


def convert_to_llm(messages: list[AgentMessage]) -> list[dict]:
    """LLM 边界翻译（IR → wire dict，"外严"层，对齐 Pi convertToLlm）。

    输出收敛为三类角色：user / assistant / tool（system / 自定义富消息一律
    折叠进 user）。规则表：
      | 输入                                        | 输出                                  |
      |---------------------------------------------|---------------------------------------|
      | role=user/assistant/tool（标准消息）            | 按 kind 分支（见下）                   |
      | role=custom/branchSummary/compactionSummary  | {role: user, content}（自定义折叠）     |
      | kind=reasoning                              | 过滤（历史思考不喂 LLM）               |
      | kind=tool_call                              | {role: assistant, content, tool_calls}|
      | kind=tool_result                            | {role: tool, content, tool_call_id}   |
      | 输入 role=system                            | 收敛为 user                            |
      | meta.exclude_from_context                   | 过滤                                  |
    """
    out: list[dict] = []
    for m in messages:
        if m.meta.get("exclude_from_context"):
            continue
        if m.kind == MessageKind.REASONING:
            continue
        if is_custom_role(m.role) or m.kind in (MessageKind.COMPACTION_SUMMARY,
                                                MessageKind.BRANCH_SUMMARY):
            # 自定义内部状态消息 → user（对齐 Pi convertToLlm 全转 user；
            # kind 回退兜底：未经 from_dict 规范化而直接构造的旧形态）
            out.append({"role": "user", "content": m.content})
            continue
        if m.kind == MessageKind.TOOL_CALL:
            item: dict = {"role": "assistant", "content": m.content}
            _tc = m.meta.get("tool_calls") or []
            if _tc:  # 无 tool_calls 时不输出空数组（部分 provider 拒绝 tool_calls: []）
                item["tool_calls"] = _tc
            out.append(item)
            continue
        if m.kind == MessageKind.TOOL_RESULT:
            out.append({"role": "tool", "content": m.content,
                        "tool_call_id": m.meta.get("tool_call_id")})
            continue
        # text / clarify：按 role 透传，但角色收敛为三类（system / 未知 → user）
        role = m.role if m.role in ("user", "assistant", "tool") else "user"
        out.append({"role": role, "content": m.content})
    return out


def convert_to_ui(messages: list[AgentMessage]) -> list[dict]:
    """UI 边界投影（IR → 白名单字段，历史回放 API 消费）。

    基础字段 {role, content, kind}；role 收敛三类标准角色（自定义角色
    custom/branchSummary/compactionSummary 投影回 user——改造前这几种富消息
    的 UI role 即 user，前端按 kind 分派压缩/分支气泡渲染，wire 契约不变）。
    meta 只透出白名单键并规范化为 UI 契约键（content_ids → contentIds、
    recommended_key → recommendedKey；clarify 的 options、assistant 的
    contentIds/reasoning/truncated），空值键不输出。ts 由 API 层用树条目的
    created_at 覆盖（IR 内 ts 是单调时钟，不适合展示）。
    """
    out: list[dict] = []
    for m in messages:
        meta: dict = {}
        for k, v in (m.meta or {}).items():
            if k not in _UI_META_WHITELIST or v in (None, "", [], {}):
                continue
            meta[_UI_META_KEY_MAP.get(k, k)] = v
        role = m.role if m.role in ("user", "assistant", "tool") else "user"
        item = {"role": role, "content": m.content, "kind": m.kind}
        if meta:
            item["meta"] = meta
        out.append(item)
    return out


def _replay_entry(e) -> AgentMessage | None:
    """单条树条目 → IR；返回 None 表示跳过（仅 interrupted 未答）。

    - message          → from_dict 兼容映射（meta.kind / 旧 clarify / 缺省 text；
      compaction/branch 的 kind 标记升级为自定义角色）
    - branch_summary   → BranchSummaryMessage（role=branchSummary，分支遗言，一等公民消息）
    - compaction       → CompactionSummaryMessage（role=compactionSummary，压缩摘要，
      一等公民消息；主 LLM 路径经 session_store.summary + session_memory_suffix 注入
      system，本路径供历史回放 API 消费，LLM 边界折叠为 user）
    """
    etype = getattr(e, "entry_type", None)
    if etype == "message":
        if getattr(e, "status", "") == "interrupted":
            return None
        # 经 from_dict 走兼容映射：meta.kind 优先，meta.type=clarify → CLARIFY，
        # 缺省 text；compaction/branch 的 kind 标记升级为自定义角色
        return AgentMessage.from_dict({
            "role": getattr(e, "role", None) or "user",
            "content": getattr(e, "content", None) or "",
            "meta": dict(getattr(e, "meta", None) or {}),
        })
    if etype == "branch_summary":
        # 一等公民自定义消息（role=branchSummary）；convert_to_llm 折叠为 user
        return BranchSummaryMessage(
            content=f"[历史分支信息] {getattr(e, 'content', '') or ''}")
    if etype == "compaction":
        # 上下文压缩摘要：一等公民自定义消息（role=compactionSummary）。
        # convert_to_llm 折叠为 user；convert_to_ui 保留 kind 供 UI 特殊渲染
        # 压缩气泡（自定义角色在 UI 边界投影回 user）。
        return CompactionSummaryMessage(content=getattr(e, "content", "") or "")
    return None


def entries_to_agent_messages(entries: list) -> list[AgentMessage]:
    """会话树条目（SessionEntry）→ IR 列表（历史回放 API 数据源）。

    - message 条目：role/content/meta 升格为 IR（兼容映射见 from_dict）
    - branch_summary 条目：BranchSummaryMessage（role=branchSummary，LLM 边界折叠为 user）
    - compaction 条目：CompactionSummaryMessage（role=compactionSummary，历史回放呈现
      压缩气泡；主 LLM 路径走 session_store.summary 通道，勿从此路径重复注入）
    - interrupted user 条目：跳过（未获回答，与 LLM 侧视图一致）
    """
    out: list[AgentMessage] = []
    for e in entries:
        am = _replay_entry(e)
        if am is not None:
            out.append(am)
    return out


def entries_to_ui_messages(entries: list) -> list[dict]:
    """会话树条目 → UI 投影消息列表（历史回放 API 响应体）。

    convert_to_ui 白名单投影 + 每条附 ts=created_at.isoformat()（墙钟时间；
    IR 内 ts 为单调时钟，不适合展示）。
    """
    out: list[dict] = []
    for e in entries:
        am = _replay_entry(e)
        if am is None:
            continue
        ui = convert_to_ui([am])[0]
        created = getattr(e, "created_at", None)
        if created is not None:
            ui["ts"] = created.isoformat()
        out.append(ui)
    return out
