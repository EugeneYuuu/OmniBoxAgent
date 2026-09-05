"""横切关注点订阅者（三期 4.2）。

把散落在主流程（ask 路由 / app 管线）里的横切逻辑收编为事件订阅者：

  TraceBridge            生命周期事件 → trace_event（对齐语义命名）
  MemorySubscriber       stream_event → done 帧可观测注记 + persist_event
                         （时序等价：发帧前持久化，客户端收到 done 时
                          assistant 已落库、压缩已完成）
  ClarifyAuditSubscriber clarify_asked → 澄清计数快照 + 帧上下文字段
                         （_clarify_total 等）+ 审计 trace
  FinalizeMetaSubscriber node_done(finalize) → done.metadata 的 skill
                         可观测字段

行为等价基线（回测断言，见 tests/test_event_subscribers.py）：
  - memory persist 次数/时序与 ask.py 旧内联调用一致（每帧一次、先于 yield）
  - 澄清计数：reserved 占位优先、旧路径兜底 incr、不重复计数
  - skill 字段与 pipeline 旧内联组装逐键一致
  - trace 审计字段名保留旧名（qa.clarify / creative.clarify /
    clarify_phase_qa / clarify_phase_count）

依赖方向：services → agent/core 合法；不 import app。
"""

from __future__ import annotations

import json
import logging
from typing import Any

from omnibox_agent.agent.events import AgentEvent, EventBus
from omnibox_agent.core.trace_recorder import trace_event

log = logging.getLogger(__name__)

# TraceBridge 不转发的事件类型：stream_event（每帧一次，量大且语义由
# memory 订阅者消费）、reasoning_frame（高频节流帧）、clarify_asked
# （审计 trace 由 ClarifyAuditSubscriber 按旧名记录，避免双写）
_TRACE_SKIP = {"stream_event", "reasoning_frame", "clarify_asked"}


class LogSubscriber:
    """生命周期事件 → journal 日志（观测：每次发布即落一条 INFO）。

    事件驱动日志：业务代码只 emit，journal 由此统一落；高频/节流类事件跳过。
    """

    # journal 只记语义事件：node_start/node_done 属结构生命周期且量大（图内每个节点一对），
    # 仍进 trace（TraceBridge）供页面，但不再刷 journal，避免 node_done 刷屏（2026-09-04）
    _SKIP = {"stream_event", "reasoning_frame", "node_start", "node_done"}

    def __call__(self, ev: AgentEvent) -> None:
        if ev.type in self._SKIP:
            return
        try:
            payload = json.dumps(ev.data, ensure_ascii=False, default=str)
        except Exception:
            payload = repr(ev.data)
        log.info("event=%s rid=%s phase=%s %s",
                 ev.type, ev.request_id, ev.phase, payload[:400])


class TraceBridge:
    """生命周期事件 → trace_event 桥（对齐语义命名：turn_start/node_*...）。

    事件名即 trace 事件名；node_done 的 duration_ms 提升为 trace 顶层字段。
    ctx / decision / metadata 等仅供订阅者内部消费的键不进 trace。
    """

    def __call__(self, ev: AgentEvent) -> None:
        if ev.type in _TRACE_SKIP:
            return
        data = {k: v for k, v in ev.data.items()
                if k not in _TRACE_DROP_KEYS}
        duration_ms = data.pop("duration_ms", None)
        message = data.pop("message", None)
        level = data.pop("level", "info") or "info"
        task_id = data.pop("task_id", None)
        trace_event(ev.type, phase=ev.phase, level=level,
                    task_id=task_id, duration_ms=duration_ms,
                    message=message, data=data)


# 不进 trace 的内部消费键（对象引用 / 大体积 dict）
_TRACE_DROP_KEYS = {"ctx", "decision", "metadata", "context_dict", "reserved"}


# ── 记忆持久化订阅者 ────────────────────────────────────────────────────

def _annotate_done_memory(event_line: str, memory_state: dict) -> str:
    """done 帧追加只读可观测字段 metadata.memory（§8；前端不消费时静默忽略）。

    平移自 api/routes/ask.py（展示层职责随记忆持久化一起收编）。
    """
    if not memory_state.get("user_entry_id"):
        return event_line
    try:
        ev = json.loads(event_line)
    except (ValueError, TypeError):
        return event_line
    if ev.get("event") != "done":
        return event_line
    data = ev.setdefault("data", {})
    meta = data.setdefault("metadata", {})
    meta["memory"] = {
        "summary": bool(memory_state.get("summary")),
        "recent_turns": memory_state.get("recent_turns", 0),
        "compacted": bool(memory_state.get("summary")),
        # 长期记忆命中可观测（§19.3 冒烟 1）：注入 profile/记忆片段或 L3 命中任一 → True
        "long_term_hit": bool(
            (memory_state.get("long_term") or {}).get("profile_text")
            or (memory_state.get("long_term") or {}).get("memory_text")
            or (memory_state.get("long_term") or {}).get("l3_hit") or []
        ),
    }
    return json.dumps(ev, ensure_ascii=False) + "\n"


class MemorySubscriber:
    """stream_event → 注记 done 帧 + MemoryManager.persist_event。

    持久化在发帧**之前**完成（publish 在 yield 前 await）；line 注记后
    回写 ev.data["line"]，api 层 yield 的即注记后的帧——与旧内联顺序
    （annotate → persist → yield）逐帧等价。
    """

    def __init__(self, manager: Any, memory_state: dict,
                 request_id: str) -> None:
        self.manager = manager
        self.memory_state = memory_state
        self.request_id = request_id

    async def __call__(self, ev: AgentEvent) -> None:
        line = ev.data.get("line") or ""
        if self.memory_state:
            line = _annotate_done_memory(line, self.memory_state)
        ev.data["line"] = line
        await self.manager.persist_event(
            self.memory_state, line, self.request_id)


# ── 澄清计数/审计订阅者 ─────────────────────────────────────────────────

class ClarifyAuditSubscriber:
    """clarify_asked → 计数快照回写帧上下文 + 审计 trace。

    计数语义（v2 R3/TOCTOU 平移）：
      - 判定时已 try_incr 原子占位（decision._reserved_snapshot）→ 直接用
      - 旧路径（无占位，如 resume 二次澄清部分分支）→ 显式传入 reserved
      - 都没有 → 兜底 incr（保证审计字段不缺失、不重复计数）
    """

    def __init__(self) -> None:
        from omnibox_agent.services.clarify import ClarifySessionCounter
        self._counter = ClarifySessionCounter

    async def __call__(self, ev: AgentEvent) -> None:
        data = ev.data
        decision = data.get("decision")
        phase = data.get("phase") or ev.phase
        if decision is None:
            return
        snap = getattr(decision, "_reserved_snapshot", None) \
            or data.get("reserved") \
            or self._counter.incr(data.get("session_id"), phase=phase)
        total = snap["total"]
        phase_n = snap["phase_counts"].get(phase, 1)

        ctx_dict = data.get("context_dict")
        if ctx_dict is not None:
            ctx_dict["_clarify_total"] = total
            ctx_dict["_clarify_phase"] = phase
            ctx_dict["_clarify_phase_count"] = phase_n

        trace_data = {
            "phase": phase,
            # 判定时点类型（qa→simple，creative→dag）——图内 clarify.asked 直记
            # 已收敛到本订阅者，此处补 type/options_count/recommendedKey 防止信息降级
            "type": "dag" if ev.phase == "creative" else "simple",
            "importance": getattr(decision, "importance", None),
            "question": getattr(decision, "question", None),
            "options_count": len(getattr(decision, "options", None) or []),
            "recommendedKey": getattr(decision, "recommended_key", None),
            "clarify_total": total,
            "clarify_phase_count": phase_n,
        }
        trace_data.update(data.get("trace_extra") or {})
        trace_event(f"{ev.phase}.clarify", phase=ev.phase, data=trace_data)


# ── done.metadata 组装订阅者（skill 元数据 + gate 降级标记） ────────────

def _add_skill_metadata(metadata: dict, skills: Any) -> None:
    """把 SkillResolution 的技能可观测性字段追加进 done.metadata（§5.6）。

    平移自 app/pipeline.py（订阅者化后主流程不再拼装）。
    """
    if skills is None:
        return
    selected = getattr(skills, "selected", None)
    if selected:
        metadata["skills"] = [s.name for s in selected]
        metadata["skill_matched_by"] = getattr(skills, "matched_by", None)
        if getattr(skills, "candidates", None):
            metadata["skill_candidates"] = skills.candidates
        if getattr(skills, "match_score", None) is not None:
            metadata["skill_score"] = skills.match_score
    if getattr(skills, "degraded", False):
        metadata["skill_level1"] = "degraded"
    else:
        metadata["skill_level1"] = "ok"
    if getattr(skills, "resources_injected", None):
        metadata["skill_resources"] = skills.resources_injected


class FinalizeMetaSubscriber:
    """node_done(node="finalize") → done.metadata 追加横切可观测字段。

    data 契约：{"metadata": dict, "ctx": AgentContext}（metadata 可变回写）。
    逐键对齐 pipeline 旧内联组装：
      - skills → _add_skill_metadata
    """

    def __call__(self, ev: AgentEvent) -> None:
        data = ev.data
        if data.get("node") != "finalize":
            return
        metadata = data.get("metadata")
        ctx = data.get("ctx")
        if not isinstance(metadata, dict) or ctx is None:
            return
        artifacts = getattr(ctx, "artifacts", None) or {}
        _add_skill_metadata(metadata, artifacts.get("skills"))


# ── 装配入口（api 层调用） ──────────────────────────────────────────────

def attach_ask_subscribers(
    bus: EventBus,
    *,
    memory_manager: Any = None,
    memory_state: dict | None = None,
    request_id: str = "",
) -> None:
    """为一次 Ask 请求装配全部横切订阅者。

    memory_manager 为 None（记忆整体关闭）时不挂 MemorySubscriber——
    与旧路由 `if memory:` 门控等价。
    """
    bus.subscribe(None, TraceBridge())
    bus.subscribe(None, LogSubscriber())
    bus.subscribe("clarify_asked", ClarifyAuditSubscriber())
    bus.subscribe("node_done", FinalizeMetaSubscriber())
    if memory_manager is not None:
        bus.subscribe("stream_event", MemorySubscriber(
            memory_manager, memory_state or {}, request_id))
