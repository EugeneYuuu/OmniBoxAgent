"""事件总线（三期 4.2）：语义生命周期事件 + 订阅者模型。

trace_event 对齐语义生命周期事件（方案 §4.2）：管线/图/工具层不再各自
散落横切逻辑（记忆持久化、澄清计数、skill 元数据），
统一发布生命周期事件，由订阅者消费。

事件类型（canonical 生命周期集）：
  turn_start / turn_done     一次 Ask 请求的起止（api 层发布）
  node_start / node_done     图节点 / 管线阶段起止（app 层发布；
                             node_done(node="finalize") 携带 done.metadata
                             供 skill 订阅者追加字段）
  tool_start / tool_done     工具执行起止（agent/tool_hooks 发布）
  stream_event               NDJSON 帧下发前（api 层发布；memory 订阅者消费，
                             保证"客户端收到 done 时 assistant 已落库"时序）
  clarify_asked              澄清发起（pipeline 帧组装处发布；计数/审计订阅者消费）
  reasoning_frame            思考帧产出（ReasoningStream.drain 观测 tap；
                             高频，默认不接 trace 桥）

总线契约：
  - 每请求一个实例，经 contextvar 挂载（api 层 set；asyncio 子任务与
    run_blocking 线程池自动穿透，同 trace_recorder）。
  - 无总线时 emit() 静默 no-op（eval / 测试 / 非 ask 路径零影响）。
  - 订阅者隔离：单个订阅者异常只打 warning，不影响其他订阅者与主流程
    （对齐 trace_event 的零侵入红线）。
  - data 字典按引用传递——订阅者可回写（如澄清计数填 _clarify_total、
    finalize 订阅者追加 metadata 字段）；publish await 完成即全部生效，
    与主流程同步有序。

依赖方向：agent → core 合法；本模块不 import services/app（订阅者住在
services/event_subscribers.py，经类型宽松（duck-typing）解耦）。
"""

from __future__ import annotations

import contextvars
import inspect
import logging
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable

log = logging.getLogger(__name__)

# 订阅者签名：同步 handler(ev) 或异步 async handler(ev)
EventHandler = Callable[["AgentEvent"], Any]


@dataclass
class AgentEvent:
    """单个生命周期事件（对齐 TraceEvent 的字段风格）。"""

    type: str                       # turn_start | node_start | ... | 领域扩展
    phase: str = "ask"              # ask | qa | creative | admin ...
    data: dict[str, Any] = field(default_factory=dict)
    request_id: str | None = None
    ts: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict[str, Any]:
        return {
            "type": self.type,
            "phase": self.phase,
            "data": self.data,
            "request_id": self.request_id,
            "ts": self.ts,
        }


class EventBus:
    """请求级事件总线：按事件类型（或通配）分发，订阅者彼此隔离。"""

    def __init__(self) -> None:
        self._handlers: dict[str | None, list[EventHandler]] = {}
        # 订阅者异常统计（可观测；不打断分发）
        self.handler_errors = 0

    def subscribe(self, event_type: str | None, handler: EventHandler) -> None:
        """订阅一种事件类型；event_type=None 为通配（收全部事件）。"""
        self._handlers.setdefault(event_type, []).append(handler)

    async def publish(self, event: AgentEvent) -> None:
        """分发一个事件（按注册序同步逐个执行；单个异常隔离）。

        data 按引用传递：同步/异步订阅者在 publish 返回前全部生效，
        发布方随后读到的即订阅者回写后的状态（澄清计数、metadata
        追加字段都依赖这一时序契约）。
        """
        for handler in [*self._handlers.get(event.type, ()),
                        *self._handlers.get(None, ())]:
            try:
                result = handler(event)
                if inspect.isawaitable(result):
                    await result
            except Exception as e:  # noqa: BLE001 —— 隔离红线：绝不冒泡主流程
                self.handler_errors += 1
                log.warning("event subscriber %r failed on %s: %s",
                            getattr(handler, "__qualname__", handler),
                            event.type, e)

    @property
    def has_subscribers(self) -> bool:
        return bool(self._handlers)


# ── contextvar 挂载（并发穿透契约同 core.trace_recorder） ──────────────

_active_bus: contextvars.ContextVar[EventBus | None] = contextvars.ContextVar(
    "agent_event_bus", default=None
)


def set_event_bus(bus: EventBus | None) -> contextvars.Token:
    """挂载/摘除当前上下文的总线（api 层请求入口调用）。"""
    return _active_bus.set(bus)


def get_event_bus() -> EventBus | None:
    """当前上下文的总线；未挂载返回 None。"""
    return _active_bus.get()


async def emit(
    event_type: str,
    phase: str = "ask",
    request_id: str | None = None,
    **data: Any,
) -> None:
    """发布一个生命周期事件；未挂载总线时静默 no-op（零开销短路）。"""
    bus = _active_bus.get()
    if bus is None:
        return
    await bus.publish(AgentEvent(
        type=event_type, phase=phase, data=data, request_id=request_id))


def current_request_id() -> str:
    """当前活跃追踪的 request_id；无活跃追踪时返回空串（供任意节点事件复用）。"""
    try:
        from omnibox_agent.core.trace_recorder import get_recorder
        rec = get_recorder()
        if rec is not None and getattr(rec, "request_id", None):
            return str(rec.request_id)
    except Exception:
        pass
    return ""


def emit_trace(
    event: str,
    phase: str = "ask",
    level: str = "info",
    *,
    task_id: str | None = None,
    duration_ms: int | None = None,
    message: str | None = None,
    data: dict[str, Any] | None = None,
) -> bool:
    """与 trace_event 同签名的**同步事件发布**适配器（手动 trace 埋点迁移入口）。

    历史 trace_event 均为同步调用（含 run_blocking 线程），故发布也须同步：
    直接对匹配的**同步**订阅者（TraceBridge/LogSubscriber）分发；异步订阅者
    仅订阅特定事件类型，本类业务事件不命中，无需 await。未挂总线时 no-op。
    """
    try:
        bus = _active_bus.get()
        if bus is None:
            return True
        payload = dict(data or {})
        if task_id is not None:
            payload["task_id"] = task_id
        payload["level"] = level
        if duration_ms is not None:
            payload["duration_ms"] = duration_ms
        if message is not None:
            payload["message"] = message
        ev = AgentEvent(type=event, phase=phase, data=payload,
                        request_id=current_request_id())
        for h in [*bus._handlers.get(event, ()),
                  *bus._handlers.get(None, ())]:
            try:
                r = h(ev)
                if inspect.isawaitable(r):
                    # 同步上下文（含 run_blocking 线程）无法 await：本类事件不命中
                    # 异步订阅者（Memory/Clarify/Finalize 只订阅各自类型），跳过即可
                    pass
            except Exception:  # noqa: BLE001 —— 订阅者隔离
                pass
        return True
    except Exception:
        return False
