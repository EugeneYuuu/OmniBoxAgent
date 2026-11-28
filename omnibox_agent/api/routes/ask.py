"""/v1/ask/stream endpoint — streaming Q&A route with LLM-based complexity routing.

记忆系统接线（MEMORY_HARNESS_INTEGRATION_DESIGN.md §4.5，V2.0）：
  - 记忆的初始化/持久化/收尾三钩子已整体平移进 MemoryManager（harness.memory_manager），
    本路由只留调用：setup_request / teardown；持久化经事件总线
    stream_event → MemorySubscriber（三期 4.2 订阅者化，时序等价：发帧前落库）。
  - 请求开始：append_user（status=pending，request_id 幂等）+ 会话上下文重建
    （request_input["session_context"]，三条管线统一消费）+ QU/judge 历史源切换
    + 长期记忆 recall（request_input["long_term"]，管线 suffix 只读此字段）。
  - done 事件：append_assistant + 同步压缩（压缩顺带提取长期记忆候选）；
    clarify 事件：澄清提问上树；客户端中断/异常：mark_interrupted（best-effort）。
  - manager 为 None（两开关 env 全关）时全部跳过——与改造前逐字节等价（回归基线）。
  - done 帧 metadata.memory 只读可观测字段由 MemorySubscriber 注记
    （三期 4.2 随持久化一起收编到 services/event_subscribers.py）。

事件总线（三期 4.2）：请求级 EventBus 在记忆初始化后挂载（contextvar，
管线子任务/线程池自动穿透），turn_start/turn_done/stream_event 在本路由
发布；装配见 services/event_subscribers.attach_ask_subscribers。
"""

import asyncio
import json
import logging
from typing import Any

from fastapi import APIRouter, Query, Request
from starlette.responses import JSONResponse, StreamingResponse

from omnibox_agent.agent.context import AgentContext
from omnibox_agent.agent.orchestration.router import IntentRoute
from omnibox_agent.agent.orchestration.intent_recognizer import (
    _rule_is_greeting,
    build_intent_clarify_event,
    reconstruct_intent_from_clarify_resume,
)
from omnibox_agent.agent.events import (AgentEvent, EventBus, emit, emit_trace, set_event_bus)
from omnibox_agent.models.ask import AskRequest
from omnibox_agent.api.lifecycle import get_harness

log = logging.getLogger(__name__)

router = APIRouter(prefix="/v1", tags=["ask"])


def _resolve_request_id(request: AskRequest, raw_request: Request) -> str:
    """按契约解析 request_id：body.requestId（后端生成透传）→ 请求头 → 自生成。

    §3.1：requestId 由后端 AiController 生成（req_ + 32hex）并经 body 透传；
    Agent 优先使用，缺省（老调用方/直连调试）时自生成并回传。
    """
    from omnibox_agent.core.trace_recorder import normalize_request_id, new_request_id

    raw = request.request_id
    if raw is None:
        raw = raw_request.headers.get("X-Request-Id") or raw_request.headers.get("Request-Id")
    rid = normalize_request_id(raw)
    if rid is None:
        rid = new_request_id()
    return rid


def _finalize(
    response: Any,
    *,
    status: str = "done",
    error_msg: str | None = None,
) -> Any:
    """结束追踪（发 ask.done / ask.error + 落库）并原样返回响应。

    必须在每个 return 分支前调用一次（收尾会清理 contextvars）。
    """
    from omnibox_agent.core.trace_recorder import get_llm_calls, get_recorder, trace_event
    from omnibox_agent.core.trace_store import persist_trace_end

    recorder = get_recorder()
    if recorder is None:
        return response

    # 流结束时清理 cancel registry 登记（防 _active_tasks 字典泄漏）。
    # register_task 在 ask_stream 入口调用，所有 return 分支都经 _finalize，
    # 在这里统一 unregister 保证不泄漏。
    from omnibox_agent.api.routes.task import unregister_task
    unregister_task(recorder.request_id)

    # §5.2 回传契约：响应体携带 request_id
    try:
        if response is not None and hasattr(response, "request_id"):
            response.request_id = recorder.request_id
    except Exception:
        pass

    text = getattr(response, "text", None) or ""
    if status == "error":
        trace_event("ask.error", phase="ask", level="error",
                    message=error_msg or "request failed",
                    data={"status": "error", "answer_length": len(text)})
        persist_trace_end(recorder, status="error", error_msg=error_msg or "request failed")
    else:
        trace_event("ask.done", phase="ask",
                    data={
                        "status": "done",
                        "answer_length": len(text),
                        "llm_calls": get_llm_calls(),
                    })
        persist_trace_end(recorder, status="done")
    return response


# ---- Streaming Ask endpoint ----

@router.post("/ask/stream")
async def ask_stream(request: AskRequest, raw_request: Request):
    """Streaming Ask endpoint: returns NDJSON event stream.

    Same logic as the non-streaming Q&A path but produces a streaming response suitable for
    real-time token-by-token display in the frontend. Returns
    Content-Type: application/x-ndjson with one JSON event per line.
    """
    from omnibox_agent.core.config import get_config
    from omnibox_agent.core.tracing import set_trace_id

    cfg = get_config()
    trace_id = set_trace_id()
    log.info("Ask stream request: userId=%s, query='%s' trace=%s",
             request.user_id, request.query[:50], trace_id)

    # Ask 追踪：解析 request_id（§3.1）并开启请求追踪
    from omnibox_agent.core.trace_recorder import begin_trace, trace_event
    from omnibox_agent.core.trace_store import persist_trace_start, set_complexity, set_route
    request_id = _resolve_request_id(request, raw_request)

    # 注册到 cancel registry（POST /v1/task/cancel 据此判定 registered=True/False）。
    # 首次 ask 与 resume 流共用同一端点，统一注册——
    # 之前 register_task 定义了但从未被调用，导致 cancel API 永远 registered=False，
    # 客户端断开后 Agent 无法收到取消信号，仍跑完 60s+ 的 Creative DAG。
    from omnibox_agent.api.routes.task import register_task
    register_task(request_id)

    recorder = begin_trace(
        request_id=request_id,
        trace_id=trace_id,
        user_code=request.user_id or "",
        session_id=request.session_id,
        query=request.query or "",
    )
    # C 决策：总线注册即挂载（覆盖 ask.received 起的全请求），memory 订阅后补
    _bus = EventBus()
    set_event_bus(_bus)
    from omnibox_agent.services.event_subscribers import LogSubscriber, TraceBridge
    _bus.subscribe(None, TraceBridge())
    _bus.subscribe(None, LogSubscriber())

    emit_trace("ask.received", phase="ask",
               data={
                   "user_code": request.user_id or "",
                   "query": (request.query or "")[:200],
                   "has_history": bool(request.history),
               })
    persist_trace_start(recorder)

    if not request.query or len(request.query.strip()) < cfg.pipeline.min_query_length:
        # Return a single-line NDJSON error stream
        async def _short_query():
            yield json.dumps({"event": "error", "data": {
                "reason": f"问题太短，请至少输入{cfg.pipeline.min_query_length}个字符",
                "code": "short_query",
            }}, ensure_ascii=False) + "\n"
        return _finalize(
            StreamingResponse(
                _short_query(),
                media_type="application/x-ndjson",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            ),
            status="error",
            error_msg="short_query",
        )

    # 澄清启用开关：后端经 X-Clarify-Enabled 请求头透传，body 兜底（灰度开关）
    clarify_header = raw_request.headers.get("X-Clarify-Enabled")
    if clarify_header is not None:
        clarify_enabled = clarify_header.strip().lower() in ("1", "true", "yes", "on")
    else:
        clarify_enabled = bool(request.clarify_enabled) if request.clarify_enabled is not None else True
    # 若 Agent 侧配置关闭，则整体关闭
    if not get_config().clarify.enabled:
        clarify_enabled = False

    # Build request input
    from omnibox_agent.services.response_runtime import (
        build_request_budget,
        resolve_response_mode,
    )
    response_mode = resolve_response_mode(
        request.response_mode, request.resume_context)

    request_input = {
        "query": request.query.strip(),
        "user_id": request.user_id,
        "session_id": request.session_id,
        "favorite_only": request.favorite_only,
        "scope": request.scope,
        "history": request.history or [],
        "clarify_enabled": clarify_enabled,
        "clarify_count": request.clarify_count if request.clarify_count is not None else 0,
        "response_mode": response_mode.value,
    }

    # 把 clarify_session_id 注入下游（Agent 侧计数器以它为 key 维护 Stream 内计数权威）
    # 无论是否为 resume，都透传（首次请求也可能在之后被分配 session，由后端在 clarify 帧
    # 返回后回填，因此首发时为 None 属正常；None 不会被缓存计数）。
    request_input["clarify_session_id"] = request.clarify_session_id

    # 阶段三 · 意图识别澄清计数：与路由后澄清（ClarifySessionCounter，pipeline.py 内
    # `not resume_context` 时 reset）保持同源语义——新提问（无 resume_context）重置该
    # 链路计数，避免后端复用同一 clarify_session_id 时上一个提问的澄清跨问题累计、误触
    # §6.3 降级上限。resume（带 resume_context）不重置，保证单次澄清链路内计数连续。
    if not request.resume_context:
        from omnibox_agent.services.clarify import intent_clarify_counter
        intent_clarify_counter.reset(request.clarify_session_id)

    # resume（澄清恢复）：透传后端缓存的上下文快照与用户回答元信息
    if request.clarify_session_id:
        resume_context = request.resume_context or {}
        request_input["resume_context"] = resume_context
        request_input["answer_type"] = request.answer_type
        request_input["answer_key"] = request.answer_key
        request_input["answer_text"] = request.answer_text or request.query
        request_input["original_query"] = resume_context.get("original_query", "")

    harness = get_harness()
    ask_agent = harness.get("ask")
    if ask_agent is None:
        async def _no_agent():
            yield json.dumps({"event": "error", "data": {
                "reason": "Ask agent not available",
                "code": "agent_unavailable",
            }}, ensure_ascii=False) + "\n"
        return _finalize(
            StreamingResponse(
                _no_agent(),
                media_type="application/x-ndjson",
                headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
            ),
            status="error",
            error_msg="agent_unavailable",
        )

    # SKILL：显式注入 SkillManager（来自 harness，§5.4），供 skill 节点消费
    skill_manager = getattr(harness, "skill_manager", None)

    # MEMORY：消费 MemoryManager（§4.5）。None → 记忆整体关闭（两开关 env 全关），天然降级
    memory = getattr(harness, "memory_manager", None)

    ctx = AgentContext(
        input=request_input,
        session_id=request.session_id,
        trace_id=trace_id,
    )
    ctx.artifacts["response_budget"] = build_request_budget(response_mode, cfg)
    ctx.metrics["response_mode"] = response_mode.value
    emit_trace("ask.response_mode", phase="ask", data={
        "mode": response_mode.value,
        "resumed": bool(request.resume_context),
    })

    # 记忆初始化 / 事件总线装配 / 会话指代判定 / 复杂度判定 / 路由决策
    # （原串行执行于返回 StreamingResponse 之前）整体移入 event_generator：
    # 首帧前 2 次完整 LLM 往返（judge + classify）+ 1 次向量 recall 的静默
    # 是"迟迟看不到思考过程"的根因；现在先发 meta+thinking 首帧，再并行判定。
    creative_cfg = cfg.creative

    async def event_generator():
        """Generate NDJSON events based on complexity route.

        首帧 meta + thinking 立即下发（§5.2 回传契约）；路由判定（记忆初始化 /
        会话指代 judge / 复杂度 classify）在首帧后并行执行，总时延 = max(三路)
        而非 sum——simple 与 complex（DAG）两条路线共用本段。流式结束统一
        收尾追踪。客户端断开支持：每轮事件前检查 is_disconnected，断开即向
        pipeline 注入 asyncio.CancelledError 级联取消（可中断挂起的 httpx/LLM
        调用与并行子任务），并停止后续生成，避免空耗 LLM 调用。
        """
        final_status = "done"
        final_error = None
        # 早断开（setup 完成前）时 finally 仍可安全 teardown
        memory_state: dict = {}
        # 路由判定并行任务：早断开 / 纯回顾丢弃结果时由 finally 统一收尾，
        # 防孤儿任务继续空耗 LLM 调用
        mem_task: asyncio.Task | None = None
        intent_task: asyncio.Task | None = None
        greeting_task: asyncio.Task | None = None
        try:
            # §5.2: 首帧 meta 立即回传 request_id + clarifySupported。
            # route 字段不再携带（路由判定已后移至下方并行段；小程序与后端
            # 转发层均只消费 requestId/clarifySupported，已核实无依赖）。
            yield json.dumps({"event": "meta", "data": {
                "requestId": request_id,
                "clarifySupported": clarify_enabled,
                "responseMode": response_mode.value,
            }}, ensure_ascii=False) + "\n"
            # 首批 thinking：客户端立即看到思考反馈（豆包式，thinking.message
            # 由小程序直接展示）；后续管线 thinking(parsing) 等帧会接管文案。
            yield json.dumps({"event": "thinking", "data": {
                "phase": "routing",
                "message": "正在理解你的问题",
            }}, ensure_ascii=False) + "\n"

            # ── L1 寒暄快筛（阶段一 · 统一意图识别器，§1.5）──
            # 纯寒暄由 L1 规则命中即终局：不检索、不初始化记忆、识别不调 LLM，
            # 接取消逻辑（ensure_future + finally 取消），直接下发 greeting 事件。
            # ⚠️ 应答仍调一次 generate_greeting（轻量生成寒暄语+建议，失败回退
            # _DEFAULT_GREETING 默认模板）——寒暄是识别零 LLM，不是全链路零 LLM。
            # 记忆初始化（mem_task）在其后才启动，避免空跑 + finally 误 teardown（§12.4 #4）。
            _is_greeting = (
                not request.clarify_session_id
                and _rule_is_greeting(request.query.strip() if request.query else "")
            )
            if _is_greeting:
                from omnibox_agent.agent.orchestration.intent_recognizer import (
                    generate_greeting, _DEFAULT_GREETING,
                )
                greeting_task = asyncio.ensure_future(
                    generate_greeting(request.query.strip()))
                try:
                    _g = await greeting_task
                except Exception as e:
                    log.warning("Greeting generation failed: %r, default", e)
                    _g = dict(_DEFAULT_GREETING)
                greeting_task = None  # 已完成，finally 不再 cancel
                yield json.dumps({"event": "greeting", "data": {
                    "text": _g.get("greeting", ""),
                    "suggestions": _g.get("suggestions", []),
                }}, ensure_ascii=False) + "\n"
                # done event: let the client finalize and clear the thinking state.
                # greeting has no token stream, so without done the miniprogram
                # stays stuck on the "understanding your question" indicator.
                yield json.dumps({"event": "done", "data": {
                    "text": _g.get("greeting", ""),
                    "sessionId": request.session_id,
                }}, ensure_ascii=False) + "\n"
                set_route(recorder, "greeting")
                # greeting 不检索、不依赖记忆：直接收尾（finally 负责 teardown/finalize）
                return

            # ---- 路由判定并行段（统一意图识别器 L1 + L3 ∥ 记忆初始化）----
            # 阶段一：删除 judge_task / classify_task 两路并行用户-key LLM 调用，
            # 改为单次「统一意图识别器」调用（L1 跑 _rule_parse 基线 + L3 合并
            # judge/classify/QU 一次输出 UnifiedIntentResult，§12.3 阶段一）。
            # 与记忆初始化并行，总时延 = max(识别器, 记忆) 而非 sum。
            async def _setup_memory():
                return (await memory.setup_request(request_input, request_id)
                        if memory else {})

            async def _recognize():
                from omnibox_agent.agent.orchestration.intent_recognizer import recognize_intent
                return await recognize_intent(
                    request.query.strip() if request.query else "",
                    request_input.get("history") or [],
                )

            mem_task = asyncio.ensure_future(_setup_memory())
            # resume（澄清恢复）跳过统一识别器（§6.5：resume 恒优先，识别器纯浪费）
            if not request.clarify_session_id:
                intent_task = asyncio.ensure_future(_recognize())

            # 记忆系统初始化（best-effort）：append_user + session_context + QU
            # 历史源切换 + 长期记忆 recall（MemoryManager.setup_request，§4.5）。
            memory_state = await mem_task

            # 三期 4.2 事件总线：请求级实例 + 横切订阅者装配（trace 桥 / 记忆
            # 持久化 / 澄清审计 / finalize 元数据 / gate 标记）。contextvar
            # 挂载后管线子任务（ensure_future）与线程池（run_blocking）自动穿透。
            from omnibox_agent.services.event_subscribers import (
                ClarifyAuditSubscriber, FinalizeMetaSubscriber, MemorySubscriber)
            _bus.subscribe("clarify_asked", ClarifyAuditSubscriber())
            _bus.subscribe("node_done", FinalizeMetaSubscriber())
            if memory is not None:
                _bus.subscribe("stream_event", MemorySubscriber(
                    memory, memory_state or {}, request_id))
            await emit("turn_start", phase="ask", request_id=request_id,
                       user_code=request.user_id or "",
                       query=(request.query or "")[:200],
                       has_history=bool(request.history))

            # ── resume 分支 ──
            # 1) 意图识别澄清恢复（阶段三 · §6.5）：后端回传的 resume_context 带
            #    intent_clarify 标记 → 跳过 L1/L2/L3，直接还原 _unified_intent
            #    （cached_route + slots / 候选点选 / B2 重述），随后按正常路线分发
            #    （带完整检索，与首次请求同构）。
            # 2) 路由后澄清恢复（现状）：走 stream_resume_pipeline，路由无关。
            rc = request.resume_context or {}
            is_intent_clarify_resume = bool(request.clarify_session_id) and bool(rc.get("intent_clarify"))

            if is_intent_clarify_resume:
                log.info("Unified intent restored from intent-clarify resume")
                intent = await reconstruct_intent_from_clarify_resume(
                    rc, request_input, request_input.get("history") or [])
                # 还原结果直接应用（与 fresh 路径同构），下游管线零改动
                request_input["_unified_intent"] = intent
                ctx.artifacts["_unified_intent"] = intent
                request_input["_conv_referential"] = intent.needs_resolution
                request_input["_conv_need_retrieval"] = intent.needs_retrieval
                if intent.resolved_query:
                    request_input["_conv_resolved_query"] = intent.resolved_query
                ctx.artifacts["complexity"] = {
                    "type": "complex" if intent.route == IntentRoute.DAG else "simple",
                    "source": "intent_clarify_resume",
                }
                set_complexity(recorder,
                               "complex" if intent.route == IntentRoute.DAG else "simple")
            elif request.clarify_session_id:
                log.info("Unified intent skipped (route-post resume request)")
                intent = None
            else:
                intent = await intent_task
                # 把统一结果透传给下游：ParseStep 直接消费 slots（跳过 parse_query），
                # 并回填三个兼容键（_conv_referential / _conv_need_retrieval /
                # _conv_resolved_query），下游管线零改动（§12.2 #3）。
                request_input["_unified_intent"] = intent
                ctx.artifacts["_unified_intent"] = intent
                request_input["_conv_referential"] = intent.needs_resolution
                request_input["_conv_need_retrieval"] = intent.needs_retrieval
                if intent.resolved_query:
                    request_input["_conv_resolved_query"] = intent.resolved_query
                # 观测兼容：保留 complexity 键 + trace（下游观测层可能读取，§12.4 #3）
                ctx.artifacts["complexity"] = {
                    "type": "complex" if intent.route == IntentRoute.DAG else "simple",
                    "source": "unified",
                }
                log.info(
                    "Unified intent: route=%s conf=%.2f needs_retrieval=%s "
                    "task_complexity=%s needs_resolution=%s",
                    intent.route.value, intent.confidence, intent.needs_retrieval,
                    intent.task_complexity, intent.needs_resolution,
                )

                set_complexity(recorder,
                               "complex" if intent.route == IntentRoute.DAG else "simple")

            # ── 阶段三：意图识别澄清发帧（fresh 与 intent-clarify-resume 共用）──
            # 仅当 intent 已确定（非路由后 resume）且 L3 低置信给出澄清信号时触发。
            # 计数达上限（IntentClarifyCounter 总上限 2，§6.3）→ 降级为带澄清的
            # 尽力回答（沿用已抽 route+slots 直接路由，不再澄清）。
            if (intent is not None and intent.needs_clarify
                    and clarify_enabled and cfg.intent_router.clarify_enabled):
                from omnibox_agent.services.clarify import intent_clarify_counter
                session_id = request.clarify_session_id
                reserved = intent_clarify_counter.try_incr(session_id)
                if reserved is None:
                    log.info("Intent clarify cap reached (session=%s), degrade to best-effort",
                             session_id)
                    intent.needs_clarify = False
                else:
                    event_data = build_intent_clarify_event(intent, request.query.strip())
                    emit_trace("ask.intent_clarify", phase="ask", data={
                        "clarify_type": intent.clarify_type,
                        "route": intent.route.value,
                        "confidence": intent.confidence,
                        "clarify_total": reserved["total"],
                    })
                    yield json.dumps({"event": "clarify", "data": event_data},
                                    ensure_ascii=False) + "\n"
                    set_route(recorder, "clarify")
                    return

            # --- Route（统一枚举直接分发）---
            # 防御：route=conversation 但 needs_retrieval=True（L3 误标）时，
            # 按复杂度回退到 ask/dag，避免纯回顾管线漏检索（§2.2 状态机）。
            if intent is None:
                route = "resume"
            elif intent.route == IntentRoute.CONVERSATION and intent.needs_retrieval:
                route = "dag" if intent.task_complexity == "multi" else "ask"
            else:
                route = intent.route.value
            log.info("Route decision (stream): %s", route)
            set_route(recorder, route)

            # ── 统一鉴权（方案 A）：路由层解析一次 account_ids，注入 ctx.input ──
            # 下游 QA GuardStep / creative_solver / conversation
            # 检索统一直读 ctx.input["account_ids"]，不再各自查库。除 greeting 外
            # 所有路线都可能触发检索（ask/dag 必检索、conversation 条件检索、
            # resume 的 dag-resume 会重跑 DAG），故统一在此解析一次。失败语义仍由
            # 各管线自决：QA 无账号 critical 中止，DAG/conversation 软降级。
            # guard_checked 为审计事件，经 TraceBridge 桥接进 trace（结果可观测）。
            if route != "greeting":
                from omnibox_agent.services.retrieval_store import get_account_ids as _get_account_ids
                from omnibox_agent.agent.loop import run_blocking as _run_blocking
                try:
                    _account_ids = await _run_blocking(_get_account_ids, request.user_id or "")
                except Exception as e:  # noqa: BLE001 —— 账号解析 best-effort，失败降级为空
                    log.warning("Route-level account resolution failed: %r, degrade to empty", e)
                    _account_ids = []
                ctx.input["account_ids"] = _account_ids
                await emit("guard_checked", phase="ask", request_id=request_id,
                           route=route, has_accounts=bool(_account_ids),
                           account_count=len(_account_ids))

            # ── 分发（§1.1 下游接线，零改动）──
            if intent is None:
                from omnibox_agent.app.pipeline import stream_resume_pipeline
                source = stream_resume_pipeline(ctx, request_input, skill_manager=skill_manager)
            elif route == "greeting":
                # L3 也可能判 greeting（L1 未命中的寒暄）→ 此处补跑 greeting 分支。
                # 记忆已初始化，finally 负责 teardown，无副作用。
                from omnibox_agent.agent.orchestration.intent_recognizer import (
                    generate_greeting as _gen_greeting, _DEFAULT_GREETING as _DEF_GREETING,
                )
                greeting_task = asyncio.ensure_future(
                    _gen_greeting(request.query.strip()))
                try:
                    _g = await greeting_task
                except Exception as e:
                    log.warning("Greeting generation (L3 route) failed: %r, default", e)
                    _g = dict(_DEF_GREETING)
                greeting_task = None
                yield json.dumps({"event": "greeting", "data": {
                    "text": _g.get("greeting", ""),
                    "suggestions": _g.get("suggestions", []),
                }}, ensure_ascii=False) + "\n"
                # done event: let the client finalize and clear the thinking state.
                # greeting has no token stream, so without done the miniprogram
                # stays stuck on the "understanding your question" indicator.
                yield json.dumps({"event": "done", "data": {
                    "text": _g.get("greeting", ""),
                    "sessionId": request.session_id,
                }}, ensure_ascii=False) + "\n"
                return
            elif route == "conversation":
                # 纯回顾会话指代（不检索）→ 会话记忆单步管线
                from omnibox_agent.app.pipeline import stream_conversation_pipeline
                source = stream_conversation_pipeline(ctx, request_input, skill_manager=skill_manager)
            elif route == "dag" and creative_cfg.mode != "off":
                from omnibox_agent.app.pipeline import stream_creative_pipeline
                source = stream_creative_pipeline(ctx, request_input, skill_manager=skill_manager)
            else:
                from omnibox_agent.app.pipeline import stream_qa_pipeline
                source = stream_qa_pipeline(ctx, request_input, skill_manager=skill_manager)

            async for event_line in source:
                if await raw_request.is_disconnected():
                    # 客户端已断开：级联取消 pipeline（httpx 等 await 点可被
                    # CancelledError 中断），随后结束本流
                    try:
                        await source.athrow(asyncio.CancelledError())
                    except (asyncio.CancelledError, GeneratorExit, StopAsyncIteration):
                        pass
                    raise asyncio.CancelledError()
                # 双层消息 §5b：思考全文桥接——管线在 done 组装前写入
                # ctx.artifacts["answer_reasoning"]（四条流式管线统一），
                # 此处随帧引用同步到 memory_state，供 persist_event 上树
                # （entry.meta.reasoning，历史回放折叠数据源）。done 帧到达
                # MemorySubscriber 时 act 阶段已完成，时序安全。
                memory_state["reasoning"] = ctx.artifacts.get("answer_reasoning")
                # 三期 4.2：发帧前经总线发布 stream_event——MemorySubscriber
                # 注记 done 帧可观测字段 + persist_event（含同步压缩 + 长期
                # 记忆提取）。时序与旧内联一致（§4.2 同步语义）：客户端收到
                # done 时 assistant 已落库、压缩已完成，树处于一致状态。
                sev = AgentEvent(type="stream_event", phase="ask",
                                 data={"line": event_line}, request_id=request_id)
                await _bus.publish(sev)
                yield sev.data["line"]

        except asyncio.CancelledError:
            # 客户端断开 → 标记中断（仅用于追踪；连接已断，不再发送事件）
            final_status = "error"
            final_error = "client_disconnected"
            raise
        except GeneratorExit:
            final_status = "error"
            final_error = "client_disconnected"
            return
        except Exception as e:
            log.exception("Stream pipeline unexpected error")
            final_status = "error"
            final_error = "stream_error"
            yield json.dumps({"event": "error", "data": {
                "reason": "处理失败，请稍后重试",
                "code": "internal_error",
            }}, ensure_ascii=False) + "\n"

        finally:
            # 路由判定并行任务收尾：早断开 / 纯回顾丢弃结果时取消未完成任务
            # （中止挂起的 LLM 调用，防孤儿任务空耗 token），并消费已完成
            # 任务的异常（防 "exception was never retrieved" 告警）。
            # 正常路径三任务均已 await 过，此处为幂等 no-op。
            for _t in (mem_task, intent_task, greeting_task):
                if _t is None:
                    continue
                if not _t.done():
                    _t.cancel()
                elif not _t.cancelled():
                    try:
                        _t.exception()
                    except Exception:
                        pass
            # 三期 4.2：turn 生命周期收尾（TraceBridge 同步记录，先于记忆
            # teardown / 追踪 finalize；断开路径下 emit 无挂起点，不与
            # GeneratorExit 语义冲突）
            try:
                await emit("turn_done", phase="ask", request_id=request_id,
                           status=final_status, error=final_error)
            except Exception:  # noqa: BLE001 —— 生命周期收尾绝不影响主流程
                pass
            # 记忆收尾：未完成（中断/异常）的 user 节点标记 interrupted（§4.6；§4.5 manager）
            if memory:
                await memory.teardown(memory_state)
            # Ask 追踪：流式请求结束并落库
            if final_status == "error":
                _finalize(None, status="error", error_msg=final_error)
            else:
                _finalize(None, status="done")

    return StreamingResponse(
        event_generator(),
        media_type="application/x-ndjson",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )


@router.delete("/session/{session_id}")
async def delete_session(session_id: str, user_id: str = Query(..., alias="userId")):
    """级联删除会话树（归属校验，§3.4）+ 长期记忆降权钩子（§15）。

    供后端 OmniHub_server 在删除 ask_session 时联动调用：
      DELETE /v1/session/{sessionId}?userId={user_code}
    best-effort：表不存在/无权限等仅返回 ok=false，不影响主流程。
    """
    from omnibox_agent.services import session_store

    if not session_id or not user_id:
        return JSONResponse(status_code=400, content={"ok": False, "reason": "missing sessionId/userId"})
    try:
        ok = await session_store.delete_session_tree(session_id, user_id)
    except Exception as e:
        log.warning("delete_session failed (best-effort): %s", e)
        return JSONResponse(status_code=500, content={"ok": False, "reason": "delete failed"})

    # 长期记忆降权钩子（§15）：源自该会话的情景记忆**降权**而非删除
    # （偏好可能已独立成立，不因会话删除而失忆）。不改写 delete_session_tree
    # 本体（保持存储层边界）；按 meta.source_session_id 匹配，MySQL/Chroma 双写。
    try:
        from omnibox_agent.services import long_term_store
        n = await asyncio.to_thread(
            long_term_store.downgrade_by_session_sync, session_id, user_id)
        if n:
            log.info("LT downgrade by session %s: %s memories", session_id, n)
    except Exception as e:
        log.warning("LT downgrade_by_session failed (best-effort): %s", e)

    return {"ok": bool(ok)}


@router.get("/session/{session_id}/messages")
async def get_session_messages(session_id: str, user_id: str = Query(..., alias="userId")):
    """历史回放：会话树 → 双层消息 IR → convert_to_ui 投影（UI 边界转换）。

    供前端会话恢复/多端同步拉取服务端权威历史（富消息渲染）：
      GET /v1/session/{sessionId}/messages?userId={user_code}
    - clarify 气泡：meta.options / recommendedKey / importance（气泡选项回放）
    - assistant 回答：meta.contentIds（引用角标）/ meta.reasoning（思考折叠）
    - ts 为树条目 created_at（墙钟时间）

    归属校验经 user_id-scoped 查询（与 DELETE /session 同模式）：外部用户 /
    无会话 / 记忆表未就绪 → 200 + 空 messages（不泄露会话存在性，树读取
    best-effort 失败同样降级为空）。
    """
    from omnibox_agent.services import session_store
    from omnibox_agent.services.message_pipeline import entries_to_ui_messages

    if not session_id or not user_id:
        return JSONResponse(status_code=400, content={"ok": False, "reason": "missing sessionId/userId"})
    try:
        entries = await asyncio.to_thread(
            session_store.get_path_entries_sync, session_id, user_id)
        messages = entries_to_ui_messages(entries)
    except Exception as e:
        log.warning("get_session_messages failed (best-effort): %s", e)
        return JSONResponse(status_code=500, content={"ok": False, "reason": "read failed"})
    return {"sessionId": session_id, "messages": messages}
