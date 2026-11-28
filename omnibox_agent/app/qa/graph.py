"""LangGraph QA subgraph: 流式 QA 编排（Parse→Retrieve→Skill→Reason→Act→Build）.

节点经 progress_cb/references_cb/token_cb 实时产出 NDJSON 事件，
clarify/error/done 事件在 stream_qa_pipeline handler 组装。

Design notes (see docs/omnibox-agent-langchain-langgraph-migration.md §4):
  - GraphState 是 TypedDict，包装 mutable AgentContext + 流式回调。
  - 非 critical 降级在节点内 try/except 处理，LangGraph 只管状态流转。
  - Critical abort（guard 前置无账号 → PipelineAborted）由 run_qa_graph 捕获写入 error。
  - 无 checkpoint saver：澄清用 ClarifySignal 中断，State 不需序列化。
"""

from __future__ import annotations

import asyncio
import logging
import time
from typing import Any, TypedDict

from langgraph.graph import END, StateGraph

from omnibox_agent.app.qa.steps import (
    ParseStep,
    ReasonStep,
    RetrieveStep,
)
from omnibox_agent.agent.context import AgentContext, RetrievalOutput
from omnibox_agent.agent.events import emit as emit_event
from omnibox_agent.agent.events import emit_trace
from omnibox_agent.agent.loop import ExecutorBusyError, PipelineAborted
from omnibox_agent.core.config import Config, get_config
from omnibox_agent.core.llm_failure import classify_llm_failure
import json

from omnibox_agent.services.clarify import (
    ClarifyDecision,
    ClarifySessionCounter,
    ClarifySignal,
    _normalize_options,
    _should_skip_judge,
    build_clarify_context,
)
from omnibox_agent.services.llm_service import stream_chat, stream_chat_with_tools
from omnibox_agent.services.quality_gate import is_pure_enumeration
from omnibox_agent.agent.orchestration.intent_recognizer import (
    append_suggestions_instruction,
)
from omnibox_agent.services.agent_reach_tools import (
    _TOOL_MARKUP_MAX_LEN,
    agent_reach_configured,
    agent_reach_tool_defs,
    ensure_agent_reach_budget,
    first_tool_markup_pos,
    pre_validate_agent_reach_tool,
    run_agent_reach_tool,
)

log = logging.getLogger(__name__)

# 行分隔符常量（避免源码中出现字面量换行转义）
NL = chr(10)


class GraphState(TypedDict):
    """LangGraph state: 整个 AgentContext + 流式回调作为字段传递。"""
    ctx: AgentContext
    request_input: dict
    progress_cb: Any | None         # async (phase, message) -> None
    token_cb: Any | None            # async (token) -> None
    clarify_cb: Any | None          # async (decision) -> None，内部 raise ClarifySignal
    references_cb: Any | None       # async (retrieval) -> None
    skill_manager: Any | None       # SkillManager | None（显式注入，§5.4）
    reasoning_cb: Any | None        # 二期 3.6：async (delta) -> None（QA 主回答思考流）


# ── Node wrappers (reuse existing step implementations) ─────────────────

async def _run_step(ctx: AgentContext, step: Any, name: str) -> None:
    """在节点内执行一个 step，并保留原 AgentLoop 的降级/计时/追踪语义。

    节点直接调用 Step.execute 会绕开 AgentLoop.run，因此把原来写在
    AgentLoop.run 里的非 critical 降级、`{step.name}_ms` 指标和
    `qa.step.start/done` 事件下沉到节点内（方案 §4.8）。

    降级语义（与 AgentLoop.run 一致）：
      - critical 步骤失败 → 抛 PipelineAborted（中止整图，run_qa_graph 捕获）
      - 非 critical 步骤失败 → 记 ctx.errors，继续下一节点
    """
    start = time.monotonic()
    ok = False
    # 三期 4.2：步骤起止经总线发布语义生命周期事件（qa.step.* → node_*，
    # TraceBridge 对齐记录；无总线时静默 no-op，eval/测试零影响）
    await emit_event("node_start", phase="qa", node=name,
                     critical=getattr(step, "critical", False))
    try:
        await step.execute(ctx)
        ok = True
    except PipelineAborted:
        # critical 中止（如 guard 无账号）→ 向上传播，由 run_qa_graph 映射
        raise
    except ExecutorBusyError:
        if getattr(step, "critical", False):
            raise PipelineAborted("Service busy, please retry later", code="busy") from None
        log.warning("Executor busy at step %s", name)
        ctx.errors.append(f"{name}: executor busy")
    except Exception as e:
        if getattr(step, "critical", False):
            raise PipelineAborted(f"Critical step '{name}' failed: {e}", code="error") from e
        log.exception("Step %s failed (degraded): %s", name, e)
        ctx.errors.append(f"{name}: {e}")
    finally:
        ms = int((time.monotonic() - start) * 1000)
        ctx.metrics[f"{name}_ms"] = ms
        await emit_event("node_done", phase="qa", node=name,
                         ok=ok, duration_ms=ms)


async def _progress(state: GraphState, phase: str, message: str) -> None:
    """节点间阶段进度（thinking 事件），经 progress_cb 入队（方案 §4.6）。"""
    cb = state.get("progress_cb")
    if cb is not None:
        await cb(phase, message)


async def parse_node(state: GraphState) -> GraphState:
    await _progress(state, "parsing", "正在理解问题...")
    await _run_step(state["ctx"], ParseStep(), "ParseStep")
    return state


async def retrieve_node(state: GraphState) -> GraphState:
    await _progress(state, "retrieving", "正在检索你的收藏内容...")
    await _run_step(state["ctx"], RetrieveStep(config=get_config()), "RetrieveStep")
    # 保留 filtering 进度事件，维持前端"检索→筛选→回答"的连贯进度反馈。
    await _progress(state, "filtering", "正在筛选相关内容...")
    ref_cb = state.get("references_cb")
    if ref_cb is not None:
        await ref_cb(state["ctx"].artifacts.get("retrieval"))
    return state


async def skill_node(state: GraphState) -> GraphState:
    """SKILL 渐进式匹配（非 critical）。匹配 query 取 perception.resolved_query。"""
    from omnibox_agent.app.skill.graph import skill_node as _skill_node

    ctx = state["ctx"]
    perception = ctx.artifacts.get("perception")
    query = (getattr(perception, "resolved_query", "") or "") or state["request_input"].get("query", "")
    await _skill_node(ctx, query, state.get("skill_manager"), _progress_cb_for(state))
    return state


def _progress_cb_for(state: GraphState):
    cb = state.get("progress_cb")
    if cb is None:
        return None

    async def wrapper(phase, message):
        await cb(phase, message)
    return wrapper


async def reason_node(state: GraphState) -> GraphState:
    await _progress(state, "reasoning", "正在构建回答策略...")
    await _run_step(state["ctx"], ReasonStep(), "ReasonStep")
    # 流式：检索后主路径澄清判定（§4.2 晚·检索后）
    # 澄清判定已合并进 act_node 的生成 LLM（见 _inline_clarify_stream），
    # 这里跳过独立的 judge_need_clarification，省掉一轮 ~25s 用户模型调用。
    # 纯列举/计数类（no_thinking）由 act_node 的 _should_skip_judge 兜底跳过。
    return state


def resolve_qa_execution_mode(ctx: AgentContext, request_input: dict, cfg: Config) -> bool:
    """Act 行为判定（纯函数，不依赖检索结果）：是否走合并澄清内联生成。

    返回 True = 内联澄清生成（生成模型顺带判定澄清）；
    False = 普通流式生成（澄清无意义/已达上限/会话指代查询）。
    只决定 Act 的生成方式，不是检索循环入口（循环在 RetrieveStep 内）。
    """
    per = ctx.artifacts.get("perception")
    query = request_input.get("query", "")
    no_thinking = bool(is_pure_enumeration(per, query))
    if not (cfg.clarify.enabled and not no_thinking):
        return False
    if request_input.get("_conv_referential"):
        return False
    snap = ClarifySessionCounter.get_state(request_input.get("clarify_session_id"))
    skip = _should_skip_judge(
        query, per, "qa", snap["total"], snap["phase_counts"].get("qa", 0),
        cfg.clarify.effective_max_total(), cfg.clarify.max_per_phase_qa)
    return skip is None


async def act_node(state: GraphState) -> GraphState:
    """Act 节点：全流式，经 token_cb 逐 token 输出；无 token_cb 时 no-op（eval 不消费）。"""
    await _progress(state, "generating", "正在组织回答...")
    ctx = state["ctx"]

    if state.get("token_cb") is None:
        # 无 token_cb（如 eval 场景）不生成——done 事件由 handler 组装。
        return state

    query = state["request_input"].get("query", "")
    reasoning = ctx.artifacts.get("reasoning")
    messages = list(reasoning.messages) if reasoning and reasoning.messages \
        else [{"role": "user", "content": query}]

    # 作答一律关思考（与 conversation/resume 路径语义一致）：ActStep 是对已
    # 检索素材的忠实组装而非推理任务，思考期实测 15~27s 是作答慢的主因，
    # 且推理增益集中在跨文档比对/聚合类——这类由 Creative DAG 承接。
    # 跨文档推理确需思考时，走 creative synthesize（保留 thinking）。
    no_thinking = True

    cfg = get_config()
    should_inline = resolve_qa_execution_mode(ctx, state["request_input"], cfg)

    await emit_event("node_start", phase="qa", node="ActStep")
    try:
        if should_inline:
            # 合并澄清：生成模型顺带判定澄清，命中则中断为 clarify 帧，否则流式回答。
            # Agent-Reach 已配置时，澄清判定并入工具循环第一轮（发出 tool_calls
            # 即视为无需澄清）——两者串行衔接，不再互斥。
            if agent_reach_configured(cfg):
                await _act_agent_reach_loop(
                    state, messages, no_thinking, clarify_inline=True)
            else:
                async for token in _inline_clarify_stream(
                    state, append_suggestions_instruction(messages), no_thinking
                ):
                    await state["token_cb"](token)
            await emit_event("node_done", phase="qa", node="ActStep", ok=True)
            return state

        # Agent-Reach 工具循环（仅当已配置 mode+凭据；方案 §2.7）。
        if agent_reach_configured(cfg):
            await _act_agent_reach_loop(state, messages, no_thinking)
            await emit_event("node_done", phase="qa", node="ActStep", ok=True)
            return state

        # 原路径：直接生成。补充检索已由 RetrieveStep 的有界检索循环完成。
        # 思考已统一关闭（no_thinking=True），reasoning_cb 保留通道、现零帧。
        async for token in stream_chat(
            append_suggestions_instruction(messages),
            temperature=0.7,
            max_tokens=4096,
            no_thinking=no_thinking,
            reasoning_cb=state.get("reasoning_cb"),
        ):
            await state["token_cb"](token)
        await emit_event("node_done", phase="qa", node="ActStep", ok=True)
    except ClarifySignal:
        # 合并澄清路径中断：上抛给 stream_qa_pipeline handler 转 clarify 帧
        raise
    except Exception as e:
        # 分类留证：上层只能看到 llm_stream_error 布尔位，真实原因（402 余额
        # / 401 鉴权 / 410 端点下线）必须就地抓取——生产事故里曾因此只能
        # 靠手工复现才发现是账户欠费。
        failure = classify_llm_failure(e, provider=cfg.default_llm.base_url)
        log.error("Stream pipeline LLM streaming failed [%s]: %s",
                  failure.code, failure.detail or e)
        ctx.flags["llm_stream_error"] = True
        ctx.flags["llm_stream_error_info"] = failure.to_flags()
        emit_trace("llm.failed", phase="qa", level="error",
                   message="ActStep LLM 流式生成失败",
                   data={"code": failure.code, "detail": failure.detail})
        await emit_event("node_done", phase="qa", node="ActStep",
                         ok=False, level="error")
    return state


# ── Agent-Reach 工具循环（方案 §2.7；仅已配置 mode+凭据时启用） ─────────

def _safe_json_loads(raw: str) -> dict | None:
    """工具 arguments 安全解析：失败/非对象 → None（预校验转错误 tool message）。"""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


def _strip_tool_round_messages(messages: list[dict]) -> list[dict]:
    """剥离工具轮消息（带 tool_calls 的 assistant 与 role=tool），保其余消息。"""
    out = []
    for m in messages:
        if m.get("role") == "tool":
            continue
        if m.get("role") == "assistant" and m.get("tool_calls"):
            continue
        out.append(m)
    return out


async def _act_agent_reach_loop(state: GraphState, messages: list[dict],
                                no_thinking: bool,
                                clarify_inline: bool = False) -> None:
    """Agent-Reach 工具循环：配置即挂 tools（无启发式、无质量门）。

    每轮：流式生成（正文实时推）→ 无 tool_calls 即最终答案；否则
    预校验分割（铁律/参数拒绝零联网零预算）→ 批预扣预算 →
    asyncio.gather 并行执行 → 按序配对回填（每个 tool_call_id 必有配对，
    wire 硬约束）→ 进入下一轮。**不做轮数硬计数（对齐 Pi agent-loop）：
    收敛由模型自主闭环**——不再发 tool_calls 即终答；调用总量由请求级
    预算治理（预算耗尽/整轮被拒 → 停止执行）。预算耗尽/全拒绝仍无
    最终答案 → 收掉 tools 循环内补一轮强制融合（Pi 式；供应商拒绝请求体
    时剥离工具轮纯答）。

    clarify_inline=True（合并澄清）：第一轮附带澄清指令，文本先经增量
    缓冲检测——非 "{" 开头立即冲刷（正常回答零额外首字延迟）；整段命中
    合法 clarify JSON 则抛 ClarifySignal（与 _inline_clarify_stream 语义
    逐字节一致）；本轮发出 tool_calls 即证明无需澄清，冲刷 preamble 继续。
    """
    ctx = state["ctx"]
    cfg = get_config()
    tools = agent_reach_tool_defs(cfg)      # mode 能力集裁剪（方案 §2.3）
    # 专属请求级预算（与检索工具预算分离：实测 fetch 多发轮会吃光共享
    # 预算 ≤3，导致后续轮 amap/search 静默饿死；成本兜底在治理日预算）
    budget = ensure_agent_reach_budget(ctx.artifacts)
    # 追问模板指令循环前包一次：append_suggestions_instruction 就地改
    # system 消息、重复调用重复追加；循环各轮与兜底收尾复用同一份
    # messages，与现状路径语义对齐
    messages = append_suggestions_instruction(messages)

    log.info("agent_reach loop start: tools=%d clarify_inline=%s budget=%d trace=%s",
             len(tools), clarify_inline, budget.remaining(),
             getattr(ctx, "trace_id", "-"))

    # 合并澄清：澄清指令只作用于第一轮（发出 tool_calls 即无需澄清，
    # 后续轮只融合工具结果作答）
    clarify_msg: dict | None = None
    if clarify_inline:
        clarify_msg = {"role": "system", "content": _inline_clarify_instruction()}
        messages = list(messages) + [clarify_msg]

    clarify_buf: list[str] = []
    clarify_flushing = False

    async def _clarify_sink(delta: str) -> None:
        """第一轮 token 出口：与 _inline_clarify_stream 同一缓冲检测。"""
        nonlocal clarify_flushing
        if clarify_flushing:
            await state["token_cb"](delta)
            return
        clarify_buf.append(delta)
        verdict, parsed = _try_clarify_parse("".join(clarify_buf))
        if verdict == "keep":
            return
        if verdict == "clarify":
            decision = _decision_from_inline(parsed, cfg.clarify)
            if decision is not None:
                signal = await _build_clarify_signal(
                    decision, ctx, state["request_input"], cfg.clarify)
                if signal is not None:
                    raise signal
        clarify_flushing = True
        for t in clarify_buf:
            await state["token_cb"](t)
        clarify_buf.clear()

    async def _flush_clarify_buf() -> None:
        for t in clarify_buf:
            await state["token_cb"](t)
        clarify_buf.clear()

    final_streamed = False
    round_idx = 0   # 仅计数/日志用，不做硬上限（对齐 Pi agent-loop：收敛由模型自主闭环）
    while True:
        sink = (_clarify_sink if clarify_inline and round_idx == 0
                else state["token_cb"])
        reply = await stream_chat_with_tools(
            messages, tools,
            token_sink=sink,   # 实时推（含可能的 preamble，契约 §2.6）
            temperature=0.7,
            max_tokens=4096,
            no_thinking=no_thinking,
            reasoning_cb=state.get("reasoning_cb"),
        )
        if not reply.tool_calls:
            # 本回合纯文本 = 最终答案，已流式作答完毕（澄清检测未命中）
            log.info("agent_reach round %d: final text answer (no tool_calls)", round_idx)
            if clarify_buf:
                await _flush_clarify_buf()
            final_streamed = True
            break
        log.info("agent_reach round %d: tool_calls=%s", round_idx,
                 ["%s(%s)" % ((tc.get("function") or {}).get("name"),
                              str((tc.get("function") or {}).get("arguments") or "")[:160])
                  for tc in reply.tool_calls])
        if budget.remaining() <= 0:
            if clarify_buf:
                await _flush_clarify_buf()
            # 预算耗尽但模型已发出调用：不静默丢弃——回喂 assistant +
            # 「跳过」配对（每个 tool_call_id 必有配对），让强制融合轮
            # 知情作答，避免"声称要查却没有结果"的悬空旁白
            messages.append({"role": "assistant", "content": reply.text or "",
                             "tool_calls": reply.tool_calls})
            for tc in reply.tool_calls:
                messages.append({"role": "tool",
                                 "tool_call_id": tc.get("id") or "",
                                 "content": "[跳过] 请求级工具预算已耗尽，该调用未执行；"
                                            "请基于已有信息作答"})
            break

        if clarify_buf:
            await _flush_clarify_buf()   # 带 tool_calls 轮的 preamble：冲刷

        # 回喂 assistant 消息（wire 格式：content + tool_calls id/type/function）
        messages.append({"role": "assistant", "content": reply.text or "",
                         "tool_calls": reply.tool_calls})

        # ── 轮内执行：预校验分割 → 批预扣 → 并行执行 → 配对回填 ──
        tool_results: dict[int, str] = {}
        ready: list[tuple[int, str, dict]] = []   # (idx, tool 名, args)
        for idx, tc in enumerate(reply.tool_calls):
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            args = _safe_json_loads(fn.get("arguments") or "{}")
            # ①参数校验 + ②铁律硬校验（零联网、零预算；拒绝 → 错误 tool message）
            err = pre_validate_agent_reach_tool(name, args, ctx)
            if err is not None:
                tool_results[idx] = err
            else:
                ready.append((idx, name, args))

        n = min(len(ready), budget.remaining())
        budget.used += n   # 批预扣（对齐 dispatch_tool_batch 口径）
        for idx, _name, _args in ready[n:]:
            # 超限部分：占位消息配对，不执行
            tool_results[idx] = ("[跳过] 请求级工具预算已耗尽，该调用未执行；"
                                 "请基于已有信息作答")
        if n > 0:
            results = await asyncio.gather(*[
                run_agent_reach_tool(name, args, ctx)
                for _idx, name, args in ready[:n]   # 并行（治理并发上限内）
            ])
            for (idx, _name, _args), r in zip(ready[:n], results):
                tool_results[idx] = r

        # 原序回填：每个 tool_call_id 必有配对（缺配对下一轮调用必 400）
        for idx, tc in enumerate(reply.tool_calls):
            messages.append({"role": "tool",
                             "tool_call_id": tc.get("id") or "",
                             "content": tool_results[idx]})
        if not ready or n == 0:
            break   # 全被铁律/预算拒绝 → 不空转，进强制融合轮
        round_idx += 1

    if not final_streamed:
        # Pi 式强制融合轮：轮数/预算用尽仍无最终答案 → 收掉 tools 在循环内
        # 补最后一轮，让模型基于已回填的工具结果融合作答（而不是跳出循环
        # 走外部兜底）。messages 恒以 user/tool 消息收尾（assistant 仅在配对
        # 回填后追加），请求体恒合法；供应商拒绝时 fail-open 剥离工具轮纯答。
        if clarify_msg is not None and clarify_msg in messages:
            # 融合轮是纯流式（无澄清检测）：移除澄清指令，防模型照抄
            # JSON 约束原文输出
            messages.remove(clarify_msg)
        # 实测融合轮会把「还想调工具」以标记文本泄漏进正文（DSML/XML 工具
        # 调用块、过程旁白）→ 显式告知工具阶段已结束，直接作答
        messages = messages + [{"role": "system", "content": (
            "工具调用阶段已结束，不能再调用任何工具。"
            "请直接基于以上已有信息给出最终回答；"
            "严禁输出工具调用标记（如 tool_calls、XML/DSML 标签）"
            "或「让我搜索/查询」之类的过程性描述；"
            "信息不足就如实说明。")}]
        log.info("agent_reach forced synthesis round: tools retracted, %d messages, trace=%s",
                 len(messages), getattr(ctx, "trace_id", "-"))
        pushed_any = False

        # 融合轮出口截断泄漏的工具调用标记（实测 system 指令压不住，模型
        # 仍以 ｜DSML｜ 文本补发调用）：尾部保留 marker-1 字符缓冲跨块检测，
        # 命中标记即停止外推；成功收尾后冲刷缓冲残余。
        synth_pending = ""
        synth_cut = False

        async def _synth_sink(delta: str) -> None:
            nonlocal pushed_any, synth_pending, synth_cut
            if synth_cut or not delta:
                return
            synth_pending += delta
            idx = first_tool_markup_pos(synth_pending)
            if idx >= 0:
                head = synth_pending[:idx]
                synth_pending = ""
                synth_cut = True
                if head:
                    pushed_any = True
                    await state["token_cb"](head)
                return
            if len(synth_pending) > _TOOL_MARKUP_MAX_LEN - 1:
                out = synth_pending[:-(_TOOL_MARKUP_MAX_LEN - 1)]
                synth_pending = synth_pending[-(_TOOL_MARKUP_MAX_LEN - 1):]
                pushed_any = True
                await state["token_cb"](out)

        try:
            await stream_chat_with_tools(
                messages, None,      # 收掉 tools → 必为纯文本收敛
                token_sink=_synth_sink,
                temperature=0.7,
                max_tokens=4096,
                no_thinking=no_thinking,
                reasoning_cb=state.get("reasoning_cb"),
            )
            if synth_pending and not synth_cut:
                pushed_any = True
                await state["token_cb"](synth_pending)
                synth_pending = ""
        except Exception as e:
            if pushed_any:
                raise   # 已有文本推出：交 act_node 错误处理，不重试
            log.warning("agent_reach synthesis round rejected (%r); "
                        "stripping tool rounds and retrying plain", e)
            async for token in stream_chat(
                _strip_tool_round_messages(messages),
                temperature=0.7,
                max_tokens=4096,
                no_thinking=no_thinking,
                reasoning_cb=state.get("reasoning_cb"),
            ):
                await state["token_cb"](token)


async def build_node(state: GraphState) -> GraphState:
    """Build 节点：no-op（流式 handler 组装 done 事件）。"""
    return state


async def _maybe_clarify_qa(state: GraphState) -> None:
    """检索后的澄清判定：需要时通过 clarify_cb 中断图，由 handler 转 clarify 事件。"""
    if state.get("clarify_cb") is None:
        return
    request_input = state["request_input"]
    if not request_input.get("clarify_enabled", True):
        return

    # R10：会话内指代查询（LLM judge 判定 referential=True，即使走了 simple 检索路径）
    # 不弹澄清气泡——用户问的是会话里已有内容，澄清无意义（R6 正则只能覆盖部分
    # 表达，LLM 判定的编号/指代类需在此兜底跳过）。
    if request_input.get("_conv_referential"):
        log.info("Clarify skipped: conversation-referential query (LLM judge)")
        return

    from omnibox_agent.services.clarify import (
        build_clarify_context,
        judge_need_clarification,
        build_resume_supplement,
        ClarifySessionCounter,
    )

    ctx = state["ctx"]
    cfg = get_config().clarify
    query = request_input.get("query", "")

    # 快路径：纯列举/计数查询不弹澄清——"我有哪些收藏"/"有多少条"没有可追问
    # 的歧义，judge_need_clarification 那次 LLM 判定（实测 ~25s）纯属浪费。
    from omnibox_agent.services.quality_gate import is_pure_enumeration
    if is_pure_enumeration(ctx.artifacts.get("perception"), query):
        log.info("Clarify skipped: pure enumeration query (fast path)")
        return

    # Agent 内部双维计数权威：查 clarify_session_id 的 total + per phase("qa")
    clarify_session_id = request_input.get("clarify_session_id")
    snap = ClarifySessionCounter.get_state(clarify_session_id)
    total_count = snap["total"]
    phase_count = snap["phase_counts"].get("qa", 0)

    decision = await judge_need_clarification(
        query=query,
        qu_result=ctx.artifacts.get("perception"),
        retrieval=ctx.artifacts.get("retrieval", RetrievalOutput()),
        history=request_input.get("history", []) or [],
        phase="qa",
        total_count=total_count,
        phase_count=phase_count,
        max_total_per_stream=cfg.effective_max_total(),
        max_per_phase=cfg.max_per_phase_qa,
        enabled=True,
        # v2（D1/D3）：resume 请求跳过 already_clarified 守卫；携带用户澄清答案防重复追问
        is_resume=bool(request_input.get("resume_context")),
        supplement=build_resume_supplement(request_input),
    )
    if decision is None or not decision.need:
        return

    # v2（R3/TOCTOU）：判定通过后在发出前原子占位；若并发同 id 请求已占满上限则放弃本次澄清
    reserved = ClarifySessionCounter.try_incr(
        clarify_session_id, phase="qa",
        max_total=cfg.effective_max_total(),
        max_phase=cfg.max_per_phase_qa,
    )
    if reserved is None:
        log.info("Clarify reservation rejected (cap reached), skipping clarify")
        return
    decision._reserved_snapshot = reserved

    retrieval = ctx.artifacts.get("retrieval", RetrievalOutput())
    qu_result = ctx.artifacts.get("perception")
    decision.context = build_clarify_context(retrieval=retrieval, qu_result=qu_result)
    decision.context["response_mode"] = request_input.get("response_mode", "standard")
    # §5.5：技能命中快照并入澄清 context，供 resume 时恢复注入
    skills = ctx.artifacts.get("skills")
    if skills is not None and getattr(skills, "to_snapshot", None):
        decision.context["skills"] = skills.to_snapshot()
    # 三期 4.2：判定完成经 node_done 发布；澄清审计 trace（qa.clarify）统一由
    # 管线级 ClarifyAuditSubscriber 经 clarify_asked 事件消费记录，图内不再直记
    await emit_event("node_done", phase="qa", node="ClarifyJudge",
                     ok=True, need=True, importance=decision.importance)
    # 三期 4.2：澄清审计（type/question/options_count/recommendedKey/计数）统一由
    # ClarifyAuditSubscriber 在 clarify_asked 事件消费时记 qa.clarify，此处不再直记
    #（避免与订阅者 {phase}.clarify 双写）。
    await state["clarify_cb"](decision)  # 内部 raise ClarifySignal → 中断图


# ── 澄清判定合并进生成 LLM（inline clarify，默认开启） ─────────────

def _inline_clarify_instruction() -> str:
    """内联澄清指令：生成模型顺带判定澄清（_inline_clarify_stream 与
    工具循环合并路径共用，文案必须一致）。"""
    return (
        "【回答约束】如果用户的问题存在歧义、缺少关键实体，或答案依赖用户未指定的"
        "维度/范围/口径，导致你无法给出准确答案，你必须**只输出一个 JSON 对象**"
        "（不要输出任何其它文字），结构如下：" + NL +
        '{"need": true, "question": "澄清问题", '
        '"options": [{"key":"A","label":"选项文案","description":"可选说明"}], '
        '"recommendedKey":"A", "importance":"low|medium|high", '
        '"allowCustomInput": true, "customInputPlaceholder":"自定义输入提示", '
        '"reason":"为什么需要澄清", "fallbackAnswer":"可选默认答案"}'
        "否则（可以准确回答）请直接给出正常回答，不要输出 JSON。"
    )


async def _inline_clarify_stream(state, messages, no_thinking):
    """合并澄清：让生成模型"顺带"判定澄清。

    模型若需澄清，仅输出一个 clarify JSON 对象（不输出其它文字）；否则正常流式回答。
    边收边缓冲文本增量，命中"整段合法 clarify JSON"则组装 ClarifyDecision 并中断为
    ClarifySignal（由 pipeline handler 转 clarify 帧）；否则冲刷缓冲、继续流式回答。
    """
    ctx = state["ctx"]
    request_input = state["request_input"]
    cfg = get_config().clarify

    gen_messages = list(messages) + [
        {"role": "system", "content": _inline_clarify_instruction()}]

    buf: list[str] = []
    flushing = False
    async for delta in stream_chat(
        gen_messages,
        temperature=0.7,
        max_tokens=4096,
        no_thinking=no_thinking,
        reasoning_cb=state.get("reasoning_cb"),
    ):
        if flushing:
            yield delta
            continue
        buf.append(delta)
        verdict, parsed = _try_clarify_parse("".join(buf))
        if verdict == "keep":
            continue
        if verdict == "clarify":
            decision = _decision_from_inline(parsed, cfg)
            if decision is not None:
                signal = await _build_clarify_signal(decision, ctx, request_input, cfg)
                if signal is not None:
                    raise signal
        flushing = True
        for t in buf:
            yield t
    if not flushing:
        # 流结束仍未判定：缓冲文本是不完整 JSON（完整的话循环内已判定）→ 冲刷
        for t in buf:
            yield t


def _parse_full_json(text: str) -> dict | None:
    """整段必须是合法 JSON 对象时才解析（避免把含花括号的普通回答误判为澄清）。"""
    t = text.strip()
    fence = chr(96) * 3
    if t.startswith(fence):
        parts = t.split(fence, 2)
        t = parts[1] if len(parts) > 1 else t
        if t.startswith("json"):
            t = t[4:]
    t = t.strip()
    try:
        data = json.loads(t)
    except Exception:
        return None
    return data if isinstance(data, dict) else None


# 澄清 JSON 含嵌套 options，实测上限约 1KB；普通回答以 "{" 开头属极端罕见，
# 超限冲刷只是最坏延迟兜底（宁晚冲刷，不可早冲刷——早冲刷 = 澄清检测失效）
_CLARIFY_BUF_CAP = 1500


def _try_clarify_parse(text: str) -> tuple[str, dict | None]:
    """缓冲中文本的澄清判定，返回 (verdict, parsed)。

    verdict ∈ {"keep", "flush", "clarify"}：
    - keep：以 "{" 开头且尚不完整——继续缓冲（嵌套 JSON 的第一个 "}"
      出现在 options 内部，此时解析必失败，绝不能提前冲刷）；
    - flush：确定不是澄清（非 "{" 开头 / 整段是合法 JSON 但 need≠true /
      超长度上限）——冲刷缓冲转正常流式；
    - clarify：整段解析为 need=true 的澄清 JSON。
    """
    stripped = text.lstrip()
    if not stripped.startswith("{"):
        return "flush", None
    parsed = _parse_full_json(stripped)
    if parsed is not None:
        if parsed.get("need") is True:
            return "clarify", parsed
        return "flush", None
    if len(stripped) > _CLARIFY_BUF_CAP:
        return "flush", None
    return "keep", None


def _decision_from_inline(parsed: dict, cfg) -> "ClarifyDecision | None":
    """复用 judge_need_clarification 的合法化逻辑，把模型输出的 clarify JSON 转 ClarifyDecision。"""
    confidence = float(parsed.get("confidence", 0.0) or 0.0)
    if confidence < cfg.confidence_threshold:
        return None
    options = _normalize_options(parsed.get("options"))
    if not options:
        return None
    recommended = parsed.get("recommendedKey") or options[0]["key"]
    if recommended not in [o["key"] for o in options]:
        recommended = options[0]["key"]
    importance = parsed.get("importance") or "low"
    if importance not in ("low", "medium", "high"):
        importance = "low"
    fallback = parsed.get("fallbackAnswer") or ""
    if importance == "medium" and fallback:
        recommended_label = next((o["label"] for o in options if o["key"] == recommended), recommended)
        fallback = "> 假设：" + recommended_label + "。如需调整请重新描述。" + NL + NL + fallback
    if importance in ("low", "medium") and not fallback:
        importance = "high"
    return ClarifyDecision(
        need=True,
        question=parsed.get("question") or "",
        options=options,
        recommended_key=recommended,
        importance=importance,
        allow_custom_input=bool(parsed.get("allowCustomInput", True)),
        custom_input_placeholder=parsed.get("customInputPlaceholder") or "",
        reason=parsed.get("reason") or "",
        fallback_answer=fallback,
    )


async def _build_clarify_signal(decision, ctx, request_input, cfg) -> "ClarifySignal | None":
    """复用 _maybe_clarify_qa 的计数/审计，返回待抛出的 ClarifySignal；上限已到则返回 None。"""
    clarify_session_id = request_input.get("clarify_session_id")
    reserved = ClarifySessionCounter.try_incr(
        clarify_session_id, phase="qa",
        max_total=cfg.effective_max_total(),
        max_per_phase=cfg.max_per_phase_qa,
    )
    if reserved is None:
        return None
    decision._reserved_snapshot = reserved
    retrieval = ctx.artifacts.get("retrieval", RetrievalOutput())
    qu_result = ctx.artifacts.get("perception")
    decision.context = build_clarify_context(retrieval=retrieval, qu_result=qu_result)
    decision.context["response_mode"] = request_input.get("response_mode", "standard")
    skills = ctx.artifacts.get("skills")
    if skills is not None and getattr(skills, "to_snapshot", None):
        decision.context["skills"] = skills.to_snapshot()
    await emit_event("node_done", phase="qa", node="ClarifyJudge",
                     ok=True, need=True, importance=decision.importance)
    return ClarifySignal(decision, "qa", decision.context)

# ── Graph construction ──────────────────────────────────────────────────

# 节点是无状态的，编译好的图可复用；避免每次 run_qa_graph 都重新 compile。
_graph_cache: Any | None = None


def build_qa_graph(config: Config | None = None) -> Any:
    """Build the QA subgraph: Parse→Retrieve→Skill→Reason→Act→Build."""
    global _graph_cache
    if _graph_cache is not None:
        return _graph_cache

    g = StateGraph(GraphState)
    g.add_node("parse", parse_node)
    g.add_node("retrieve", retrieve_node)
    g.add_node("skill", skill_node)
    g.add_node("reason", reason_node)
    g.add_node("act", act_node)
    g.add_node("build", build_node)

    g.set_entry_point("parse")
    g.add_edge("parse", "retrieve")
    g.add_edge("retrieve", "skill")
    g.add_edge("skill", "reason")
    g.add_edge("reason", "act")
    g.add_edge("act", "build")
    g.add_edge("build", END)

    _graph_cache = g.compile()
    return _graph_cache


async def run_qa_graph(
    ctx: AgentContext,
    config: Config | None = None,
    *,
    request_input: dict | None = None,
    progress_cb: Any | None = None,
    token_cb: Any | None = None,
    clarify_cb: Any | None = None,
    references_cb: Any | None = None,
    skill_manager: Any | None = None,
    reasoning_cb: Any | None = None,
) -> AgentContext:
    """Run the QA subgraph: Parse→Retrieve→Skill→Reason→Act→Build(流式)→done.

    节点经 progress_cb/references_cb/token_cb/reasoning_cb 实时产出
    thinking/references/token/reasoning 事件。clarify/error/done 事件在
    调用方 handler 组装。

    reasoning_cb（二期 3.6）：async (delta) -> None；QA 作答已统一
    no_thinking=True（零 reasoning 帧），通道保留供 creative DAG 复用。

    Critical aborts (PipelineAborted) → `ctx.artifacts["error"]`。
    ClarifySignal 原样向上传播，由 handler 转成 clarify 事件。
    """
    graph = build_qa_graph(config)
    initial: GraphState = {
        "ctx": ctx,
        "request_input": request_input or {},
        "progress_cb": progress_cb,
        "token_cb": token_cb,
        "clarify_cb": clarify_cb,
        "references_cb": references_cb,
        "skill_manager": skill_manager,
        "reasoning_cb": reasoning_cb,
    }
    try:
        # 统一鉴权（前移自 GuardStep）：路由层已解析并注入 account_ids，此处仅做
        # 回退解析（旁路调用方未注入）+ 空账号 critical 中止 + 写 guard artifact。
        account_ids = ctx.input.get("account_ids")
        if account_ids is None:
            from omnibox_agent.agent.loop import run_blocking
            from omnibox_agent.services.retrieval_store import get_account_ids
            account_ids = await run_blocking(get_account_ids, ctx.input.get("user_id", ""))
        account_ids = account_ids or []
        if progress_cb is not None:
            try:
                await progress_cb("checking", "正在校验权限...")
            except Exception:
                pass
        if not account_ids:
            raise PipelineAborted("No authorized accounts", code="guard")
        ctx.artifacts["guard"] = {"account_ids": account_ids}
        await graph.ainvoke(initial)
    except PipelineAborted as e:
        ctx.artifacts["error"] = {"code": e.code, "message": str(e)}
    return ctx


__all__ = [
    "GraphState",
    "build_qa_graph",
    "run_qa_graph",
]
