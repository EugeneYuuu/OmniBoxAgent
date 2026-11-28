"""v4.1 §9.3: Creative Solve — wave-based scheduler with cascade failure
and dependency degradation. Research shares a monotonic request budget and
stops before the Writer reserve.

Core components:
  - sub_agent_solve: One sub-task execution (retrieve → budget fit → generate → write produces)
  - run_variant_group: Shared retrieval for all variants → background pool
  - solve_phase: Wave-based scheduler (parallel within wave, dependency between waves)
  - needs_run: Stale detection (dep_snapshot comparison)
  - deps_permanently_missing: Deadlock prevention (upstream done but key missing → degrade)

Key invariants:
  - RERUN_CAP=2: Single task max executions (including stale reruns) to prevent ping-pong
  - Lock-free LLM: All LLM calls happen outside per-note locks
"""

from __future__ import annotations

import asyncio
import json
import logging
from collections import Counter
from typing import Any

from omnibox_agent.core.config import get_config
from omnibox_agent.models.note import SubTask, SubResult, SubTaskOverride
from omnibox_agent.services.llm_service import stream_chat
from omnibox_agent.services.creative_planner import parse_produces_block
from omnibox_agent.services.evidence import parse_evidence_block
from omnibox_agent.services.response_runtime import ensure_request_budget

log = logging.getLogger(__name__)


def _solve_thinking_kwargs(cfg) -> dict:
    """solve 思考开关：budget>0 → 预算档思考；0 → no_thinking 关思考。

    2026-08-31 用户决策关思考（时延优先）；预算档保留作回滚开关。
    """
    budget = cfg.creative.solve_thinking_budget
    if budget and budget > 0:
        return {"thinking_budget": budget}
    return {"no_thinking": True}


async def _emit_step(reasoning_cb, phase: str, text: str) -> None:
    """向思考流注入一条结构化步骤（reasoning_cb 为 async (phase, delta)）。

    子任务级过程（task.retrieve → 完成）以独立 phase 注入 reasoning 面板，
    前端按阶段标签累积展示；reasoning_cb 为 None（推理流关闭/eval）时 no-op，
    零行为变更；异常只打 warning，绝不阻断主流程（对齐 trace 零侵入红线）。
    """
    if reasoning_cb is None:
        return
    try:
        await reasoning_cb(phase, "\n" + text)
    except Exception:
        log.warning("_emit_step: reasoning step emit failed", exc_info=True)


# ── Sub-agent Solve (§9.3) ──────────────────────────────────────────────

async def sub_agent_solve(
    task: SubTask,
    shared_state: dict[str, Any],
    ctx: Any,
    override: SubTaskOverride | None = None,
    *,
    reasoning_cb=None,
    reuse_retrieval: tuple[Any, list[dict]] | None = None,
) -> SubResult:
    """Execute one sub-task: retrieve → budget fit → generate → write produces.

    §9.3: Records dep_snapshot for cascade failure detection.

    Args:
        task: The SubTask to execute
        shared_state: Central blackboard for inter-task communication
        ctx: Parent AgentContext (shares deadline clock)
        override: Optional Re-Plan override (rewritten query or feedback)
        reasoning_cb: async (phase, delta) -> None；LLM 思考增量走 "solve"，
            子任务检索/完成结构化步骤走 "task"（前端思考面板展示）
        reuse_retrieval: (RetrievalOutput, fit 后 relevant) —— replay/regenerate
            且 query 未变时由 solve_phase 从缓存注入，跳过零信息增益的重复检索；
            query 被改写（re_retrieve / replan 携带新 query）时为 None 重新检索。

    Returns:
        SubResult with section_text, confidence, coverage_status, sources, dep_snapshot
    """
    # Replan tasks keep their output contract (produces/requires) unchanged.
    # All three strategies preserve the produces/requires contract —
    # downstream tasks detect changed produces via stale detection and
    # re-run automatically. No special detachment is needed.
    #
    # Record dependency snapshot (for stale detection)
    # Replan tasks still read upstream deps — they may need upstream context
    # to generate a better result with the new query.
    dep_snapshot = {k: shared_state.get(k) for k in task.requires}

    # Determine query (override or original)
    query = override.query if override and override.query else task.query
    feedback = override.feedback if override else ""

    cfg = get_config()
    runtime_budget = ensure_request_budget(ctx, cfg)
    runtime_budget.begin_research()
    if not runtime_budget.research_allowed():
        return SubResult(
            sub_task_id=task.id,
            section_text="",
            confidence="low",
            coverage_status="empty",
            sources=[],
            dep_snapshot=dep_snapshot,
            degraded_reason="research_budget_exhausted",
            gaps=list(task.evidence_objectives or [task.query]),
        )

    # 1. Retrieve (main + media vectors)
    #    Re-Plan 复用：override 未改 query（regenerate / stale rerun）时直接
    #    复用上一轮该任务的检索输出——同请求内检索是确定性的，原路径用同一
    #    query 重跑 retrieve_pipeline，hit_count 与上一轮逐字节一致（298 案例
    #    实测 248/254 完全相同），纯白跑；只有 LLM 真改写 query（re_retrieve
    #    / replan 的 new_query）才重新检索（有信息增益）。
    if reuse_retrieval is not None:
        retrieval, relevant = reuse_retrieval
        docs = relevant
        await _emit_step(reasoning_cb, "task",
                         f"▸ 复用上轮检索「{query[:40]}」({len(docs)} 条)")
    else:
        retrieval = await _retrieve_for_subtask(task, query, ctx)
        docs = retrieval.fused_items if retrieval else []
        # 思考面板：子任务检索结果（task.retrieve 过程可视化）
        await _emit_step(reasoning_cb, "task",
                         f"▸ 检索「{query[:40]}」命中 {len(docs)} 条")

    # 评论向量兜底已并入 _retrieve_for_subtask 确定性前置：正文空 → 代码直发
    # comment_search，命中并入初始候选池（_loop_round=0）；复用分支天然已带
    # 上一轮收口后的 relevant。此处不再需要独立 comment fallback 分支。

    # 2. fit_budget 收口现由 _retrieve_for_subtask 内 finalize_retrieval 唯一执行
    #    （注入 creative 参数：creative_context_token_budget + top_k_complete=15 +
    #    est_keys=document→summary→title，按实际注入的展开正文估算，防源超发）。
    #    retrieval.fused_items 即收口后 relevant，不再二次 fit。
    if reuse_retrieval is None:
        relevant = retrieval.fused_items if retrieval else []
        # 写回缓存：同任务后续 replan（query 未变）/ stale rerun 复用，
        # 避免「两次一样 query 的检索」零信息增益重跑。
        try:
            ctx.artifacts.setdefault("solve_retrieval_cache", {})[task.id] = (
                retrieval, relevant)
        except Exception as e:
            log.warning("sub_agent_solve[%s]: retrieval cache write failed: %s",
                        task.id, e)

    # 4. Coverage assessment (rule-based, zero LLM)
    coverage = _assess_coverage(relevant)

    # 5. Generate section text (if not empty)
    if coverage == "empty" or not relevant:
        # 思考面板：子任务未检索到内容
        await _emit_step(reasoning_cb, "task",
                         f"⚠ 子任务 {task.id} 未检索到相关内容")
        return SubResult(
            sub_task_id=task.id,
            section_text="",
            confidence="empty",
            coverage_status="empty",
            sources=[],
            dep_snapshot=dep_snapshot,
            gaps=list(task.evidence_objectives or [task.query]),
        )

    # Build generation prompt
    # Replan tasks keep their [PRODUCES] block — output contract is unchanged
    # (Strategy 1: only the query changes, not the output structure).
    # Agent-Reach 三期（§5.2）：暴露条件 = 子任务已命中（sources>0）——
    # empty 任务已在上方早退（结构性边界）；未启用时 tools 为空走原纯流式。
    from omnibox_agent.services.agent_reach_tools import (
        agent_reach_configured, agent_reach_tool_defs)
    reach_tools = agent_reach_tool_defs(cfg) if agent_reach_configured(cfg) else []

    section_prompt = _build_section_prompt(task, relevant, dep_snapshot, feedback,
                                           web_tools=bool(reach_tools))
    # 流式生成 + 单子任务总时长兜底：超时保留已生成的部分文本，而不是判 empty
    #（避免 reflect 因"半空状态"误判 sufficient 静默丢内容）。
    # 工具循环路径在纯生成之上多若干轮模型调用 + 外部调用（轮数不硬计数，
    # 由请求级预算封顶；免key MCP 端点单次上限 20s），90s 放宽到 150s
    #（初始值，§0 参数口径）。
    full_text = ""
    partial_buf: list[str] = []   # 进行中轮次的正文增量：超时时直接取它保留部分文本
    gen_error: Exception | None = None
    timed_out = False
    try:
        # 思考面板：LLM 思考增量归入 solve phase（与 task 步骤分离展示）
        async def _llm_rcb(delta: str) -> None:
            if reasoning_cb is not None:
                await reasoning_cb("solve", delta)

        async def _collect():
            nonlocal full_text
            # 思考开关（2026-08-31 用户决策关思考，时延优先；预算档保留作
            # 回滚开关）+ 输出上限收口 4096。
            if reach_tools:
                full_text = await _solve_agent_reach_loop(
                    task, section_prompt, relevant, retrieval, reach_tools,
                    ctx, _llm_rcb, reasoning_cb, partial_buf)
                return
            ctx.llm_call_count += 1
            async for token in stream_chat(
                section_prompt,
                temperature=0.7,
                max_tokens=4096,
                reasoning_cb=_llm_rcb,
                **_solve_thinking_kwargs(cfg),
            ):
                full_text += token
        generation_timeout = runtime_budget.research_timeout(
            150 if reach_tools else 90)
        if generation_timeout <= 0:
            raise asyncio.TimeoutError("research budget exhausted")
        await asyncio.wait_for(_collect(), timeout=generation_timeout)
    except asyncio.TimeoutError:
        timed_out = True
        if not full_text and partial_buf:
            full_text = "".join(partial_buf)   # 工具循环超时：保留进行中轮次的部分文本
        log.warning("sub_agent_solve[%s]: generation timed out (%ss), partial chars=%d",
                    task.id, generation_timeout, len(full_text))
    except Exception as e:
        gen_error = e
        log.warning("sub_agent_solve[%s]: generation failed: %r", task.id, e)

    if gen_error is not None and not full_text:
        await _emit_step(reasoning_cb, "task",
                         f"⚠ 子任务 {task.id} 生成失败")
        return SubResult(
            sub_task_id=task.id,
            section_text="",
            confidence="low",
            coverage_status=coverage,
            sources=[str(d.get("content_id", "")) for d in relevant],
            dep_snapshot=dep_snapshot,
            degraded_reason="execution_error",
            gaps=list(task.evidence_objectives or [task.query]),
        )
    if timed_out and not full_text:
        # 超时且零输出：显式标记失败（不是静默 sufficient），让 reflect 正确识别
        await _emit_step(reasoning_cb, "task",
                         f"⚠ 子任务 {task.id} 生成超时")
        return SubResult(
            sub_task_id=task.id,
            section_text="",
            confidence="low",
            coverage_status="empty",
            degraded_reason="generation_timeout",
            sources=[], dep_snapshot=dep_snapshot,
            gaps=list(task.evidence_objectives or [task.query]),
        )

    # 6. Parse produces block（先不写 shared_state——empty-apology 判定前置）
    #    All tasks (including replan) keep their produces contract.
    #    Strategy 1: output contract unchanged — replan task produces same keys.
    #    When the task re-runs with a new query, it writes new produce values.
    #    Downstream tasks detect the stale dep and re-run automatically.
    section_text, produces_data = parse_produces_block(full_text, task.produces)
    section_text, evidence, gaps = parse_evidence_block(section_text, task, relevant)
    # 超时截断可能留下未闭合的 [PRODUCES] 标记，清理残渣（闭合块已被 parse 移除）
    if "[PRODUCES]" in section_text:
        section_text = section_text.split("[PRODUCES]")[0].rstrip()

    # 6b. 空道歉识别（用户决策：empty-apology 视同无内容，**不产 produces**）——
    # 子任务诚实写了"收藏中没有相关内容"（有命中但都不对症），素材缺失是数据
    # 问题，再重跑/改写 query 也检索不到。此处直接返回 coverage=empty 且
    # **不写 shared_state**：下游依赖该 produces 键的任务经 missing_dependency
    # 降级（solve_phase 不跑它），避免"上游空产出 → 下游也空跑一轮"的连环白跑
    # 耗时；reflect 走 empty 分支不 replan；synthesize 判 missing 且无素材注入。
    # 生成前 0 命中已早退（不调 LLM），本段收尾生成后场景。reflect 侧保留
    # force-poor 拦截作未覆盖措辞的兜底。
    try:
        from omnibox_agent.services.creative_reflect import _is_empty_apology
        if _is_empty_apology(section_text):
            log.info("sub_agent_solve[%s]: empty-apology → coverage=empty, "
                     "no produces written", task.id)
            await _emit_step(reasoning_cb, "task",
                             f"⚠ 子任务 {task.id} 主题在你的收藏中暂无内容（跳过）")
            return SubResult(
                sub_task_id=task.id,
                section_text="",
                confidence="normal",
                coverage_status="empty",
                sources=[],
                dep_snapshot=dep_snapshot,
                gaps=gaps,
            )
    except Exception as e:
        log.debug("sub_agent_solve[%s]: empty-apology check skipped: %r", task.id, e)

    # 7. 写 produces（仅正常章节；empty-apology 已在上方早退，无产出）
    for key in task.produces:
        if key in produces_data:
            shared_state[key] = produces_data[key]
            log.debug("sub_agent_solve[%s]: wrote produces %s=%s", task.id, key, produces_data[key])

    # 8. Compute confidence
    confidence = "normal"

    # 思考面板：子任务完成（node.done 过程可视化）
    await _emit_step(reasoning_cb, "task",
                     f"✓ 子任务 {task.id} 完成（{len(section_text)} 字）")

    return SubResult(
        sub_task_id=task.id,
        section_text=section_text,
        confidence=confidence,
        coverage_status=coverage,
        sources=[str(d.get("content_id", "")) for d in relevant],
        dep_snapshot=dep_snapshot,
        partial=bool(timed_out or gen_error is not None),
        evidence=evidence,
        gaps=gaps,
    )


# ── Agent-Reach 三期：solve 阶段工具循环（方案 §5.2） ────────────────────

def _safe_json_loads_args(raw: str) -> dict | None:
    """工具 arguments 安全解析：失败/非对象 → None（预校验转错误 tool message）。"""
    try:
        data = json.loads(raw)
    except (TypeError, ValueError):
        return None
    return data if isinstance(data, dict) else None


async def _accumulate_plain_stream(
    messages: list[dict], cfg: Any, llm_rcb, partial_buf: list[str],
) -> str:
    """去 tools 纯流式收尾（聚合式；增量同步进 partial_buf 供超时保留）。"""
    partial_buf.clear()
    async for token in stream_chat(
        messages,
        temperature=0.7,
        max_tokens=4096,
        reasoning_cb=llm_rcb,
        **_solve_thinking_kwargs(cfg),
    ):
        partial_buf.append(token)
    return "".join(partial_buf)


async def _solve_agent_reach_loop(
    task: SubTask,
    section_prompt: list[dict],
    relevant: list[dict],
    retrieval: Any,
    tools: list[dict],
    ctx: Any,
    llm_rcb,
    reasoning_cb,
    partial_buf: list[str],
) -> str:
    """§5.2：solve 阶段 Agent-Reach 工具循环（与 Act §2.7 同源，聚合返回式）。

    与 Act 的差异：
      - 无用户可见流：章节文本聚合返回（正文增量进 partial_buf，
        超时时调用方直接取它保留部分文本）；
      - 候选池 = 该子任务检索命中的 content_id 集合（经 ctx shim 注入
        执行器 _retrieval_artifacts 读取位）——run_agent_reach_tool /
        pre_validate_agent_reach_tool 零改动；
      - 预算用 Agent-Reach 专属请求级预算（ensure_agent_reach_budget，
        挂 ctx.artifacts["agent_reach_budget"]，跨子任务共享；DAG 收藏检索
        工具轮走检索循环的 RequestToolBudget / 请求级共享轮次池，互不干扰）。

    铁律由执行器②段硬校验：池外 content_id / 空池直接拒绝（错误 tool
    message 回喂）；空任务（零命中）在 step 5 前早退，结构性不进入本循环。
    工具结果只进章节文本（带来源标注），不进 SubResult.sources/references。
    """
    from types import SimpleNamespace
    from omnibox_agent.agent.context import RetrievalOutput
    from omnibox_agent.services.llm_service import stream_chat_with_tools
    from omnibox_agent.services.agent_reach_tools import (
        ensure_agent_reach_budget,
        pre_validate_agent_reach_tool, run_agent_reach_tool,
        truncate_tool_markup_leak)

    cfg = get_config()
    # ctx shim：执行器从 ctx.artifacts["retrieval"] 读候选池
    #（pool = fused_items 的 content_id 集合；content_map 供 original_url 解析）
    tool_ctx = SimpleNamespace(artifacts={"retrieval": RetrievalOutput(
        fused_items=relevant,
        content_map=getattr(retrieval, "content_map", None) or {})})
    budget = ensure_agent_reach_budget(ctx.artifacts)   # 请求级跨子任务共享
    messages = list(section_prompt)

    async def _sink(delta: str) -> None:
        partial_buf.append(delta)

    final_text: str | None = None
    # 不做轮数硬计数（对齐 Pi agent-loop）：收敛由模型自主闭环（不再发
    # tool_calls 即终章）；调用总量由请求级预算治理（预算耗尽/整轮被拒 → 停止）
    while True:
        partial_buf.clear()          # 轮换即弃前轮 preamble（模型将基于工具结果重写）
        ctx.llm_call_count += 1
        reply = await stream_chat_with_tools(
            messages, tools,
            token_sink=_sink,
            temperature=0.7,
            max_tokens=4096,
            reasoning_cb=llm_rcb,
            **_solve_thinking_kwargs(cfg),
        )
        if not reply.tool_calls:
            # 本回合纯文本 = 最终章节（契约 §2.6：用 token_sink 不重复取 reply.text）
            final_text = "".join(partial_buf)
            break
        if budget.remaining() <= 0:
            # 预算耗尽但已发出调用：回喂 assistant + 「跳过」配对后收尾
            #（每 tool_call_id 必有配对；融合轮知情作答，同 Act 语义）
            messages.append({"role": "assistant", "content": reply.text or "",
                             "tool_calls": reply.tool_calls})
            for tc in reply.tool_calls:
                messages.append({"role": "tool",
                                 "tool_call_id": tc.get("id") or "",
                                 "content": "[跳过] 请求级工具预算已耗尽，该调用未执行；"
                                            "请基于已有信息作答"})
            break

        # 回喂 assistant 消息（wire 格式：content + tool_calls id/type/function）
        messages.append({"role": "assistant", "content": reply.text or "",
                         "tool_calls": reply.tool_calls})

        # ── 轮内执行：预校验分割 → 批预扣 → 并行执行 → 配对回填（同 Act §2.7）──
        tool_results: dict[int, str] = {}
        ready: list[tuple[int, str, dict]] = []
        for idx, tc in enumerate(reply.tool_calls):
            fn = tc.get("function") or {}
            name = fn.get("name") or ""
            args = _safe_json_loads_args(fn.get("arguments") or "{}")
            # ①参数校验 + ②铁律硬校验（零联网、零预算；拒绝 → 错误 tool message）
            err = pre_validate_agent_reach_tool(name, args, tool_ctx)
            if err is not None:
                tool_results[idx] = err
            else:
                ready.append((idx, name, args))

        n = min(len(ready), budget.remaining())
        budget.used += n             # 批预扣（对齐 dispatch_tool_batch 口径）
        for idx, _name, _args in ready[n:]:
            tool_results[idx] = ("[跳过] 请求级工具预算已耗尽，该调用未执行；"
                                 "请基于已有信息作答")
        if n > 0:
            await _emit_step(reasoning_cb, "task",
                             f"▸ 子任务 {task.id} 调用工具补充外部信息（{n} 次）")
            results = await asyncio.gather(*[
                run_agent_reach_tool(name, args, tool_ctx)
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

    if final_text is None:
        # Pi 式强制融合轮：轮数/预算用尽仍无最终章节 → 收掉 tools 在循环内
        # 补最后一轮，让模型基于已回填的工具结果融合正文（而不是跳出循环
        # 走外部兜底）。供应商拒绝该请求体时 fail-open 降级剥离工具轮纯答
        #（工具结果丢失，对齐 Act 融合轮语义）。
        partial_buf.clear()          # 轮换即弃前轮 preamble（与工具轮一致）
        # 防融合轮把「还想调工具」以标记文本泄漏进正文（同 Act 融合轮）
        messages = messages + [{"role": "system", "content": (
            "工具调用阶段已结束，不能再调用任何工具。"
            "请直接基于以上已有信息给出最终回答；"
            "严禁输出工具调用标记（如 tool_calls、XML/DSML 标签）"
            "或「让我搜索/查询」之类的过程性描述；"
            "信息不足就如实说明。")}]
        ctx.llm_call_count += 1
        try:
            await stream_chat_with_tools(
                messages, None,      # 收掉 tools → 必为纯文本收敛
                token_sink=_sink,
                temperature=0.7,
                max_tokens=4096,
                reasoning_cb=llm_rcb,
                **_solve_thinking_kwargs(cfg),
            )
            final_text = "".join(partial_buf)
        except Exception as e:  # noqa: BLE001 —— fail-open 红线
            log.warning("sub_agent_solve[%s]: synthesis round with tool history "
                        "rejected (%r); stripping tool rounds and retrying plain",
                        task.id, e)
            stripped = [m for m in messages
                        if not (m.get("role") == "tool"
                                or (m.get("role") == "assistant"
                                    and m.get("tool_calls")))]
            ctx.llm_call_count += 1
            final_text = await _accumulate_plain_stream(
                stripped, cfg, llm_rcb, partial_buf)
    # 融合轮泄漏兜底：聚合返回式出口统一截断工具调用标记（同 Act 语义）
    return truncate_tool_markup_leak(final_text)


# ── Variant Group (§9.3 / P1 §15.1) ──────────────────────────────────────

def _variant_base_qu(main_query: str, ctx: Any) -> "QueryUnderstandingResult":
    """DAG variant 召回的 base QU：perception → 统一意图 slots → 最小 QU。

    base QU 提供 filters_patch 的"原范围"基准（只收紧不放宽，§15.1），
    并继承 intent/时间窗/limit_count 等检索语义（§14：不再是最小 QU）。
    """
    from omnibox_agent.models.query import QueryUnderstandingResult

    perception = (ctx.artifacts or {}).get("perception")
    if isinstance(perception, QueryUnderstandingResult):
        return perception
    ui = (ctx.input or {}).get("_unified_intent")
    slots = getattr(ui, "slots", None)
    if isinstance(slots, QueryUnderstandingResult):
        return slots
    return QueryUnderstandingResult(
        resolved_query=main_query or "",
        embedding_query=main_query or "",
    )


async def run_variant_group(
    variants: list[SubTask],
    main_query: str,
    ctx: Any,
) -> list[dict]:
    """§15.1: variant 子任务提升到 retrieve_many 同一聚合器。

    main + variants 构造 PlannedSubQuery（variant 携带子任务 filters，
    修复 §14 空 filters 缺陷）→ retrieve_many()（未收口候选，无 rerank /
    fit_budget）→ 去重合并进 background pool for Synthesize。

    红线（§15.1）：
      - variant 数量受 QUERY_DECOMPOSITION_MAX_SUBQUERIES 约束
        （main + variants 总数封顶，计入 §10 ticket 峰值）；
      - user_id / account_ids 从路由层注入值透传（修复 §14 租户隔离缺口：
        旧 shared_retrieval 的 request_input 不含 user_id，Chroma 以空
        user_id 过滤）；
      - variant_pool 是补充召回，不得直接当作子任务最终结论或引用来源。
    """
    if not variants:
        return []

    from omnibox_agent.services.multi_query_retrieval import (
        PlannedSubQuery, QueryPlan, retrieve_many, sanitize_filters_patch,
    )

    cfg = get_config()
    max_n = max(int(cfg.query_decomposition.max_subqueries), 2)
    account_ids = (ctx.input or {}).get("account_ids", []) or []
    base_qu = _variant_base_qu(main_query, ctx)

    # main（priority 0）+ variants 构造子查询，总数受 max_subqueries 封顶
    subs = [PlannedSubQuery(id="main", query=main_query or "",
                            priority=0, filters_patch={})]
    for v in variants:
        if len(subs) >= max_n:
            log.info("run_variant_group: %d variants capped to %d pools "
                     "(QUERY_DECOMPOSITION_MAX_SUBQUERIES)",
                     len(variants), max_n - 1)
            break
        subs.append(PlannedSubQuery(
            id=v.id or f"variant{len(subs)}",
            query=v.query,
            priority=len(subs),
            filters_patch=sanitize_filters_patch(v.filters or {}, base_qu),
        ))

    plan = QueryPlan(original_query=main_query or "",
                     subqueries=subs, eligible=True)
    # request_input 原样透传（user_id / account_ids 为路由层注入值，§14 修复）
    pool = await retrieve_many(
        base_qu, plan, account_ids,
        dict(ctx.input or {}),
        cfg.retrieval,
    )
    items = list(pool.items or [])

    # 精排 + 置信度过滤（用户决策：低置信不召回）——variant 背景池同样只收
    # 高置信：retrieve_many 是未收口候选（无 rerank），298 条全量进
    # ctx.variant_pool 会让 synthesize 的 sources/引用角标膨胀到数百条。
    # 此处用主 query 精排，剔除 rerank_score < 阈值的低置信条目；
    # 评论命中附尾（RRF 降权 + 附尾不变量），不做阈值剔除（同检索主路径）。
    try:
        mains = [it for it in items if not it.get("is_comment_match")]
        comments = [it for it in items if it.get("is_comment_match")]
        from omnibox_agent.services.ask_orchestrator import rerank_skip_reason
        q = (base_qu.embedding_query
             or base_qu.resolved_query or main_query or "")
        skip_reason = rerank_skip_reason(
            mains,
            q,
            cfg.retrieval,
            intent=base_qu.intent,
            time_listing=bool(base_qu.recency or base_qu.time_range_start
                              or base_qu.time_range_end),
            want_classify=bool(getattr(base_qu, "want_classify", False)),
        )
        if not skip_reason:
            from omnibox_agent.services.rerank_service import rerank
            from omnibox_agent.services.ask_orchestrator import (
                filter_by_combo_cutoff)
            from omnibox_agent.services.quality_gate import combo_score
            ordered = rerank(q, mains, top_n=len(mains))
            # 组合分定序（用户决策 2026-09-07）：背景池与主路径同口径。
            ordered.sort(key=combo_score, reverse=True)
            cutoff = float(cfg.retrieval.rerank_combo_cutoff)
            if cutoff > 0:
                ordered, dropped = filter_by_combo_cutoff(
                    ordered, cutoff, label="variant")
                if dropped:
                    log.info("variant combo cutoff %.2f dropped %d/%d",
                             cutoff, dropped, dropped + len(ordered))
            items = ordered + comments
    except Exception as e:  # noqa: BLE001 —— fail-open 红线：异常保持 RRF 顺序
        log.warning("run_variant_group: variant rerank/threshold failed (%s), "
                    "keep RRF order", e)

    log.info("run_variant_group: %d pools → %d background docs",
             len(subs), len(items))
    return items


# ── Solve Phase (§9.3: wave-based scheduler) ────────────────────────────

async def solve_phase(
    plan_tasks: list[SubTask],
    shared_state: dict[str, Any],
    results: dict[str, SubResult],
    ctx: Any,
    replan_overrides: dict[str, SubTaskOverride] | None = None,
    *,
    reasoning_cb=None,
) -> dict[str, SubResult]:
    """Wave-based scheduler: parallel within wave, dependency between waves.

    §9.3:
      1. Deadline check each wave (remaining < SYNTH_RESERVE → partial break)
      2. Variant group runs first (shared retrieval → background pool)
      3. Wave loop: ready tasks (deps satisfied) → parallel solve
      4. Stale detection: upstream produces changed → downstream rerun
      5. Dependency missing: upstream done but key absent → degrade
      6. RERUN_CAP: stale rerun cap to prevent ping-pong

    Args:
        plan_tasks: All SubTasks from the planner
        shared_state: Central blackboard
        results: Existing results (from previous rounds — supports Re-Plan)
        ctx: Parent AgentContext
        replan_overrides: Re-Plan overrides keyed by task_id
        reasoning_cb: async (phase, delta) -> None，原样透传给每个子任务
            （solve_phase 不消费，仅透传；None 时子任务侧零步骤注入）

    Returns:
        Updated results dict.
    """
    cfg = get_config()
    rerun_cap = cfg.creative.rerun_cap
    runtime_budget = ensure_request_budget(ctx, cfg)
    runtime_budget.begin_research()

    variants = [t for t in plan_tasks if t.type == "retrieval_variant"]
    sections = [t for t in plan_tasks if t.type == "section"]
    # 每子任务本地上限 = 共享池 ÷ section 数（均匀），共享池仍为总闸门（2026-09-04）
    ctx.artifacts["dag_subtask_total"] = max(1, len(sections))

    # Variant group: shared retrieval → background pool
    if variants and not ctx.flags.get("variant_pool_done"):
        ctx.variant_pool = await run_variant_group(variants, ctx.input.get("query", ""), ctx)
        ctx.flags["variant_pool_done"] = True
        log.info("solve_phase: variant pool ready (%d docs)", len(ctx.variant_pool))

    # Stale rerun counter (only counts stale-triggered reruns)
    stale_reruns: Counter = Counter()

    overrides = replan_overrides or {}

    while True:
        # ① Find tasks that need to run
        todo = [
            t for t in sections
            if _needs_run(t, results, shared_state, stale_reruns, rerun_cap)
        ]
        if not todo:
            break

        # Stop research before the writer reserve. Completed/partial results
        # remain in the pool; unfinished tasks become explicit failures.
        if not runtime_budget.research_allowed():
            for t in todo:
                if t.id in results:
                    continue
                results[t.id] = SubResult(
                    sub_task_id=t.id,
                    section_text="",
                    confidence="low",
                    coverage_status="empty",
                    degraded_reason="research_budget_exhausted",
                    gaps=list(t.evidence_objectives or [t.query]),
                )
            ctx.metrics["creative_stopped_by"] = "research_budget"
            log.warning("solve_phase: research budget exhausted, writer reserve preserved")
            break

        # ③ Check readiness (dependencies satisfied)
        # Replan tasks still need their deps — they're not detached.
        # If deps are missing, the task goes through normal degradation
        # (graceful: run without deps) or waits for upstream to re-run.
        ready = [
            t for t in todo
            if all(k in shared_state for k in t.requires)
        ]

        # ④ Dependency permanently missing → degrade
        # Don't degrade replan tasks — Reflect chose to re-run them.
        # They'll either run when deps become available, or fall through
        # to the graceful degradation path (run without deps).
        for t in todo:
            if t in ready:
                continue
            if overrides.get(t.id) and overrides[t.id].mode == "replan":
                continue  # Reflect chose to replan — don't re-degrade
            if _deps_permanently_missing(t, plan_tasks, results, shared_state):
                results[t.id] = SubResult.degraded(t, reason="missing_dependency")
                log.info("solve_phase: task %s degraded (missing_dependency)", t.id)

        # Filter out already-degraded
        ready = [t for t in ready if t.id not in results]

        if not ready:
            if todo:
                # Graceful degradation instead of a hard deadlock break:
                # the stuck tasks have unmet dependencies (e.g. an upstream
                # [PRODUCES] key the model never emitted). Run them anyway
                # with empty dependency context so the creative run still
                # yields usable sections rather than falling back empty.
                log.warning(
                    "solve_phase: %d tasks stuck (deps missing), running without deps",
                    len([t for t in todo if t.id not in results]),
                )
                ready = [t for t in todo if t.id not in results]
                # 死循环防护：若仍无任务可跑（所有"需要运行"的任务都已在
                # results 中，即 stale 重跑但依赖永不满足），必须 break，
                # 否则 wave 永远空转（曾实测 100% CPU + 刷屏 wave with 0 tasks）。
                if not ready:
                    log.warning("solve_phase: no runnable tasks (all stuck/stale in results), breaking")
                    break
            else:
                break

        # ⑤ Parallel solve for ready tasks（wave 内并发限流 ≤3）
        log.info("solve_phase: wave with %d tasks: %s",
                 len(ready), [t.id for t in ready])

        # wave 内并发上限 3：防止多任务同时打 LLM 触发 429 限流，
        # 以及 2G 内存下多任务并行检索/构造 prompt 的资源峰值
        max_parallel = max(1, int(cfg.response_runtime.max_parallel_sections))
        _wave_sem = asyncio.Semaphore(max_parallel)

        async def _run_limited(t: SubTask) -> SubResult:
            async with _wave_sem:
                override = overrides.get(t.id)
                # 复用条件：query 未变（无 override 或 override 未改 query——
                # regenerate（poor/violation）、stale rerun 属此类）+ 上一轮有缓存。
                # re_retrieve / replan 携带 LLM 改写的新 query → 需重新检索。
                cache = ctx.artifacts.get("solve_retrieval_cache") or {}
                reuse = None
                if (override is None or not (override.query or "").strip()):
                    reuse = cache.get(t.id)
                return await sub_agent_solve(
                    t, shared_state, ctx, override,
                    reasoning_cb=reasoning_cb, reuse_retrieval=reuse)

        batch = [_run_limited(t) for t in ready]
        solved = await asyncio.gather(*batch, return_exceptions=True)

        for t, result in zip(ready, solved):
            if isinstance(result, Exception):
                log.error("sub_agent_solve[%s] raised: %s", t.id, result)
                results[t.id] = SubResult(
                    sub_task_id=t.id, section_text="",
                    confidence="low", coverage_status="empty",
                    degraded_reason="execution_error",
                )
            else:
                was_stale = t.id in results
                results[t.id] = result
                if result.degraded_reason == "research_budget_exhausted":
                    ctx.metrics["creative_stopped_by"] = "research_budget"
                if was_stale:
                    stale_reruns[t.id] += 1
                    log.info("solve_phase: task %s stale rerun #%d", t.id, stale_reruns[t.id])

    return results


def _needs_run(
    t: SubTask,
    results: dict[str, SubResult],
    shared_state: dict[str, Any],
    stale_reruns: Counter,
    cap: int,
) -> bool:
    """§9.3: Determine if a task needs to (re)run.

    Returns True if:
      - Never executed (not in results)
      - OR upstream produces changed (stale) and rerun cap not hit
    """
    if t.id not in results:
        return True

    if stale_reruns.get(t.id, 0) >= cap:
        return False  # Cap hit — keep existing result, let Reflect handle

    # Check if dependencies changed (stale)
    existing = results[t.id]
    for key in t.requires:
        if shared_state.get(key) != existing.dep_snapshot.get(key):
            return True  # Upstream changed → stale

    return False


def _deps_permanently_missing(
    t: SubTask,
    plan_tasks: list[SubTask],
    results: dict[str, SubResult],
    shared_state: dict[str, Any],
) -> bool:
    """§9.3: Check if a task's dependencies are permanently missing.

    A dependency is permanently missing if:
      - The producing task has finished (in results)
      - But the produced key is not in shared_state
    This means the upstream task failed to produce → downstream degrades.
    """
    for dep_key in t.requires:
        if dep_key in shared_state:
            continue  # Dependency available

        # Find which task produces this key
        producer = next((pt for pt in plan_tasks if dep_key in pt.produces), None)
        if producer is None:
            return True  # No producer → permanently missing

        # Is the producer done?
        if producer.id in results:
            prod_result = results[producer.id]
            if prod_result.coverage_status == "empty" or prod_result.degraded_reason:
                return True  # Producer finished but failed → permanently missing
            # Producer finished but key not written → extraction failed
            return True

    return False


# ── Helpers ─────────────────────────────────────────────────────────────

DAG_DECISION_SYSTEM = (
    "你是创意写作子任务的素材补检决策器。判断当前候选素材是否足以支撑该子任务要写的内容；\n"
    "不足则决定补充方式。工具只做收藏库内检索（换词重搜 / 评论向量补检 / 平台时间收紧），\n"
    "不补充收藏库外信息——外部事实由作答阶段的 Agent-Reach 工具循环补充。\n"
    "动作映射：\n"
    "- 候选已足够支撑子任务 → stop；\n"
    "- 素材 / 主题角度不足 → search(针对子任务主题的改写检索词)；\n"
    "- 正文检索多次未命中或需查评论线索 → tool: comment_search(query)；\n"
    "- 需按平台 / 时间收紧 → tool: filtered_search / temporal_search。\n"
    "输出格式（严格遵守）：只输出一行 JSON；action 只能是 stop / search / tool / batch；\n"
    "search 的 query 必须针对子任务主题改写，不得与已尝试检索词语义重复。\n"
    "工具调用同理：同一工具 + 同一检索词之前已调用过的不要重复调用（无新信息），换参数/词或直接 stop。\n"
    "可用工具：\n{tool_protocol}"
)


class _SharedRoundBudget:
    """请求级共享决策轮次池（组件化规格 §3.5）：跨 DAG 子任务共池扣减。"""

    __slots__ = ("max_rounds", "used")

    def __init__(self, max_rounds: int):
        self.max_rounds = int(max_rounds)
        self.used = 0

    def remaining(self) -> int:
        return max(0, int(self.max_rounds) - int(self.used))

    def consume(self, n: int = 1) -> None:
        self.used = int(self.used) + int(n)


def _dag_round_budget(ctx: Any) -> Any:
    """请求级共享轮次池：上限 = retrieval_loop.request_round_budget；
    挂 ctx.artifacts，全部子任务共池扣减。"""
    holder = getattr(ctx, "artifacts", None) or {}
    budget = holder.get("dag_round_budget")
    if budget is None:
        budget = _SharedRoundBudget(
            max_rounds=int(get_config().retrieval_loop.request_round_budget))
        holder["dag_round_budget"] = budget
    return budget


def _dag_subtask_round_cap(ctx: Any, loop_cfg: Any) -> int:
    """每子任务本地上限 = 请求级共享池 ÷ section 数（均匀）；未记录总数则退回池大小。"""
    _total = int(getattr(ctx, "artifacts", {}).get("dag_subtask_total", 0) or 0)
    _pool = int(loop_cfg.request_round_budget)
    if _total > 0:
        return max(1, _pool // _total)
    return _pool


async def _retrieve_for_subtask(
    task: SubTask,
    query: str,
    ctx: Any,
):
    """Cross-task cached retrieval wrapper.

    The cache is scoped by canonical query + tenant/account/filter/schema, so
    identical plan or variant queries execute one retrieval only.
    """
    from omnibox_agent.services.response_runtime import retrieval_cache_key

    cfg = get_config()
    cache_key = retrieval_cache_key(
        query,
        user_id=(ctx.input or {}).get("user_id", ""),
        account_ids=(ctx.input or {}).get("account_ids", []) or [],
        filters=task.filters or {},
        schema=cfg.response_runtime.retrieval_cache_schema,
    )
    cache = ctx.artifacts.setdefault("creative_query_retrieval_cache", {})
    cached = cache.get(cache_key)
    if cached is not None:
        ctx.metrics["creative_retrieval_cache_hits"] = (
            int(ctx.metrics.get("creative_retrieval_cache_hits", 0)) + 1
        )
        return cached

    lock = ctx.artifacts.setdefault("creative_retrieval_locks", {}).setdefault(
        cache_key, asyncio.Lock(),
    )
    async with lock:
        cached = cache.get(cache_key)
        if cached is not None:
            ctx.metrics["creative_retrieval_cache_hits"] = (
                int(ctx.metrics.get("creative_retrieval_cache_hits", 0)) + 1
            )
            return cached
        retrieval = await _retrieve_for_subtask_uncached(task, query, ctx)
        cache[cache_key] = retrieval
        return retrieval


async def _retrieve_for_subtask_uncached(task: SubTask, query: str, ctx: Any):
    """三段式检索（组件化规格 §3.3）：粗召回 → 检索循环（多轮补检）→ finalize 收口。

    粗召回经 retrieve_candidates（无详情/精排/预算）；正文空时**确定性**先发一次
    comment_search（评论前置，不经决策、防 no_gain 短路）；随后 run_retrieval_loop
    多轮补检（phase=creative、DAG 决策 prompt、请求级共享轮次池）；finalize_retrieval
    收口并注入 creative fit_budget 参数（与旧 solve 内联 fit_budget 逐字节对齐）。
    """
    from omnibox_agent.agent.loop import run_blocking
    from omnibox_agent.models.query import QueryUnderstandingResult
    from omnibox_agent.agent.context import RetrievalOutput
    from omnibox_agent.services.ask_orchestrator import (
        finalize_retrieval,
        retrieve_candidates,
    )
    from omnibox_agent.services.retrieval_loop import (
        build_dag_decision_context,
        merged_items,
        new_loop_state,
        run_retrieval_loop,
    )
    from omnibox_agent.services.retrieval_tool_dispatcher import (
        dispatch_tool_batch,
        ensure_request_tool_budget,
    )

    cfg = get_config()
    user_id = ctx.input.get("user_id", "")
    account_ids = ctx.input.get("account_ids", []) or []
    retrieval_cfg = cfg.retrieval
    loop_cfg = cfg.retrieval_loop

    qu = QueryUnderstandingResult(
        resolved_query=query,
        embedding_query=query,
        keywords=query.split(),
    )

    # 一致性（P2 §17.2 审查项 ④）：会话指代查询被路由层注入 _conv_resolved_query，
    # 若不剥离，候选层会用旧消解词覆盖子任务 query。子任务 query 优先生效。
    ri = {"query": query, "favorite_only": True, "user_id": user_id,
          **( {"platform": task.filters.get("platform")} if task.filters.get("platform") else {})}
    ri.pop("_conv_resolved_query", None)

    # 1) 粗召回（候选层）——失败 → 空输出降级（对齐旧 retrieve_pipeline fail-open）
    pool = None
    try:
        pool = await run_blocking(
            retrieve_candidates, qu, account_ids, ri, retrieval_cfg)
        initial = list(pool.items or [])
    except Exception as e:
        log.warning("retrieve_for_subtask[%s]: candidate recall failed: %s", task.id, e)
        return RetrievalOutput()
    filtered_listing = bool((pool.recall_meta or {}).get("filtered_listing"))

    # 2) 评论确定性前置：正文空 → 代码直发 comment_search（不经决策，防 no_gain 短路）
    if not initial and not filtered_listing:
        try:
            _tb = ensure_request_tool_budget(ctx.artifacts)
            _comment_qu = (qu.model_copy(update={"platform": task.filters.get("platform")})
                           if task.filters.get("platform") else qu)
            _out = await dispatch_tool_batch(
                [{"tool": "comment_search", "args": {"query": query}}],
                base_qu=_comment_qu, account_ids=account_ids, request_input=ri,
                retrieval_cfg=retrieval_cfg, loop_cfg=loop_cfg,
                budget=_tb, phase="creative")
            if _out.candidate_items:
                initial = list(_out.candidate_items)
        except Exception as e:  # noqa: BLE001 —— 评论前置 best-effort
            log.warning("retrieve_for_subtask[%s]: comment pre-step failed: %s",
                        task.id, e)

    # 3) 检索循环（门对 DAG 恒真：最小 QU 无 COUNT/时间列举，补检与否由决策 stop 决定）
    loop_state = new_loop_state(
        qu, initial,
        max_additional_searches=(
            0 if filtered_listing else
            ensure_request_budget(ctx, cfg).clamp_additional_searches(
                _dag_subtask_round_cap(ctx, loop_cfg))
        ),
        initial_total_count=int((pool.recall_meta or {}).get("total_count", 0) or 0),
    )
    loop_state.tool_budget = ensure_request_tool_budget(ctx.artifacts)
    if filtered_listing:
        loop_state.stopped_by = "filtered_listing"
    else:
        try:
            await run_retrieval_loop(
                loop_state,
                account_ids=account_ids,
                request_input=dict(ctx.input or {}),
                retrieval_cfg=retrieval_cfg,
                loop_cfg=loop_cfg,
                decision_system=DAG_DECISION_SYSTEM,
                phase="creative",
                decision_ctx_builder=build_dag_decision_context,
                round_budget=_dag_round_budget(ctx),
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:  # noqa: BLE001 —— 循环 fail-open（对齐 QA fail-open）
            log.warning("retrieve_for_subtask[%s]: retrieval loop failed (fail-open): %s",
                        task.id, e)

    # 4) 收口：finalize（去重 → 重排 → 截断 → 一次详情 → 一次 fit_budget）
    #    fit_budget 注入 creative 参数（预算 12000 + top_k_complete=15 +
    #    est_keys=document→summary→title）：按实际注入的展开正文估算。
    try:
        effective = await run_blocking(
            finalize_retrieval,
            merged_items(loop_state), qu, account_ids,
            retrieval_cfg, cfg.generation,
            user_id=user_id,
            fit_budget_field="creative_context_token_budget",
            top_k_complete=15,
            est_keys=("document", "summary", "title"),
        )
    except Exception as e:
        log.warning("retrieve_for_subtask[%s]: finalize failed (fallback merged): %s",
                    task.id, e)
        effective = RetrievalOutput(fused_items=list(merged_items(loop_state)))

    # Ask 追踪：子任务检索（§4.4 task.retrieve）
    from omnibox_agent.agent.events import emit_trace
    emit_trace("task.retrieve", phase="creative", task_id=task.id, data={
        "task_type": task.type,
        "query": query[:200],
        "hit_count": len(effective.fused_items) if effective else 0,
        "coverage": "full" if (effective and effective.fused_items) else "empty",
    })
    return effective


def _assess_coverage(docs: list[dict]) -> str:
    """Rule-based coverage assessment (zero LLM).

    §9.4 ①: sufficient / sparse / empty based on hit count.
    Comment-only docs (is_comment_match — matched via comment vectors, no
    main/media evidence) can never reach "sufficient": comments are
    supplementary by design, so a section resting entirely on comment
    matches is at best "sparse".
    """
    if not docs:
        return "empty"
    if len(docs) >= 3:
        if any(not d.get("is_comment_match") for d in docs):
            return "sufficient"
        return "sparse"
    if len(docs) >= 1:
        return "sparse"
    return "empty"


def _build_section_prompt(
    task: SubTask,
    docs: list[dict],
    dep_snapshot: dict[str, Any],
    feedback: str = "",
    web_tools: bool = False,
) -> list[dict]:
    """Build the generation prompt for a section sub-task.

    §9.2: Prompt includes task constraints, dependency context, and
    asks for [PRODUCES] block if the task produces shared state.

    web_tools（三期 §5.2）：本次生成挂了 Agent-Reach 工具——规则 1 放宽
    为「检索结果 + 工具补充」，并追加外部信息规则（检索不足时主动调用并
    采纳、普通外链出处、禁用 content://、不得冒充收藏），保证工具结果
    被融入章节文本且带来源标注。
    """
    # Format retrieved context
    context_parts = []
    for i, d in enumerate(docs):
        title = str(d.get("title") or "")
        cid = d.get("content_id", "")

        # 评论补充命中：正文未直接匹配查询，仅评论区提及 — 标注可信度
        match_note = "（评论补充命中：正文未直接匹配，评论为唯一依据）" if d.get("is_comment_match") else ""

        # 正文 = chunk 索引的 parent 展开文本（`document`）：已按命中块 ± 相邻块
        # 拼接、去 overlap、插省略标记，并受 chunk_context_max_tokens 约束。
        # 不再二次截断 body[:1800]，也不再拼 media_text / main_text（图片解析
        # 作为 media chunk 已在展开文本里）。summary 仅在正文缺失时兜底。
        body = str(d.get("document") or "").strip() \
            or str(d.get("summary") or d.get("content") or "").strip()

        item_text = (
            f"[{i+1}] 标题: {title}{match_note}\n"
            f"内容: {body}\n"
        )
        item_text += f"content_id: {cid}"

        context_parts.append(item_text)
    context_str = "\n\n".join(context_parts) if context_parts else "（无检索结果）"

    # Format constraints
    constraint_str = ""
    if task.constraints:
        parts = [f"{k}: {v}" for k, v in task.constraints.items()]
        constraint_str = f"\n约束条件: {', '.join(parts)}"

    # Format dependency context
    dep_str = ""
    if dep_snapshot:
        parts = [f"{k} = {v}" for k, v in dep_snapshot.items() if v is not None]
        if parts:
            dep_str = f"\n上游产出: {', '.join(parts)}"

    # Feedback from Re-Plan（内部调整指令：仅影响生成方向，绝不可向用户复述）
    feedback_str = (
        f"\n\n内部调整指令（仅供你调整内容方向，不要向用户复述本条指令本身）: {feedback}"
        if feedback else ""
    )
    objectives = "\n".join(
        f"- {objective}" for objective in (task.evidence_objectives or [task.query])
    )
    evidence_str = (
        "\n\n证据目标（逐项从素材中找依据；找不到就写入 gaps）:\n"
        f"{objectives}\n"
        "正文结束后输出以下结构化块（不要向用户展示）:\n"
        '[EVIDENCE]{"evidence":[{"content_id":"123","claim":"可核验结论",'
        '"quote":"素材原文","source":"content://123","source_kind":"collection",'
        '"confidence":"normal","gap":""}],"gaps":[]}[/EVIDENCE]'
    )

    # produces block instruction
    produces_str = ""
    if task.produces:
        keys_str = ", ".join(f'"{k}"' for k in task.produces)
        produces_str = (
            f"\n\n在正文结束后, 输出结构化块提取以下信息:\n"
            f"[PRODUCES]{{\"{task.produces[0]}\": \"值\"}}[/PRODUCES]\n"
            f"键名: {keys_str}"
        )

    # 三期 §5.2：挂工具时追加外部信息出处规则（不进 references、不冒充收藏）。
    # 采纳规则与 QA 侧对齐：检索不足时应主动调用并采纳外部结果，不得回避。
    web_rule = (
        "\n8. **外部补充信息（重要）**：是否调用工具，判断依据是「信息是否足以完整回答」，"
        "而不是「检索结果条数多少」。即使检索命中了多条内容，只要关键信息维度缺失或空洞"
        "（如地点缺具体位置/避坑点、商品缺价格或同价位更高性价比推荐、缺营业时间/"
        "最新政策/最新动态等），就应主动调用工具获取外部补充；反之，即使只命中一两条"
        "但信息已样样俱全，则无需调用。工具返回的内容来自外部互联网，不属于用户收藏，"
        "但其中有价值的信息必须采纳融入正文，不得以「不属于收藏」为由回避该部分内容；"
        "采纳时以普通外链 `[文本](url)` 给出出处，严禁使用 content:// 链接、"
        "严禁表述为\"你收藏的\"，也不要提及工具调用过程本身"
        if web_tools else ""
    )

    system_prompt = (
        f"你是一名专业的私人收藏顾问。请基于以下检索结果，直接、自然地回应用户的查询。\n"
        f"主题: {task.id}\n"
        f"查询意图: {task.query}"
        f"{constraint_str}{dep_str}{feedback_str}\n\n"
        f"要求:\n"
        f"{'1. 只基于检索结果与工具返回的补充信息作答，不要编造未出现的信息' if web_tools else '1. 只基于检索结果作答，不要编造未出现的信息'}\n"
        f"2. 面向用户说话，直接给结论与内容，不要出现\"检索情况\"\"数据限制\"\""
        f"优化建议\"\"关键词\"等过程性、诊断性表述\n"
        f"3. **宽容匹配（重要）**：只要检索结果与主题沾边（哪怕不够精确、"
        f"不含用户要的具体子类），就必须基于现有结果给出实质内容，严禁只用"
        f"\"没有相关内容\"回避。若用户要的子类在收藏里没有、但存在主题相近的内容："
        f"先简要说明「收藏里没有精确的 X」，再**列出最接近的相关内容**（逐条引用，"
        f"用 content:// 超链接），并说明这些与用户要的差异，最后询问是否要看这些或"
        f"按这些展开。不要整段只写\"没有\"，要给出近邻兜底。若检索结果涵盖多个"
        f"方面，尽量全面呈现\n"
        f"4. 标记为『评论补充命中』的条目仅凭评论区命中，正文可能未直接涉及该主题；"
        f"引用时须以正文/摘要为准，评论信息只能作为辅助线索，不得当作条目正文内容描述\n"
        f"5. 内容连贯，言之有物{evidence_str}{produces_str}\n"
        f"6. **超链接规则（重要）**：当你在回答中提到具体的收藏条目时，必须使用 Markdown 超链接格式：\n"
        f"   `[条目标题](content://条目的content_id)`\n"
        f"   例如：`[收藏条目标题](content://123)` — 用户点击即可跳转到该条目详情页\n"
        f"   注意：content_id 已在上方每个条目中标注，请使用真实的 content_id 值\n"
        f"   对于非收藏条目的普通链接（如外部网址），仍使用 `[文本](url)` 格式\n"
        f"7. **Markdown 格式（重要）**：章节内容使用 Markdown 结构化输出——可用标题、"
        f"加粗、列表（`-` 或 `1.`）组织内容，让用户易于扫读。列表项中提到收藏条目时"
        f"同样使用 `[标题](content://id)` 超链接格式。"
        f"{web_rule}"
    )

    return [
        {"role": "system", "content": system_prompt},
        {"role": "user", "content": f"检索结果:\n{context_str}\n\n请撰写章节内容。"},
    ]
