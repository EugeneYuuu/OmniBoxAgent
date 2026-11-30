"""AskAgent pipeline steps (v4.1).

Steps: Parse → Guard → Retrieve → Gate → Reason → Act(streaming) → done

各 Step 被 LangGraph QA 子图（graph_qa.py）的节点按需实例化并执行。
生产路径全流式：act_node 内直接调 stream_chat 逐 token 输出；
done 事件由 stream_pipeline handler 组装。
"""

from __future__ import annotations

import asyncio
import logging
import re
from typing import Any, TYPE_CHECKING

from omnibox_agent.agent.base import Agent, AgentMeta
from omnibox_agent.agent.context import (
    AgentContext,
    RetrievalOutput,
    ReasoningOutput,
)
from omnibox_agent.agent.loop import (
    PipelineStep,
    PipelineAborted,
    run_blocking,
)

if TYPE_CHECKING:
    from omnibox_agent.core.config import Config

log = logging.getLogger(__name__)


# ---- Step 1: Parse (Query Understanding) ----

class ParseStep(PipelineStep):
    """Run query understanding (LLM or rule-based). Non-critical.

    Writes ctx.artifacts["perception"] -> QueryUnderstandingResult.
    """

    async def execute(self, ctx: AgentContext) -> None:
        from omnibox_agent.services.query_understanding import parse_query
        from omnibox_agent.models.query import QueryUnderstandingResult

        query = ctx.input.get("query", "")
        history = ctx.input.get("history", [])

        # 阶段一 · 统一意图识别器（§12.2 #4）：request_input["_unified_intent"]
        # 携带识别器产出的 slots（14 字段 QU 槽位）。合法则直接据此构造
        # perception，跳过单独的 parse_query LLM 调用（slots 已由识别器 L3 合并
        # QU 产出，等价现状）；缺失/非法则回退下方原逻辑，保证不回归。
        ui = ctx.input.get("_unified_intent")
        if ui is not None and getattr(ui, "slots", None) is not None:
            try:
                result = ui.slots.model_copy(deep=True)
                # 会话指代消解词兼容键优先（router 回填的 _conv_resolved_query）
                conv_resolved = (ctx.input.get("_conv_resolved_query") or "").strip()
                if conv_resolved:
                    result.resolved_query = conv_resolved
                    result.embedding_query = _clean_for_embedding(conv_resolved)
                    result.keywords = _extract_keywords(conv_resolved)
                    result.explicit_limit = True
                # §12.2 长期记忆 QU 先验（只填空值字段，同现状）
                try:
                    prior = (ctx.input.get("long_term") or {}).get("qu_prior") or {}
                    if prior.get("platform") and not (result.platform or "").strip():
                        result.platform = prior["platform"]
                    if prior.get("classify_by") and not (result.classify_by or "").strip():
                        result.classify_by = prior["classify_by"]
                except Exception as e:
                    log.debug("QU prior fill skipped: %s", e)
                ctx.artifacts["perception"] = result
                log.info("ParseStep: perception from unified intent slots (route=%s)", ui.route.value)
                return
            except Exception as e:
                log.warning("ParseStep: unified slots invalid, falling back to parse_query: %s", e)

        # R10：会话指代查询的 LLM 消解词（如「第三点有哪些推荐的」→「AI/职场
        # 相关收藏推荐」）——QU 的规则消解解不开编号/指代，直接用消解词构建
        # perception，让整条 simple 链路（检索/Gate/回答）都基于消解后的语义。
        # explicit_limit=True：这是明确的单主题检索（用户索要该主题的条目），
        # 不是聚合/分析查询——必须让 Gate 走相关性过滤，避免「相关收藏推荐」
        # 这类词触发 unbounded skip 导致全部候选混入（美食/旅行带偏回答）。
        conv_resolved = (ctx.input.get("_conv_resolved_query") or "").strip()
        if conv_resolved:
            result = QueryUnderstandingResult(
                keywords=_extract_keywords(conv_resolved),
                resolved_query=conv_resolved,
                embedding_query=_clean_for_embedding(conv_resolved),
                explicit_limit=True,
            )
            ctx.artifacts["perception"] = result
            log.info("ParseStep: using conversation-resolved query: %s", conv_resolved[:60])
            return

        try:
            result = await parse_query(query, history)
        except Exception as e:
            log.warning("ParseStep failed: %s, using rule fallback", e)
            # Build a minimal fallback result
            result = QueryUnderstandingResult(
                keywords=_extract_keywords(query),
                resolved_query=query,
                embedding_query=_clean_for_embedding(query),
            )

        # §12.2 长期记忆 QU 先验：QU 显式判定 > 用户 query 显式指定 > 偏好先验。
        # 只填空值（本次未被显式指定的字段）；recall 侧已保证 query 文本含
        # 平台名时不下发 platform 先验（双保险）。不改 parse_query 签名。
        try:
            prior = (ctx.input.get("long_term") or {}).get("qu_prior") or {}
            if prior.get("platform") and not (result.platform or "").strip():
                result.platform = prior["platform"]
            if prior.get("classify_by") and not (result.classify_by or "").strip():
                result.classify_by = prior["classify_by"]
        except Exception as e:
            log.debug("QU prior fill skipped: %s", e)

        ctx.artifacts["perception"] = result


# ---- Step 2: Guard ----

class GuardStep(PipelineStep):
    """Authorization / pre-flight check. Critical.

    Reads account_ids from ctx.input（路由层统一鉴权注入）; 未注入时
    （旁路调用方如 eval/脚本）回退自行解析。无账号: PipelineAborted(code="guard")。
    """

    def __init__(self):
        super().__init__(name="GuardStep", critical=True)

    async def execute(self, ctx: AgentContext) -> None:
        # 统一鉴权：优先读路由层注入的 account_ids（ask.py）。若未注入（键不存在，
        # 即 eval/脚本/测试等绕过路由层、直接进 QA 图的调用方），回退自行解析，
        # 保持向后兼容——这些调用方只注入了 user_id。
        account_ids = ctx.input.get("account_ids")
        if account_ids is None:
            from omnibox_agent.services.retrieval_store import get_account_ids
            account_ids = await run_blocking(get_account_ids, ctx.input.get("user_id", ""))
        account_ids = account_ids or []

        if not account_ids:
            raise PipelineAborted("No authorized accounts", code="guard")

        ctx.artifacts["guard"] = {"account_ids": account_ids}


# ---- Step 3: Retrieve ----

class RetrieveStep(PipelineStep):
    """有界迭代检索循环编排器（三阶段方案 P0 §6）。图结构不变，全在节点内。

    Reads: ctx.artifacts["perception"], ctx.artifacts["guard"]
    Writes: ctx.artifacts["retrieval"] -> RetrievalOutput（收口后 effective），
            ctx.artifacts["retrieval_loop"] -> RetrievalLoopState（循环指标）

    候选层（retrieve_candidates）→ 质量门（loop_gate_hit，纯计算）→
    循环（run_retrieval_loop，未命中/LLM stop 零检索）→ 收口层
    （finalize_retrieval：去重/全局重排/截断/一次详情/一次 fit_budget）。
    fit_budget 全请求唯一一次，归收口层（验收 #4/#13），本步骤不再内联。
    仍保留 _rewritten_query 的防御性读取（gate rewrite 的历史遗留协议，
    当前 ask 管线无人写入，保留以兼容外部调用方）。
    """

    def __init__(self, config: Config):
        super().__init__(name="RetrieveStep", critical=False)
        self._config = config

    async def execute(self, ctx: AgentContext) -> None:
        from omnibox_agent.services.ask_orchestrator import (
            finalize_retrieval,
            retrieve_candidates,
        )
        from omnibox_agent.services.retrieval_loop import (
            loop_gate_hit,
            merged_items,
            new_loop_state,
            run_retrieval_loop,
        )
        from omnibox_agent.services.multi_query_retrieval import retrieve_many
        from omnibox_agent.services.query_planner import build_query_plan

        perception = ctx.artifacts.get("perception")
        # Defensive: if ParseStep failed non-critically and never wrote a
        # perception artifact, build a minimal default so retrieval (and the
        # downstream ReasonStep) never receive None.
        if perception is None:
            from omnibox_agent.models.query import QueryUnderstandingResult
            perception = QueryUnderstandingResult(
                resolved_query=ctx.input.get("query", "") or "",
            )
            ctx.artifacts["perception"] = perception

        # v4.1: Check for rewritten query from gate
        rewritten_query = ctx.input.pop("_rewritten_query", None)
        if rewritten_query:
            # Update perception with rewritten query for this retrieval pass
            from omnibox_agent.models.query import QueryUnderstandingResult
            perception = QueryUnderstandingResult(
                resolved_query=rewritten_query,
                embedding_query=rewritten_query,
                keywords=perception.keywords if perception else [],
                intent=perception.intent if perception else None,
                tags=perception.tags if perception else [],
                platform=perception.platform if perception else None,
                author=perception.author if perception else None,
                content_kind=perception.content_kind if perception else None,
                entities=list(perception.entities) if perception else [],
                required_aspects=list(perception.required_aspects) if perception else [],
                subqueries=list(perception.subqueries) if perception else [],
                time_range_start=perception.time_range_start if perception else None,
                time_range_end=perception.time_range_end if perception else None,
                recency=perception.recency if perception else False,
                # 重建时保留原始范围标记：EXIST_CHECK/COUNT/时间窗的有界语义
                # 不能被 rewrite 悄悄重置回 unbounded（否则 gate 又会跳过判断）。
                explicit_limit=perception.explicit_limit if perception else False,
            )
            ctx.artifacts["perception"] = perception
            log.info("RetrieveStep: using rewritten query: %s", rewritten_query[:50])

        guard = ctx.artifacts.get("guard", {})
        account_ids = guard.get("account_ids", [])
        loop_cfg = self._config.retrieval_loop

        from omnibox_agent.models.query import Intent
        if perception.intent == Intent.COUNT:
            from omnibox_agent.services.ask_orchestrator import _meaningful_keywords
            from omnibox_agent.services.retrieval_store import count_with_filters_checked

            count_result = await run_blocking(
                count_with_filters_checked,
                account_ids=account_ids,
                time_start=perception.time_range_start,
                time_end=perception.time_range_end,
                platform=perception.platform,
                favorite_only=bool(ctx.input.get("favorite_only", True)),
                keywords=_meaningful_keywords(perception) or None,
                author=perception.author,
                content_kind=perception.content_kind,
            )
            if not count_result.ok:
                raise PipelineAborted("Count unavailable", code="count")

            loop_state = new_loop_state(
                perception,
                [],
                max_additional_searches=loop_cfg.max_additional_searches,
                initial_total_count=count_result.total,
            )
            loop_state.stopped_by = "count_fast_path"
            effective = RetrievalOutput(
                total_count=count_result.total,
                platform_dist=count_result.platform_dist,
            )
            ctx.artifacts["retrieval"] = effective
            ctx.artifacts["retrieval_loop"] = loop_state
            ctx.flags["count_fast_path"] = True
            ctx.metrics["retrieval_filters"] = {
                "platform": perception.platform,
                "time_start": (perception.time_range_start.isoformat()
                               if perception.time_range_start else None),
                "time_end": (perception.time_range_end.isoformat()
                             if perception.time_range_end else None),
                "filtered_total": count_result.total,
                "fast_path": "count",
            }
            from omnibox_agent.agent.events import emit_trace
            emit_trace("qa.count_fast_path", phase="qa", data={
                "total": count_result.total,
                "platforms": count_result.platform_dist,
            })
            emit_trace("qa.retrieve", phase="qa", data={
                "hit_count": 0,
                "top_k": 0,
                "platforms": count_result.platform_dist,
                "fast_path": True,
            })
            return

        # 候选层：单查询粗召回 + 评论补充 + RRF + 排序（无详情/精排/预算）。
        # 多路召回不是前置工序：欠召回由质量门 → 循环补检承接（§6/§7），
        # 并行多池由 DAG variant（§15.1）与 P2 批次工具按需发起。
        # 失败（含 ExecutorBusyError）→ 空候选 + retrieval_degraded 可观测
        # 降级（对齐原静默降级，但挂 flag 供 done metadata 观测，§10/#12）。
        pool = None
        try:
            plan = build_query_plan(
                perception,
                ctx.input.get("query", "") or perception.resolved_query,
                max_queries=int(self._config.query_decomposition.max_subqueries),
            )
            if plan.eligible:
                ctx.metrics["retrieval_plan"] = {
                    "queries": [item.query for item in plan.subqueries],
                }
                pool = await retrieve_many(
                    perception,
                    plan,
                    account_ids,
                    ctx.input,
                    self._config.retrieval,
                )
            else:
                pool = await run_blocking(
                    retrieve_candidates,
                    perception,
                    account_ids,
                    ctx.input,
                    self._config.retrieval,
                )
        except Exception as e:
            log.warning("RetrieveStep: retrieve_candidates failed: %s", e)
            ctx.flags["retrieval_degraded"] = True

        items = list(pool.items) if pool else []
        recall_meta = pool.recall_meta if pool else {}
        if recall_meta.get("retrieval_warning"):
            warning = str(recall_meta["retrieval_warning"])
            ctx.metrics["retrieval_warning"] = warning
            ctx.flags[f"retrieval_warning:{warning}"] = True
            if warning in ("vector_failed_sparse_empty", "vector_index_empty"):
                ctx.flags["retrieval_degraded"] = True
        ctx.metrics["retrieval_channels"] = {
            name: len(recall_meta.get(f"{name}_ids") or [])
            for name in ("vec", "bm25", "entity", "graph", "profile")
        }

        # 有界迭代检索循环（§7）：质量门纯计算决定是否进入；进入 ≠ 补检
        # （LLM stop/no_gain 零检索）。终止优先级与 deadline 由循环内保证。
        loop_state = new_loop_state(
            perception,
            items,
            max_additional_searches=(
                ctx.artifacts["response_budget"].clamp_additional_searches(
                    loop_cfg.max_additional_searches)
                if ctx.artifacts.get("response_budget") is not None
                else loop_cfg.max_additional_searches
            ),
            initial_total_count=int(recall_meta.get("total_count", 0) or 0),
        )
        # P2 §17.1：请求级工具预算挂载 ctx.artifacts（与 DAG 补检共享口径）
        from omnibox_agent.services.retrieval_tool_dispatcher import (
            ensure_request_tool_budget)
        loop_state.tool_budget = ensure_request_tool_budget(ctx.artifacts)
        gate_hit, _gate_reason = loop_gate_hit(
            items, perception, loop_cfg,
            degraded=bool(ctx.flags.get("retrieval_degraded")),
        )
        if recall_meta.get("filtered_listing"):
            gate_hit = False
            loop_state.stopped_by = "filtered_listing"
        if gate_hit:
            try:
                await run_retrieval_loop(
                    loop_state,
                    account_ids=account_ids,
                    request_input=ctx.input,
                    retrieval_cfg=self._config.retrieval,
                    loop_cfg=loop_cfg,
                    progress_cb=ctx.input.get("progress_cb"),
                )
            except asyncio.CancelledError:
                raise
            except Exception as e:
                log.warning("RetrieveStep: retrieval loop failed (fail-open): %s", e)

        # 收口层：去重 → 唯一一次全局重排 → 截断 → 一次详情 → 一次
        # fit_budget（原内联收口迁入此处，全请求唯一一次，验收 #4/#13）。
        # 失败 fail-open：退回当前合并候选的轻量收口，绝不阻断下游。
        try:
            effective = await run_blocking(
                finalize_retrieval,
                merged_items(loop_state),
                perception,
                account_ids,
                self._config.retrieval,
                self._config.generation,
                initial_total_count=loop_state.initial_total_count,
                limit_count=recall_meta.get("limit_count"),
                user_id=ctx.input.get("user_id", "") or "",
            )
        except asyncio.CancelledError:
            raise
        except Exception as e:
            log.warning("RetrieveStep: finalize failed (fail-open): %s", e)
            ctx.flags["retrieval_degraded"] = True
            effective = RetrievalOutput(fused_items=merged_items(loop_state))

        ctx.artifacts["retrieval"] = effective
        ctx.artifacts["retrieval_loop"] = loop_state
        ctx.metrics["retrieval_filters"] = {
            **(recall_meta.get("applied_filters") or {}),
            "filtered_total": effective.total_count,
            "fast_path": "filtered_listing" if recall_meta.get("filtered_listing") else "",
        }
        # P2 §19：话题检索记忆（收口成功后记录，best-effort；只作提示/微调，
        # 永不进入 fused_items/references）
        try:
            from omnibox_agent.services.retrieval_memory import record_topic
            record_topic(
                ctx.input.get("user_id", ""),
                perception.resolved_query or ctx.input.get("query", ""),
                [it.get("content_id") for it in effective.fused_items],
            )
        except Exception:  # noqa: BLE001 —— 记忆 best-effort
            pass


# ---- Step 4: Reason (Prompt building) ----

class ReasonStep(PipelineStep):
    """Build system prompt and messages. Non-critical.

    Reads: ctx.artifacts["perception"], ctx.artifacts["retrieval"]
    Writes: ctx.artifacts["reasoning"] -> ReasoningOutput
    """

    async def execute(self, ctx: AgentContext) -> None:
        # 二期 3.2：prompt 组装收敛 services/context_builder.py（逐字节等价，
        # golden 见 tests/test_context_builder_golden.py）
        from omnibox_agent.services.context_builder import build_qa_messages
        from omnibox_agent.models.query import QueryUnderstandingResult

        perception = ctx.artifacts.get("perception")
        query = ctx.input.get("query", "")

        # Default perception if missing
        if perception is None:
            perception = QueryUnderstandingResult(resolved_query=query)

        # Agent-Reach 启用时放宽「严格基于收藏库」口径——否则作答模型会
        # 把工具返回的外部结果当「不属于收藏库」丢弃，改答「未找到」。
        web_tools = False
        try:
            from omnibox_agent.core.config import get_config
            from omnibox_agent.services.agent_reach_tools import (
                agent_reach_configured)
            web_tools = agent_reach_configured(get_config())
        except Exception:
            pass

        system_prompt, messages = build_qa_messages(ctx, web_tools=web_tools)

        ctx.artifacts["reasoning"] = ReasoningOutput(
            system_prompt=system_prompt,
            messages=messages,
            intent=perception.intent.value if perception else "",
        )


# ---- Fallback helpers ----


def _fallback_answer(
    qu_result: Any,
    top_items: list[dict],
    content_map: dict,
    total_count: int,
) -> str:
    """Rule-based fallback answer when LLM is unavailable."""
    from omnibox_agent.models.query import Intent

    intent = qu_result.intent if qu_result else Intent.SEARCH_AND_SUMMARIZE

    if intent == Intent.COUNT:
        return f"你的收藏库中共有 {total_count} 条相关内容。"

    if intent == Intent.EXIST_CHECK:
        if total_count > 0:
            items_info = []
            for item in top_items[:3]:
                detail = content_map.get(item.get("content_id"), {})
                cid = item.get("content_id")
                title = detail.get("title", "无标题")
                items_info.append(f"[{title}](content://{cid})")
            return f"是的，你的收藏中有相关内容，比如：{'、'.join(items_info)}。"
        return "未在你的收藏中找到相关内容。"

    if not top_items:
        return "未在你的收藏中找到相关内容，建议换个问法或添加更多收藏。"

    items_info = []
    for item in top_items[:5]:
        detail = content_map.get(item.get("content_id"), {})
        cid = item.get("content_id")
        title = detail.get("title", "无标题")
        items_info.append(f"- [{title}](content://{cid})")

    title_str = "\n".join(items_info)
    return f"根据你的收藏库，找到了 {total_count} 条相关内容，其中最相关的是：\n{title_str}"


# ---- Keyword extraction (for parse fallback) ----


def _extract_keywords(query: str) -> list[str]:
    """Extract keywords from query for search."""
    stop_words = {
        "的", "了", "在", "是", "我", "有", "和", "就", "不",
        "这", "那", "吗", "呢", "啊", "吧", "请", "帮", "让",
        "可以", "能", "会", "要", "想", "有没有", "告诉我",
        "收藏", "什么", "怎么", "哪些", "那个", "这个",
        "最近", "最新", "关于",
    }
    try:
        import jieba
        words = list(jieba.cut(query.strip()))
    except Exception:
        cleaned = re.sub(r"[^\w\s]", " ", query)
        words = cleaned.split()

    keywords = []
    seen = set()
    for w in words:
        w = w.strip()
        if len(w) < 2 or w.lower() in stop_words or w in seen:
            continue
        seen.add(w)
        keywords.append(w)
        if len(keywords) >= 5:
            break
    return keywords


def _clean_for_embedding(query: str) -> str:
    """Clean query for embedding: remove function words."""
    patterns = [
        r"帮我找(下|一下)?",
        r"(请)?帮我(搜索|查找|检索|看看?|找下)",
        r"有没有(关于)?",
        r"是否(有|存在)?",
        r"我(想|要)知道",
        r"告诉我",
        r"收藏的?",
        r"有哪些",
        r"几个",
        r"多少",
        r"相关的?",
    ]
    cleaned = query
    for p in patterns:
        cleaned = re.sub(p, "", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned if cleaned else query


# ---- AskAgent factory ----


def create_ask_agent(config: Config, mcp_registry=None) -> Agent:
    """Create an AskAgent registration entry.

    QA 编排由 LangGraph 子图 run_qa_graph 接管，Agent 实例仅用于
    harness 注册（健康检查 + 路由存在性判断）。各 Step 类由 graph
    节点按需实例化，此处不再预构造 steps 列表。
    """
    return Agent(
        meta=AgentMeta(
            name="ask",
            description="Ask Agent: natural language Q&A over user's personal collection (v4.1)",
            capabilities=["search", "summarize", "qa", "gate", "refine"],
        ),
        config=config,
    )
