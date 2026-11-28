"""LLM 适配边界。

传输在 services/llm_transport.py（统一入口 + 事件协议 + 翻译器）。本模块
保持业务函数签名（generate / stream_chat / _call_llm / call_with_tools）
与异常语义（R2：翻译器 ERROR 事件在此转回异常，调用方 except 链不变）。

端点口径：所有调用默认走平台统一配置（cfg.default_llm）；ai_config 仅作
平台级覆盖入口（意图 L2 小模型 / 技能选择器等系统配置），不再承载用户
自有 key。未配置统一 key 时抛 RuntimeError（兜底关闭）。

其余约束：
  - connect 10s fast-fail、无读写超时（R6，见 llm_transport）
  - max_retries=0（P3，SDK 层）；瞬态错误的有界重试在边界层做——
    stream_chat_with_tools 内置 Pi 式瞬态重试（分类 + 指数退避，
    仅未向用户推过任何内容时生效），见该函数契约
  - 思考开关统一经 apply_thinking（ThinkingLevel + 思考预算）
  - Ask 追踪（incr_llm 于每次真实 LLM 调用）

reasoning：thinking 增量经 reasoning_cb 外推（async (str) -> None），
None 时零行为变更；no_thinking 调用模型无思考输出，自然零回调。
"""

from __future__ import annotations

import asyncio
import logging
import re
from dataclasses import dataclass, field
from typing import Any, AsyncIterator, Callable

from omnibox_agent.core.config import get_config
from omnibox_agent.core.llm_failure import classify_llm_failure
from omnibox_agent.core.llm_types import (
    LLMEvent,
    LLMEventType,
    ThinkingLevel,
)
from omnibox_agent.services.llm_failover import (
    TRIPPING_CODES,
    last_failure,
    note_failure,
    note_success,
    primary_down,
)
from omnibox_agent.services.llm_transport import (
    ModelEndpoint,
    StreamOptions,
    endpoint_from_config,
    stream_completion,
)

log = logging.getLogger(__name__)

# reasoning 回调：async (delta: str) -> None；同步可调用（返回值被忽略）亦可
ReasoningCallback = Callable[[str], Any]


async def _notify(cb: ReasoningCallback, delta: str) -> None:
    """推 reasoning 增量：async cb 直接 await；同步 cb（如 list.append）直接调用。"""
    result = cb(delta)
    if result is not None and hasattr(result, "__await__"):
        await result


@dataclass
class LLMReply:
    """Structured LLM response with optional tool calls."""
    text: str = ""
    tool_calls: list[dict] = field(default_factory=list)
    # tool_calls 元素：{"id", "name", "arguments"(JSON 字符串)}


class ToolRejectError(Exception):
    """模型拒绝 tools/tool_choice（400/422）。

    call_with_tools(on_reject="raise") 时抛出，调用方捕获后降级。
    """

    def __init__(self, status_code: int, message: str = ""):
        super().__init__(f"model rejected tools (status={status_code}): {message}")
        self.status_code = status_code


# ── Pi 式瞬态错误分类（对齐 PiAgent ai/utils/retry.ts） ────────────────
# 可重试 = 供应商/网络瞬态故障（限流、5xx、连接/超时、流中断）；
# 确定性错误（配额/计费/鉴权/参数）立即失败，重试只会白等。

# 配额/计费类文案（含 429 包装的账号限额）——对齐 Pi NON_RETRYABLE 模式
_NON_RETRYABLE_MSG = re.compile(
    r"insufficient[_ ]quota|out of budget|quota exceeded|billing|"
    r"usage limit|余额不足|配额不足|欠费|账户.{0,4}限额",
    re.IGNORECASE)

_RETRYABLE_STATUS = frozenset({408, 425, 429, 500, 502, 503, 504, 524})


def _is_transient_llm_error(e: BaseException) -> bool:
    """判断一次失败的 LLM 调用是否为可重试的瞬态错误。

    三级判定（对齐 Pi isRetryableAssistantError）：
      1. 错误文案命中配额/计费模式 → 不可重试（即便是 429）；
      2. 带 status_code（openai.APIStatusError 系）→ 看重试状态集；
      3. 无状态码 → 连接/超时类异常（APIConnectionError / httpx 传输层）可重试。
    """
    if _NON_RETRYABLE_MSG.search(str(e)):
        return False
    status = getattr(e, "status_code", None)
    if status is not None:
        try:
            return int(status) in _RETRYABLE_STATUS
        except (TypeError, ValueError):
            return False
    import httpx
    from openai import APIConnectionError
    return isinstance(e, (APIConnectionError,          # 含 APITimeoutError
                          httpx.TimeoutException, httpx.NetworkError,
                          httpx.RemoteProtocolError,
                          TimeoutError, ConnectionError))


# ── Metrics ─────────────────────────────────────────────────────────────

def _incr_llm() -> None:
    """Ask 追踪：llm 只读计数器 +1（无活跃 recorder 时 no-op）。"""
    from omnibox_agent.core.trace_recorder import incr_llm
    incr_llm()


# ── 内部：端点解析 / 事件流 → 边界语义 ─────────────────────────────────

def _primary_endpoint(ai_config: dict | None) -> ModelEndpoint:
    cfg = get_config()
    endpoint = endpoint_from_config(
        ai_config,
        default_base_url=cfg.default_llm.base_url,
        default_model=cfg.default_llm.model,
    )
    if not endpoint.api_key:
        endpoint.api_key = cfg.default_llm.api_key
    if not endpoint.api_key:
        raise RuntimeError("平台未配置统一 LLM API Key，无法完成任务")
    return endpoint


def _fallback_endpoint() -> ModelEndpoint | None:
    """备用端点；未配置返回 None（回落关闭）。"""
    fb = get_config().fallback_llm
    if not fb.configured:
        return None
    return ModelEndpoint(base_url=fb.base_url, model=fb.model,
                         api_key=fb.api_key)


def _user_supplied(ai_config: dict | None) -> bool:
    """调用方钉住了端点（自带 key 或指定 model/baseUrl）→ 平台不接管。

    两个理由：用户自带 key 时换供应商会记到别人的账上；意图 L2 / 技能
    选择器指定的小模型是**语义要求**（要快、要便宜），换成备用大模型
    比失败更糟。
    """
    cfg = ai_config or {}
    return bool(cfg.get("apiKey") or cfg.get("modelName") or cfg.get("baseUrl"))


def _resolve_endpoint(ai_config: dict | None) -> ModelEndpoint:
    """统一端点：ai_config（平台级覆盖）优先，缺省回退平台统一配置。

    主端点处于熔断期（见 services.llm_failover）且已配置备用端点时直接
    给出备用端点——这类故障（欠费/鉴权/端点下线）不会自愈，重试无用。
    """
    endpoint = _primary_endpoint(ai_config)
    if _user_supplied(ai_config):
        return endpoint
    if primary_down():
        fb = _fallback_endpoint()
        if fb is not None:
            prev = last_failure()
            log.warning("LLM primary down (%s); routing to fallback %s",
                        prev.code if prev else "unknown", fb.model)
            return fb
    return endpoint


def _endpoint_chain(ai_config: dict | None) -> list[ModelEndpoint]:
    """按优先级排列的候选端点：主端点 → 备用端点（未配置/自带则仅一项）。"""
    first = _resolve_endpoint(ai_config)
    if _user_supplied(ai_config):
        return [first]
    fb = _fallback_endpoint()
    if fb is None or (fb.base_url == first.base_url and fb.model == first.model):
        return [first]
    return [first, fb]


def _options(
    temperature: float,
    max_tokens: int,
    no_thinking: bool,
    thinking_budget: int | None = None,
    response_format: dict | None = None,
    tools: list[dict] | None = None,
    tool_choice: dict | str | None = None,
) -> StreamOptions:
    return StreamOptions(
        temperature=temperature, max_tokens=max_tokens,
        thinking=ThinkingLevel.OFF if no_thinking else ThinkingLevel.DEFAULT,
        thinking_budget=thinking_budget,
        response_format=response_format,
        tools=tools, tool_choice=tool_choice if tools else None,
    )


def _is_primary(endpoint: ModelEndpoint) -> bool:
    """端点是否就是配置里的主端点（决定是否解除熔断）。"""
    cfg = get_config().default_llm
    return (endpoint.base_url == cfg.base_url and endpoint.model == cfg.model)


def _note_outcome(endpoint: ModelEndpoint, exc: BaseException | None):
    """统一收口：成功则（仅主端点）解除熔断，失败则记录并可能熔断。

    备用端点成功**不能**解除熔断——否则下次调用又撞回坏掉的主端点，
    变成每请求多打一次必失败的上游。

    非主端点（备用 / 钉住的 L2 小模型）既不熔断也不解锁：L2 模型挂掉
    不该让平台主端点被判定为不可用。
    """
    if not _is_primary(endpoint):
        return classify_llm_failure(exc) if exc is not None else None
    if exc is None:
        note_success()
        return None
    return note_failure(exc, provider=endpoint.base_url,
                        cooldown_s=get_config().fallback_llm.cooldown_s)


async def _drive_with_failover(
    ai_config: dict | None,
    messages: list[dict],
    options: StreamOptions,
    *,
    reasoning_cb: ReasoningCallback | None = None,
) -> tuple[str, str, list[dict]]:
    """_drive + 端点回落（契约同 stream_chat）。

    思考帧已推过就不再回落：重跑会让同一段思考在用户侧出现两次。
    """
    pushed_thinking = False

    async def _cb(delta: str) -> None:
        nonlocal pushed_thinking
        pushed_thinking = True
        assert reasoning_cb is not None
        await _notify(reasoning_cb, delta)

    chain = _endpoint_chain(ai_config)
    for idx, endpoint in enumerate(chain):
        last = idx + 1 == len(chain)
        try:
            _incr_llm()
            out = await _drive(endpoint, messages, options,
                               reasoning_cb=_cb if reasoning_cb else None)
            _note_outcome(endpoint, None)
            return out
        except Exception as e:
            failure = _note_outcome(endpoint, e)
            if last or pushed_thinking:
                raise
            log.warning("LLM call failed on %s [%s: %s]; failing over to %s",
                        endpoint.model, failure.code, failure.detail,
                        chain[idx + 1].model)
    raise RuntimeError("LLM endpoint chain exhausted")   # pragma: no cover


async def _drive(
    endpoint: ModelEndpoint,
    messages: list[dict],
    options: StreamOptions,
    *,
    reasoning_cb: ReasoningCallback | None = None,
) -> tuple[str, str, list[dict]]:
    """跑完一次事件流：聚合 text/thinking，返回 (text, thinking, tool_calls)。

    R2 适配：ERROR 事件 → 重新 raise 原始异常（保持调用方 except 链）。
    thinking 增量实时推 reasoning_cb（无 cb 时跳过，零开销差异）。
    """
    text_parts: list[str] = []
    thinking_parts: list[str] = []
    tool_calls: list[dict] = []
    async for ev in stream_completion(endpoint, messages, options):
        if ev.type is LLMEventType.TEXT_DELTA:
            text_parts.append(ev.delta)
        elif ev.type is LLMEventType.THINKING_DELTA:
            thinking_parts.append(ev.delta)
            if reasoning_cb is not None:
                await _notify(reasoning_cb, ev.delta)
        elif ev.type is LLMEventType.TOOLCALL_END:
            for tc in ev.tool_calls:
                tool_calls.append(_openai_to_reply_tc(tc))
        elif ev.type is LLMEventType.ERROR:
            assert ev.error is not None
            raise ev.error
    return "".join(text_parts), "".join(thinking_parts), tool_calls


def _openai_to_reply_tc(tc: dict) -> dict:
    """OpenAI tool_calls 元素 → LLMReply.tool_calls 元素（旧形状）。"""
    fn = tc.get("function", {})
    args = fn.get("arguments", "{}")
    return {"id": tc.get("id", ""), "name": fn.get("name", ""), "arguments": args}


# ── Exposed functions ───────────────────────────────────────────────────

async def generate(
    messages: list[dict],
    *,
    ai_config: dict | None = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    no_thinking: bool = False,
    thinking_budget: int | None = None,
    response_format: dict | None = None,
    reasoning_cb: ReasoningCallback | None = None,
) -> str:
    """General-purpose LLM generation（content 自聚合）。"""
    options = _options(temperature, max_tokens, no_thinking,
                       thinking_budget, response_format)
    text, _reasoning, _tc = await _drive_with_failover(
        ai_config, messages, options, reasoning_cb=reasoning_cb)
    return text


async def stream_chat(
    messages: list[dict],
    *,
    ai_config: dict | None = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    no_thinking: bool = False,
    thinking_budget: int | None = None,
    reasoning_cb: ReasoningCallback | None = None,
) -> AsyncIterator[str]:
    """Stream LLM tokens（text_delta 逐段 yield；thinking 增量推 reasoning_cb）。

    端点回落（见 _endpoint_chain）：主端点确定性失败（欠费/鉴权/端点下线）
    且**尚未向用户推过任何 token** 时，切备用端点重跑一次——用户看不到
    中间失败；已推出 token 则上抛（重跑会重复输出），交上层 fail-open。
    """
    options = _options(temperature, max_tokens, no_thinking, thinking_budget)
    pushed = False
    chain = _endpoint_chain(ai_config)
    for idx, endpoint in enumerate(chain):
        last = idx + 1 == len(chain)
        try:
            _incr_llm()
            async for ev in stream_completion(endpoint, messages, options):
                if ev.type is LLMEventType.TEXT_DELTA:
                    pushed = True
                    yield ev.delta
                elif (ev.type is LLMEventType.THINKING_DELTA
                      and reasoning_cb is not None):
                    await _notify(reasoning_cb, ev.delta)
                elif ev.type is LLMEventType.ERROR:
                    assert ev.error is not None
                    raise ev.error
            _note_outcome(endpoint, None)
            return
        except Exception as e:
            failure = _note_outcome(endpoint, e)
            if last or pushed:
                log.error("LLM stream failed [%s]: %s", failure.code,
                          failure.detail)
                raise
            log.warning("LLM stream failed on %s [%s: %s]; failing over to %s",
                        endpoint.model, failure.code, failure.detail,
                        chain[idx + 1].model)


async def call_with_tools(
    messages: list[dict],
    tools: list[dict] | None = None,
    ai_config: dict | None = None,
    *,
    tool_choice: dict | str | None = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    no_thinking: bool = False,
    on_reject: str = "retry_plain",
) -> "LLMReply":
    """Call LLM with optional tool definitions. Returns LLMReply.

    结构化工具调用传 no_thinking=True（防思考占满 max_tokens 致 content 空）。

    400/422（模型拒绝 tools/tool_choice）：
      on_reject="retry_plain" → 去掉 tools 纯生成重试；
      on_reject="raise"       → 抛 ToolRejectError（调用方自行降级）。
    其余异常照常上抛（保持调用方安全回退链）。
    """
    try:
        endpoint = _resolve_endpoint(ai_config)
    except RuntimeError as e:
        return LLMReply(text=str(e))

    options = _options(temperature, max_tokens, no_thinking,
                       tools=tools, tool_choice=tool_choice)
    _incr_llm()
    try:
        text, _r, tool_calls = await _drive(endpoint, messages, options)
        _note_outcome(endpoint, None)
        return LLMReply(text=text, tool_calls=tool_calls)
    except Exception as e:
        status = getattr(e, "status_code", None)
        if status in (400, 422) and tools:
            if on_reject == "raise":
                raise ToolRejectError(status, repr(e)) from e
            log.warning("LLM rejected tools (status=%s), retrying without", status)
            _incr_llm()
            plain = _options(temperature, max_tokens, no_thinking)
            text, _r, _tc = await _drive(endpoint, messages, plain)
            _note_outcome(endpoint, None)
            return LLMReply(text=text)
        failure = _note_outcome(endpoint, e)
        log.error("LLM call failed [%s]: %s", failure.code, failure.detail)
        return LLMReply(text="")


async def stream_chat_with_tools(
    messages: list[dict],
    tools: list[dict] | None,
    *,
    token_sink: Callable[[str], Any] | None,
    ai_config: dict | None = None,
    temperature: float = 0.7,
    max_tokens: int = 4096,
    no_thinking: bool = True,
    thinking_budget: int | None = None,
    reasoning_cb: ReasoningCallback | None = None,
) -> "LLMReply":
    """流式工具调用入口（call_with_tools 的流式变体，Agent-Reach 方案 §2.6）。

    流式正文增量实时推 token_sink；聚合同回合的 tool_calls 后返回
    LLMReply(text, tool_calls)。

    契约：
    - tool_calls 为 OpenAI wire 格式 [{id, type:"function",
      function:{name, arguments}}]——不套 _openai_to_reply_tc（那是
      call_with_tools 的旧形状）；调用方回喂模型需要 wire 格式。
    - TEXT_DELTA 实时推 token_sink（保住流式首字延迟）。流式期间无法预知
      本回合是否以 tool_calls 收尾，故带 tool_calls 回合的 preamble 文本
      已推出即不撤回（可见即可见）。禁止为丢弃 preamble 而整回合缓冲。
    - token_sink 与返回的 reply.text 只取其一：调用方用 token_sink，
      不二次输出 reply.text。
    - 模型拒绝 tools（400/422）→ 去掉 tools 纯流式重试（对齐
      call_with_tools on_reject="retry_plain"）；仅当本次调用尚未向
      token_sink 推过任何文本时才重试（拒绝发生在建连/首包阶段）；
      已有文本推出则上抛（调用方 fail-open），避免用户看到重复文本。
    - Pi 式瞬态重试（对齐 PiAgent retryAssistantCall）：限流/5xx/网络/
      流中断等瞬态错误按 default_llm.transient_max_retries（默认 2）指数
      退避重试；配额/鉴权/参数类确定性错误立即失败。红线同上一条：
      已向用户推过任何正文/思考即不重试（重试会重复输出），直接上抛。
    - 端点回落：主端点确定性失败（欠费/鉴权/端点下线/不可用）且尚未向
      用户推过任何内容时，用备用端点重跑整个工具回合（含瞬时重试与
      400/422 去 tools 降级）。备用端点须同样支持 tools；已配置即视为
      该前提成立（智谱 GLM 4.6 已实测支持强制 tool_choice）。
    """
    chain = _endpoint_chain(ai_config)

    text_parts: list[str] = []
    tool_calls: list[dict] = []
    pushed_any = False          # 正文已推用户（不可重试/回落红线）
    reasoning_pushed = False    # 思考已推用户（同样不可重试/回落）

    async def _consume(options: StreamOptions, collect_tools: bool) -> None:
        nonlocal pushed_any, reasoning_pushed
        async for ev in stream_completion(endpoint, messages, options):
            if ev.type is LLMEventType.TEXT_DELTA:
                text_parts.append(ev.delta)
                if ev.delta:
                    pushed_any = True
                    if token_sink is not None:
                        await _notify(token_sink, ev.delta)
            elif ev.type is LLMEventType.THINKING_DELTA:
                if reasoning_cb is not None:
                    reasoning_pushed = True
                    await _notify(reasoning_cb, ev.delta)
            elif ev.type is LLMEventType.TOOLCALL_END and collect_tools:
                tool_calls.extend(ev.tool_calls)
            elif ev.type is LLMEventType.ERROR:
                assert ev.error is not None
                raise ev.error

    llm_cfg = get_config().default_llm
    max_attempts = max(1, 1 + int(llm_cfg.transient_max_retries))
    base_delay = max(0, int(llm_cfg.transient_base_delay_ms)) / 1000.0

    async def _consume_with_retry(options: StreamOptions,
                                  collect_tools: bool) -> None:
        """有界瞬态重试：仅未向用户推过任何内容时生效（见契约）。"""
        for attempt in range(1, max_attempts + 1):
            try:
                await _consume(options, collect_tools)
                return
            except Exception as e:  # CancelledError 是 BaseException，不受影响
                if pushed_any or reasoning_pushed:
                    raise   # 已有用户可见输出：重试会重复，交调用方 fail-open
                if attempt >= max_attempts or not _is_transient_llm_error(e):
                    raise
                delay = base_delay * (2 ** (attempt - 1))
                text_parts.clear()
                tool_calls.clear()
                log.warning("LLM transient error (%r); retry %d/%d in %.1fs",
                            e, attempt, max_attempts - 1, delay)
                await asyncio.sleep(delay)
                _incr_llm()

    options = _options(temperature, max_tokens, no_thinking,
                       thinking_budget, tools=tools)
    for idx, endpoint in enumerate(chain):
        # 每次回落都从干净状态起跑：闭包读的是变量 cell，重绑后照样生效。
        text_parts.clear()
        tool_calls.clear()
        pushed_any = False
        reasoning_pushed = False
        _incr_llm()
        try:
            await _consume_with_retry(options, collect_tools=True)
        except Exception as e:
            status = getattr(e, "status_code", None)
            if status in (400, 422) and tools and not pushed_any:
                log.warning("LLM rejected tools in stream (status=%s), "
                            "retrying without tools", status)
                _incr_llm()
                await _consume_with_retry(
                    _options(temperature, max_tokens, no_thinking, thinking_budget),
                    collect_tools=False)
                _note_outcome(endpoint, None)
                return LLMReply(text="".join(text_parts))
            failure = _note_outcome(endpoint, e)
            can_fail_over = (
                idx + 1 < len(chain) and not pushed_any
                and not reasoning_pushed
                and failure is not None
                and failure.code in TRIPPING_CODES)
            if not can_fail_over:
                raise
            log.warning("LLM stream failed on %s [%s: %s]; failing over to %s",
                        endpoint.model, failure.code, failure.detail,
                        chain[idx + 1].model)
            continue
        _note_outcome(endpoint, None)
        return LLMReply(text="".join(text_parts), tool_calls=tool_calls)
    raise RuntimeError("LLM endpoint chain exhausted")   # pragma: no cover


async def _call_llm(
    messages: list[dict],
    *,
    ai_config: dict | None = None,
    temperature: float = 0.3,
    max_tokens: int = 4096,
    response_format: dict | None = None,
    no_thinking: bool = False,
    reasoning_cb: ReasoningCallback | None = None,
) -> str:
    """Low-level LLM call（memory/compaction/clarify/QU 直接依赖）。"""
    options = _options(temperature, max_tokens, no_thinking,
                       response_format=response_format)
    content, reasoning, _tc = await _drive_with_failover(
        ai_config, messages, options, reasoning_cb=reasoning_cb)
    if not content.strip():
        # 仅思考无正文 → 返回空串 + warning（调用方按空输出处理）
        log.warning(
            "LLM returned empty content (base_url=%s, "
            "reasoning_content_chars=%d) — treat as empty output",
            get_config().default_llm.base_url, len(reasoning),
        )
    return content
