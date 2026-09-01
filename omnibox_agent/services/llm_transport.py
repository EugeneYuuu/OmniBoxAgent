"""LLM 传输层：PiAgent `pi-ai` model-call 三层架构的 Python 转写（二期 3.5）。

三层（对齐 compat.ts / types.ts，经 R1–R4 结构性修正，见技术方案 §3.5）：
  1. 统一入口  stream_completion(endpoint, messages, options) -> AsyncIterator[LLMEvent]
  2. 事件协议  core.llm_types.LLMEvent（12 种；R3：无 partial 快照）
  3. 翻译器    每 provider 一个，统一签名，内部完成 wire 格式转换与
              私有字段归一化（reasoning_content → thinking_* 等）

对照本项目的四处修正：
  R1  per-user 动态路由——注册表只注册翻译器**类型**；路由依据 base_url
      特征，client 池化复用（(base_url, api_key) 键控 LRU + 按 loop 分桶，
      见 _CLIENT_POOL；原 per-call 构建是 PiAgent 旧约束，无技术必要）。
  R2  错误经 Event(ERROR) 流出（不 throw），由 llm_langchain 适配边界转回
      异常——保持 ParseStep 降级等 except 链语义。
  R3  不实现 partial Message 快照；boundary 只消费 delta 与终态。
  R4  ThinkingLevel 起步两档（OFF/DEFAULT）：各 provider 统一经 apply_thinking()
      控制——OFF 档 DeepSeek / 智谱均注入 `{"thinking": {"type": "disabled"}}`
      （DEFAULT 档不干预）。旧"reasoner→deepseek-chat 降级 / 智谱不传参数"
      假设已废弃：官方文档已无 deepseek-chat 模型（V4 统一模型 + thinking
      参数开关），智谱 GLM-4.7+/5.x 默认开思考。

U1  ZhipuAuth 复活：openai SDK 支持注入 http_client（无 langchain-openai
      的 TypeError 限制），per-request JWT 签名。
  P3  显式 max_retries=0（SDK 默认 2 会对网络抖动静默重试多打 LLM）。
  R6  显式 httpx.Timeout(connect=10, read/write/pool=None)——对齐现状
      "connect 10s fast-fail、无读写超时"，禁止 SDK 默认 600s 回退。
"""

from __future__ import annotations

import asyncio
import logging
import weakref
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, AsyncIterator

import httpx
from openai import AsyncOpenAI

from omnibox_agent.core.auth import resolve_auth_token
from omnibox_agent.core.llm_types import LLMEvent, LLMEventType, ThinkingLevel

log = logging.getLogger(__name__)


# ── 客户端连接池（复用 TCP/TLS，省 per-call 握手 0.1~0.5s） ────────────
# per-call 构建是对齐 PiAgent 旧约束的历史包袱（见文件头 R1），openai SDK
# 注入 http_client 后无技术必要（U1）。池化约束：
#   · 键 = (base_url, api_key)（per-user 配置 → 键随用户变化，LRU 淘汰）
#   · 按事件 loop 分桶（WeakKeyDictionary）：httpx 连接池绑定创建时 loop，
#     测试环境（pytest-asyncio 每 test 新 loop）旧桶随 loop GC 自动消失，
#     行为退化为首次 per-loop 构建——无跨 loop 复用风险
#   · 同步上下文（无运行 loop，如单测直接调 _build_client）不池化，
#     构建即返回——测试对实例唯一性的既有假设零破坏
#   · LRU 容量 64：淘汰时仅丢弃引用不主动 close（被淘汰 client 可能仍被
#     在途流使用；空闲连接由 httpx keepalive 过期自动回收）
#   · ZhipuAuth 是 per-request 现签 JWT（auth_flow 每请求调用），池化安全
_CLIENT_POOL: "weakref.WeakKeyDictionary[asyncio.AbstractEventLoop, OrderedDict]" = (
    weakref.WeakKeyDictionary()
)
_CLIENT_POOL_MAX = 64
# 池化标记：stream() finally 据此跳过 close（连接是共享的）
_POOLED_ATTR = "_omnihub_pooled"


# ── Zhipu JWT 鉴权（U1：从 llm_langchain 迁入并复活） ──────────────────

class ZhipuAuth(httpx.Auth):
    """httpx auth handler：对智谱请求实时签 JWT。

    openai SDK 会把 api_key 作为 `Authorization: Bearer <api_key>` 发送；
    智谱要求 `Bearer <jwt>`。注入本 handler 后在每次请求前用
    resolve_auth_token（内部有 1h 缓存）现场替换 header。
    非智谱 key（不含 '.'）走标准 Bearer，零侵入。
    """

    def __init__(self, api_key: str, base_url: str):
        self._api_key = api_key
        self._is_zhipu = "bigmodel.cn" in (base_url or "") and "." in api_key

    def auth_flow(self, request: httpx.Request):
        if self._is_zhipu:
            jwt = resolve_auth_token(self._api_key, "bigmodel.cn")
            request.headers["Authorization"] = f"Bearer {jwt}"
        yield request


# ── 请求描述 ────────────────────────────────────────────────────────────

@dataclass
class ModelEndpoint:
    """一次调用的目标模型（R1：全部运行时传入，无静态注册 client）。"""

    base_url: str
    model: str
    api_key: str


@dataclass
class StreamOptions:
    """调用选项（ThinkingLevel 统一思考口径，no_thinking 由边界翻译）。

    thinking_budget（可选）：思考预算（token 数）。设置时优先于 thinking
    档位——注入 {"thinking": {"type": "enabled", "budget_tokens": N}}
    （仅 DeepSeek 系验证，见 apply_thinking）；须 < max_tokens。
    """

    temperature: float = 0.7
    max_tokens: int = 4096
    thinking: ThinkingLevel = ThinkingLevel.DEFAULT
    thinking_budget: int | None = None
    response_format: dict | None = None
    tools: list[dict] | None = None          # OpenAI function 定义格式
    tool_choice: dict | str | None = None    # 强制工具选择（如 complexity 分类）
    extra_headers: dict[str, str] | None = None
    stream_meta: dict[str, Any] = field(default_factory=dict)
    #   stream_meta：调用方溯源信息（caller 标签等，仅供日志/追踪）


def endpoint_from_config(ai_config: dict | None, *, default_base_url: str,
                         default_model: str) -> ModelEndpoint:
    """ai_config（per-user）优先，缺失回退服务端默认（QU/evaluator）。"""
    cfg_base = (ai_config or {}).get("baseUrl") or default_base_url
    cfg_model = (ai_config or {}).get("modelName") or default_model
    api_key = (ai_config or {}).get("apiKey") or ""
    return ModelEndpoint(base_url=cfg_base, model=cfg_model, api_key=api_key)


def _fold_system(messages: list[dict]) -> list[dict]:
    """LLM 边界收敛：把 system 折叠进首个 user 消息（ch06 "外严"三类）。

    全部 system-role 内容按序拼接后，注入到第一条 user 消息开头（保持
    user/assistant/tool 交替，避免连续同 role）；若不存在 user 则前置一条
    user。其余消息原样保留（仅剔除 system）。返回新列表，不改入参。
    """
    sys_parts = [str(m.get("content") or "").strip()
                 for m in messages if m.get("role") == "system"]
    out = [m for m in messages if m.get("role") != "system"]
    sys_text = "\n\n".join(p for p in sys_parts if p).strip()
    if not sys_text:
        return out
    for i, m in enumerate(out):
        if m.get("role") == "user":
            base = (m.get("content") or "")
            merged = dict(m)
            merged["content"] = f"{sys_text}\n\n{base}" if base else sys_text
            out[i] = merged
            return out
    out.insert(0, {"role": "user", "content": sys_text})
    return out


# ── 翻译器基类与实现 ────────────────────────────────────────────────────

# ── 统一 thinking 控制（ThinkingLevel → provider 私有参数） ─────────────
# 业务层只声明意愿：options.thinking（ThinkingLevel.OFF=关思考 / DEFAULT=不干预）。
# 各 provider 的差异（字段名 / 是否允许禁用 / 无法关闭的型号例外）全部收敛在
# 本函数，翻译器子类不再各自覆写——新增 provider 只在这里加一条分发即可。

@dataclass
class ThinkingPlan:
    """apply_thinking 的产出：调用方据此注入 provider 私有思考参数。

    extra_body 为空 = 不干预（DEFAULT 档 / 该 provider 无法控制）。
    """

    extra_body: dict = field(default_factory=dict)


def apply_thinking(endpoint: ModelEndpoint, options: StreamOptions) -> ThinkingPlan:
    """统一控制各 provider 模型的 thinking 开关（开启/关闭一处管理）。

    思考预算档（thinking_budget 非 None，优先于 thinking 档位）：
    - DeepSeek / SiliconFlow：注入 {"thinking": {"type": "enabled",
      "budget_tokens": N}}——实测有效（思考限在预算内、可提前收敛；简单
      问题耗时从 ~29s 降到 5~8s，2026-08-30 生产 key 实测）。
    - 智谱等其他端点：budget 参数未验证，不注入（保持默认行为）。

    行为依据官方文档（2026）：
    - DeepSeek：模型族已无 "chat"/"reasoner" 命名之分（deepseek-v4-* 统一，
      `thinking` 参数控制开关，默认 enabled；deepseek-chat 已不在文档中）。
      旧「reasoner→deepseek-chat 降级」不可再用（目标模型不存在，发出去会
      404/400），OFF 档一律注入 {"thinking": {"type": "disabled"}} 即可，
      思索与否完全交由该参数。
    - 智谱：GLM-4.7+/5.x 默认开启 Thinking，关闭同样用
      {"thinking": {"type": "disabled"}}；对无思考能力的旧型号该参数是空操作。
    - 其他 OpenAI 兼容端点：协议无标准思考字段，不注入（保持默认）。

    ThinkingLevel.OFF（no_thinking=True，工具型调用要求最短延迟）按期注入；
    ThinkingLevel.DEFAULT（no_thinking=False，回答生成）不干预返回空 plan。
    """
    if options.thinking_budget is not None:
        base = (endpoint.base_url or "").lower()
        if "deepseek.com" in base or "siliconflow.cn" in base:
            return ThinkingPlan(extra_body={"thinking": {
                "type": "enabled",
                "budget_tokens": options.thinking_budget,
            }})
        return ThinkingPlan()
    if options.thinking is not ThinkingLevel.OFF:
        return ThinkingPlan()
    base = (endpoint.base_url or "").lower()
    if "deepseek.com" in base or "siliconflow.cn" in base:
        # SiliconFlow 上的 Qwen3.x 等推理模型（如 Qwen/Qwen3.5-4B）默认开启
        # 思考，答案全部灌进 reasoning_content、content 为空；OFF 档必须显式
        # 关思考，否则 no_thinking 的工具型调用拿不到 content / tool_calls。
        return ThinkingPlan(extra_body={"thinking": {"type": "disabled"}})
    if "bigmodel.cn" in base:
        return ThinkingPlan(extra_body={"thinking": {"type": "disabled"}})
    return ThinkingPlan()


class BaseTranslator:
    """翻译器基类：client 构建（R1/R6/P3/U1）+ 事件流骨架。

    provider 差异（模型改写 / 私有参数注入）经统一 apply_thinking() 收敛，
    stream() 只消费 ThinkingPlan，子类不再是思考开关的实现点。
    """

    name = "base"

    # -- client 构建（池化复用；见模块头 _CLIENT_POOL 说明） --

    def _build_client(self, endpoint: ModelEndpoint) -> AsyncOpenAI:
        # read=60：流式响应块间读超时（60s 无数据即报错）。此前 read=None 导致
        # provider 流打开后停住时整请求无限挂起（2026-08-31 卡死案例）。流式每块
        # 都在刷新读计时：正常输出块间隔 <5s、慢启动首 token 排队约 10-30s，
        # 60s 静默已远超合法场景，同时把挂死兜底压在 1 分钟内。
        timeout = httpx.Timeout(connect=10, read=60, write=None, pool=None)

        def _build() -> AsyncOpenAI:
            if "bigmodel.cn" in (endpoint.base_url or ""):
                http_client = httpx.AsyncClient(
                    auth=ZhipuAuth(endpoint.api_key, endpoint.base_url),
                    timeout=timeout,
                )
                return AsyncOpenAI(
                    base_url=endpoint.base_url,
                    api_key=endpoint.api_key or "zhipu-jwt-via-auth-handler",
                    http_client=http_client,
                    max_retries=0,           # P3
                )
            return AsyncOpenAI(
                base_url=endpoint.base_url,
                api_key=endpoint.api_key,
                timeout=timeout,             # R6
                max_retries=0,               # P3
            )

        # 池化仅在事件 loop 内生效（异步路径）；同步上下文直接构建
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return _build()

        pool = _CLIENT_POOL.get(loop)
        if pool is None:
            pool = OrderedDict()
            _CLIENT_POOL[loop] = pool
        key = (endpoint.base_url, endpoint.api_key)
        client = pool.get(key)
        if client is None:
            client = _build()
            pool[key] = client
            if len(pool) > _CLIENT_POOL_MAX:
                pool.popitem(last=False)   # LRU 淘汰：仅丢引用，不 close
        else:
            pool.move_to_end(key)          # LRU 触碰
        setattr(client, _POOLED_ATTR, True)
        return client

    # -- 统一事件流 --

    async def stream(
        self,
        endpoint: ModelEndpoint,
        messages: list[dict],
        options: StreamOptions,
    ) -> AsyncIterator[LLMEvent]:
        client = self._build_client(endpoint)
        # 统一 thinking 控制：按 provider 分发（模型改写 + 私有参数注入），
        # 业务层只需在 StreamOptions.thinking 声明开/关，不感知 provider 差异。
        plan = apply_thinking(endpoint, options)
        try:
            yield LLMEvent(type=LLMEventType.START)
            kwargs: dict[str, Any] = dict(
                model=endpoint.model,
                messages=_fold_system(messages),  # system 折叠进首个 user，LLM 边界仅三类角色
                temperature=options.temperature,
                max_tokens=options.max_tokens,
                stream=True,
            )
            extra = plan.extra_body
            if extra:
                kwargs["extra_body"] = extra
            if options.response_format:
                kwargs["response_format"] = options.response_format
            if options.tools:
                kwargs["tools"] = options.tools
                if options.tool_choice:
                    kwargs["tool_choice"] = options.tool_choice

            text_parts: list[str] = []
            thinking_parts: list[str] = []
            text_open = thinking_open = False
            tool_calls_acc: dict[int, dict] = {}

            stream = await client.chat.completions.create(**kwargs)
            async for chunk in stream:
                if not chunk.choices:
                    continue
                choice = chunk.choices[0]
                delta = choice.delta

                # 思考增量（DeepSeek/Zhipu 私有字段 → thinking_*，U2 归一化）
                reasoning = getattr(delta, "reasoning_content", None)
                if reasoning:
                    if not thinking_open:
                        thinking_open = True
                        yield LLMEvent(type=LLMEventType.THINKING_START)
                    thinking_parts.append(reasoning)
                    yield LLMEvent(type=LLMEventType.THINKING_DELTA,
                                   delta=reasoning)

                # 正文增量
                content = delta.content
                if content:
                    if not text_open:
                        text_open = True
                        yield LLMEvent(type=LLMEventType.TEXT_START)
                    text_parts.append(content)
                    yield LLMEvent(type=LLMEventType.TEXT_DELTA, delta=content)

                # 工具调用增量（按 index 聚合 name/arguments 分片）
                if delta.tool_calls:
                    for tc in delta.tool_calls:
                        idx = tc.index if tc.index is not None else 0
                        acc = tool_calls_acc.setdefault(idx, {
                            "id": tc.id or "", "name": "", "arguments": "",
                        })
                        if tc.id:
                            acc["id"] = tc.id
                        if tc.function:
                            if tc.function.name:
                                if acc["name"]:
                                    yield LLMEvent(
                                        type=LLMEventType.TOOLCALL_END,
                                        tool_calls=[_acc_to_openai(acc)])
                                    acc["id"], acc["arguments"] = tc.id or "", ""
                                acc["name"] += tc.function.name
                                yield LLMEvent(
                                    type=LLMEventType.TOOLCALL_START,
                                    delta=tc.function.name)
                            if tc.function.arguments:
                                acc["arguments"] += tc.function.arguments
                                yield LLMEvent(
                                    type=LLMEventType.TOOLCALL_DELTA,
                                    delta=tc.function.arguments)

                finish = choice.finish_reason
                if finish:
                    break

            if text_open:
                yield LLMEvent(type=LLMEventType.TEXT_END,
                               text="".join(text_parts))
            if thinking_open:
                yield LLMEvent(type=LLMEventType.THINKING_END,
                               thinking="".join(thinking_parts))
            if tool_calls_acc:
                yield LLMEvent(type=LLMEventType.TOOLCALL_END,
                               tool_calls=[_acc_to_openai(a)
                                           for _, a in sorted(tool_calls_acc.items())])
            yield LLMEvent(type=LLMEventType.DONE,
                           text="".join(text_parts),
                           tool_calls=[_acc_to_openai(a)
                                       for _, a in sorted(tool_calls_acc.items())]
                           if tool_calls_acc else [],
                           finish_reason=None)
        except Exception as e:  # R2：错误以事件流出，不 throw
            log.error("LLM transport stream failed (%s): %r", self.name, e)
            yield LLMEvent(type=LLMEventType.ERROR, error=e)
        finally:
            # 池化 client 连接是跨调用共享的，不能 close（见 _CLIENT_POOL）；
            # 未池化（同步构建路径）保持旧行为：流结束即关闭底层连接
            if not getattr(client, _POOLED_ATTR, False):
                try:
                    await client.close()
                except Exception:
                    pass


def _acc_to_openai(acc: dict) -> dict:
    """聚合器 → OpenAI tool_calls 元素格式。"""
    return {
        "id": acc.get("id") or "",
        "type": "function",
        "function": {"name": acc.get("name", ""),
                     "arguments": acc.get("arguments", "") or "{}"},
    }


class OpenAICompletionsTranslator(BaseTranslator):
    """OpenAI 兼容端点通用翻译器（覆盖 OpenAI / 自建 vLLM 等）。"""

    name = "openai_completions"


class DeepSeekTranslator(BaseTranslator):
    """DeepSeek 翻译器（思考开关差异已收敛到统一 apply_thinking）。

    官方文档模型族已无 deepseek-chat 命名，关闭思考统一注入
    {"thinking": {"type": "disabled"}}，不再做模型名改写。
    """

    name = "deepseek"


class ZhipuTranslator(BaseTranslator):
    """智谱翻译器：OpenAI 兼容协议 + ZhipuAuth JWT（U1）。

    思考开关：OFF 档经统一 apply_thinking() 注入 thinking:disabled——
    对无思考型号是空操作；GLM-4.7+/5.x 默认开思考，该参数真正关思考。
    """

    name = "zhipu"


# ── 第一层：统一入口 + 注册表（R1：只注册类型，client per-call） ────────

_TRANSLATORS: dict[str, BaseTranslator] = {
    t.name: t for t in (
        OpenAICompletionsTranslator(),
        DeepSeekTranslator(),
        ZhipuTranslator(),
    )
}


def route_translator(endpoint: ModelEndpoint) -> BaseTranslator:
    """按 base_url 特征路由翻译器类型（R1：非 model ID、非 client 单例）。"""
    base = (endpoint.base_url or "").lower()
    if "bigmodel.cn" in base:
        return _TRANSLATORS["zhipu"]
    if "deepseek.com" in base:
        return _TRANSLATORS["deepseek"]
    return _TRANSLATORS["openai_completions"]


async def stream_completion(
    endpoint: ModelEndpoint,
    messages: list[dict],
    options: StreamOptions,
) -> AsyncIterator[LLMEvent]:
    """统一入口：业务层只依赖 LLMEvent，不感知 provider SDK。"""
    translator = route_translator(endpoint)
    async for event in translator.stream(endpoint, messages, options):
        yield event
