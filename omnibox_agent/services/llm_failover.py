"""LLM 端点回落（failover）：主端点确定性失败时切换到备用 provider。

**为什么需要**：主端点欠费（402）/ key 失效（401）/ 端点点名下线（410）
在用户侧只表现为"模型服务暂不可用"，而这类故障不会自愈——运维反应
之前，整站问答全黑。生产事故（2026-11，硅基流动余额耗尽）即为实例。

策略（对齐 HTTP 客户端熔断的常规做法，但不引第三方依赖）：

  - **只对确定性失败熔断**：额度耗尽 / 鉴权失败 / 模型下线 / 服务不可用。
    限流（429）与未分类异常不熔断——那是瞬态，重试比换端点正确。
  - **熔断有时限**：``cooldown_s`` 后自动回探主端点，不人工干预。
  - **用户自带端点不回落**：``ai_config`` 带 apiKey 时那是用户自己的账单
    与模型，平台不该偷偷换掉（语义正确性优先于可用性）。
  - **只换端点，不改请求**：备用端点走同一套 OpenAI 兼容 wire 协议，
    思考参数由 ``apply_thinking`` 按 base_url 分发，无需上层感知。
"""

from __future__ import annotations

import logging
import threading
import time

from omnibox_agent.core.llm_failure import (
    CODE_AUTH,
    CODE_MODEL,
    CODE_QUOTA,
    CODE_UNAVAILABLE,
    LLMFailure,
    classify_llm_failure,
)

log = logging.getLogger(__name__)

# 触发熔断的失败类别：这几种换端点才有意义（换 key/换供应商能恢复）。
# 429 不在内——同供应商退避重试即可，换端点反而打乱预算与限流窗口。
TRIPPING_CODES = frozenset({CODE_QUOTA, CODE_AUTH, CODE_MODEL, CODE_UNAVAILABLE})

_lock = threading.Lock()
_down_until: float = 0.0        # monotonic 截止时刻；0 = 主端点健康
_last_failure: LLMFailure | None = None


def note_failure(exc: BaseException | None, *,
                 provider: str | None = None,
                 cooldown_s: int = 300) -> LLMFailure:
    """记录一次失败：命中熔断类别则把主端点标记为不可用至 cooldown 到期。

    返回归一化结果，调用方据此构造用户文案（避免二次分类）。
    """
    global _down_until, _last_failure
    failure = classify_llm_failure(exc, provider=provider)
    if failure.code in TRIPPING_CODES and cooldown_s > 0:
        with _lock:
            _down_until = time.monotonic() + cooldown_s
            _last_failure = failure
        log.warning("LLM primary tripped [%s] for %ds: %s",
                    failure.code, cooldown_s, failure.detail)
    return failure


def note_success() -> None:
    """主端点调用成功 → 立即解除熔断（恢复比等到期更早生效）。"""
    global _down_until
    with _lock:
        _down_until = 0.0


def primary_down() -> bool:
    """主端点当前是否处于熔断期。"""
    with _lock:
        return _down_until > 0 and time.monotonic() < _down_until


def last_failure() -> LLMFailure | None:
    with _lock:
        return _last_failure


def reset() -> None:
    """清空熔断状态（运维手动恢复 / 测试隔离）。"""
    global _down_until, _last_failure
    with _lock:
        _down_until = 0.0
        _last_failure = None
