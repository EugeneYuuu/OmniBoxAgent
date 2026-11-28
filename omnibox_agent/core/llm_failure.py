"""LLM 上游失败 → 可辨识用户文案 + 运维诊断详情。

**为什么需要**：整条链路上 LLM 调用失败只有一句"模型服务暂不可用"，
402（余额不足）、401（key 失效）、410（端点下线）在用户侧长得一模
一样，运维只能靠手工复现才定位到真实原因（生产事故实测多花一轮排查）。

本模块把一次失败的异常收敛成三样东西：

  - ``code``   机器可判定的失败类别（额度 / 鉴权 / 限流 / 模型不可用 /
               服务不可用 / 未分类）——前端可据此给差异化引导；
  - ``reason`` 面向用户的文案，**不含**上游细节（不外泄账户与供应商信息）；
  - ``detail`` 面向运维的一行诊断（异常类型 + HTTP status + 上游
               code/message，key 已脱敏、长度已截断）。

``detail`` 只进日志与 trace，绝不进 error 帧。
"""

from __future__ import annotations

import re
from dataclasses import dataclass

# ── 失败类别（code 稳定，前端/告警可依赖） ──────────────────────────────
CODE_QUOTA = "llm_quota"            # 余额/额度耗尽（402、insufficient_quota）
CODE_AUTH = "llm_auth"              # key 无效/无权限（401/403）
CODE_RATE_LIMIT = "llm_rate_limit"  # 限流（429，非额度类）
CODE_MODEL = "llm_model"            # 模型/端点不存在或已下线（400/404/410/422）
CODE_UNAVAILABLE = "llm_unavailable"  # 5xx、连接中断、超时
CODE_UNKNOWN = "llm_error"          # 未分类（保持历史 code，兼容旧客户端）

_REASONS = {
    CODE_QUOTA: "AI 服务额度已用尽，请稍后重试",
    CODE_AUTH: "AI 服务鉴权失败，请稍后重试",
    CODE_RATE_LIMIT: "当前请求较多，请稍后重试",
    CODE_MODEL: "AI 模型配置异常，请稍后重试",
    CODE_UNAVAILABLE: "模型服务暂不可用，请稍后重试",
    CODE_UNKNOWN: "模型服务暂不可用，请稍后重试",
}

# ── 文案模式（供应商文案五花八门，状态码缺失时靠它兜底） ─────────────────
# 额度类：硅基流动 30001 / OpenAI insufficient_quota / DeepSeek 余额不足
_QUOTA_MSG = re.compile(
    r"insufficient[_ ]?(quota|balance|funds|credit)|out of budget|"
    r"quota exceeded|exceeded your current quota|billing|payment required|"
    r"余额不足|额度不足|配额不足|欠费|账户余额",
    re.IGNORECASE)
_AUTH_MSG = re.compile(
    r"invalid[_ ]?api[_ ]?key|incorrect api key|unauthorized|"
    r"authentication|permission denied|invalid token|"
    r"令牌|鉴权失败|未授权",
    re.IGNORECASE)
_RATE_MSG = re.compile(
    r"rate[_ ]?limit|too many requests|requests per (minute|second)|"
    r"请求过于频繁|限流",
    re.IGNORECASE)
_MODEL_MSG = re.compile(
    r"model[_ ]not[_ ]found|no such model|model does not exist|"
    r"deprecated|unsupported model|invalid model|"
    r"模型不存在|模型已下线",
    re.IGNORECASE)

# key 脱敏：sk-xxx / 长随机串，避免诊断行被日志采集带走凭据
_KEY_RE = re.compile(r"\b(sk|ak|key)[-_][A-Za-z0-9\-_]{8,}\b", re.IGNORECASE)
_BEARER_RE = re.compile(r"(Bearer\s+)[A-Za-z0-9\-._~+/=]+", re.IGNORECASE)
_MAX_DETAIL = 400


@dataclass(frozen=True)
class LLMFailure:
    """一次 LLM 调用失败的归一化结果。"""

    code: str
    reason: str
    detail: str

    def to_frame(self) -> dict:
        """error 帧 data（reason + code）——**只含面向用户信息**。"""
        return {"reason": self.reason, "code": self.code}

    def to_flags(self) -> dict:
        """写入 ctx.flags 的 JSON 安全快照（可随 trace 落库）。"""
        return {"code": self.code, "reason": self.reason, "detail": self.detail}


_DEFAULT_FAILURE = LLMFailure(
    code=CODE_UNKNOWN, reason=_REASONS[CODE_UNKNOWN], detail="")


def redact(text: str) -> str:
    """脱敏 + 截断：诊断字符串进日志/trace 前的唯一出口。"""
    if not text:
        return ""
    out = _KEY_RE.sub("[redacted]", text)
    out = _BEARER_RE.sub(r"\1[redacted]", out)
    out = " ".join(out.split())
    return out if len(out) <= _MAX_DETAIL else out[: _MAX_DETAIL - 1] + "…"


def _unwrap(exc: BaseException, depth: int = 3) -> BaseException:
    """沿 __cause__/__context__ 下探，找到真正带 status_code 的那层。

    供应商错误常被 SDK/重试层包一层（``openai.APIError`` 套 httpx），
    最外层往往既没有 status_code 也没有 body。
    """
    cur = exc
    for _ in range(depth):
        if getattr(cur, "status_code", None) is not None:
            return cur
        nxt = cur.__cause__ or cur.__context__
        if nxt is None or nxt is cur:
            break
        cur = nxt
    return cur


def _status_of(exc: BaseException) -> int | None:
    raw = getattr(exc, "status_code", None)
    if raw is None:
        raw = getattr(exc, "http_status", None)
    try:
        return int(raw) if raw is not None else None
    except (TypeError, ValueError):
        return None


def _provider_error(exc: BaseException) -> tuple[str, str]:
    """取上游（供应商）自己的 code / message。

    依次尝试 ``.body``（openai SDK 已解析的 JSON）→ ``.response.json()``，
    都拿不到就回退异常文本。
    """
    body = getattr(exc, "body", None)
    payload = body if isinstance(body, dict) else None
    if payload is None:
        resp = getattr(exc, "response", None)
        if resp is not None:
            try:
                maybe = resp.json()
                payload = maybe if isinstance(maybe, dict) else None
            except Exception:
                payload = None
    if payload:
        code = payload.get("code") or payload.get("type") or ""
        msg = payload.get("message") or payload.get("msg") or ""
        if code or msg:
            return redact(str(code)), redact(str(msg))
    return "", redact(str(exc))


def classify_llm_failure(exc: BaseException | None,
                         provider: str | None = None) -> LLMFailure:
    """异常 → :class:`LLMFailure`。

    判定顺序（先状态码后文案：状态码是硬信号，文案仅兜底）：
      1. 402 / 额度类文案 → 额度耗尽；
      2. 401 / 403 / 鉴权类文案 → 鉴权失败；
      3. 429 / 限流类文案 → 限流；
      4. 400 / 404 / 410 / 422 / 模型类文案 → 模型或端点不可用；
      5. 5xx / 连接与超时异常 → 服务不可用；
      6. 其余 → 未分类（保持历史 ``llm_error``）。
    """
    if exc is None:
        return _DEFAULT_FAILURE

    target = _unwrap(exc)
    status = _status_of(target) or _status_of(exc)
    p_code, p_msg = _provider_error(target)
    # 文案判定必须带上供应商 body 里的 message：SDK 常把 http 层错误包成
    # 只含 "upstream status 429" 的异常，真正原因（quota exceeded）在 body 里。
    text = f"{target} {exc} {p_msg}" if target is not exc else f"{exc} {p_msg}"

    if status == 402 or _QUOTA_MSG.search(text):
        code = CODE_QUOTA
    elif status in (401, 403) or _AUTH_MSG.search(text):
        code = CODE_AUTH
    elif status == 429 or _RATE_MSG.search(text):
        code = CODE_RATE_LIMIT
    elif status in (400, 404, 410, 422) or _MODEL_MSG.search(text):
        code = CODE_MODEL
    elif (status is not None and status >= 500) or _is_connection_error(target):
        code = CODE_UNAVAILABLE
    else:
        code = CODE_UNKNOWN

    return LLMFailure(code=code, reason=_REASONS[code],
                      detail=_build_detail(exc, target, status, provider,
                                           p_code, p_msg))


def _is_connection_error(exc: BaseException) -> bool:
    """无状态码的连接/超时/协议中断类异常。"""
    if isinstance(exc, (TimeoutError, ConnectionError)):
        return True
    try:  # httpx 为可选依赖：缺失时按未分类处理
        import httpx
    except ImportError:  # pragma: no cover
        return False
    return isinstance(exc, (httpx.TimeoutException, httpx.NetworkError,
                            httpx.RemoteProtocolError, httpx.ConnectError))


def _build_detail(exc: BaseException, target: BaseException,
                  status: int | None, provider: str | None,
                  p_code: str = "", p_msg: str = "") -> str:
    parts: list[str] = []
    if provider:
        parts.append(f"provider={provider}")
    parts.append(f"exc={type(target).__name__}")
    if target is not exc:
        parts.append(f"wrapper={type(exc).__name__}")
    if status is not None:
        parts.append(f"status={status}")
    if p_code:
        parts.append(f"upstream_code={p_code}")
    if p_msg:
        parts.append(f"upstream_message={p_msg}")
    return redact(" ".join(parts))
