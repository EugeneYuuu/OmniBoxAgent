"""OpenAI-compatible embedding transport."""

import hashlib
import logging
import threading
import time
from typing import Any

import httpx

from omnibox_agent.core.config import get_config
from omnibox_agent.core.auth import resolve_auth_token

log = logging.getLogger(__name__)

_EMBED_CACHE_TTL_S = 3600.0
_EMBED_CACHE_MAX = 512
_embed_cache_lock = threading.Lock()
_embed_cache: dict[str, tuple[float, list[float]]] = {}


def _embed_cache_key(model: str, dimension: int, text: str) -> str:
    return hashlib.sha256(f"{model}|{dimension}|{text}".encode("utf-8")).hexdigest()


def _embed_cache_get(key: str) -> list[float] | None:
    """取缓存（线程安全）；过期/未命中返回 None。"""
    with _embed_cache_lock:
        entry = _embed_cache.get(key)
        if entry is None:
            return None
        expire_ts, vec = entry
        if time.monotonic() > expire_ts:
            _embed_cache.pop(key, None)
            return None
        return list(vec)


def _embed_cache_put(key: str, vec: list[float]) -> None:
    """写缓存（线程安全）；简单 LRU：超容量丢最旧条目。"""
    with _embed_cache_lock:
        if len(_embed_cache) >= _EMBED_CACHE_MAX:
            oldest = next(iter(_embed_cache))
            _embed_cache.pop(oldest, None)
        _embed_cache[key] = (time.monotonic() + _EMBED_CACHE_TTL_S, list(vec))


def embed_text(text: str, timeout: float = 30.0) -> list[float] | None:
    """Generate embedding for a single text via OpenAI-compatible API.

    始终使用全局 embedding 配置(智谱 embedding-3,.env EMBEDDING_* /
    EmbeddingConfig),不使用任何 per-user provider 配置。

    timeout（设计 §12.1 热路径延迟控制）：默认 30.0 不变（摄取管线等既有
    调用方零改动）；长期记忆 recall 热路径传 timeout=3.0，配合外层
    asyncio.wait_for 快速降级。
    """
    cfg = get_config().embedding
    if not cfg.api_key:
        log.error("Embedding API key not configured")
        return None

    cache_key = _embed_cache_key(cfg.model, cfg.dimension, text)
    hit = _embed_cache_get(cache_key)
    if hit is not None:
        return hit

    emb = _call_embedding_api(text, timeout=timeout)
    if not emb:
        return None
    _embed_cache_put(cache_key, emb)
    return emb


def embed_texts(texts: list[str]) -> list[list[float]]:
    """Batch embed multiple texts.

    始终使用全局 embedding 配置(智谱 embedding-3)。
    """
    cfg = get_config().embedding
    if not cfg.api_key:
        log.error("Embedding API key not configured")
        return [[] for _ in texts]

    try:
        result = _call_embedding_api_batch(texts)
        if result and len(result) == len(texts):
            return result
    except Exception as e:
        log.warning("Batch embedding failed: %s", e)
    return []


def _call_embedding_api(text: str, timeout: float = 30.0) -> list[float] | None:
    """Call OpenAI-compatible embedding endpoint for a single text.

    始终使用全局配置的智谱 embedding-3(.env EMBEDDING_* /
    EmbeddingConfig),不使用任何 per-user provider 配置。
    timeout 默认 30.0（现状不变）；recall 热路径由 embed_text 透传 3.0（§12.1）。

    重试：网络/超时/5xx/429 重试 1 次（退避 0.5s）——embedding 是确定性函数，
    重试不改变结果，只把「单次偶发抖动」换成「换路重试」，成功则质量无损；
    非重试类 4xx（鉴权/参数）立即失败。显式 httpx.Timeout：connect 单独设短
    （连不上快速失败），read/write/pool 用 timeout。
    """
    cfg = get_config().embedding
    url = _build_url(cfg.base_url, "/embeddings")
    auth_token = resolve_auth_token(cfg.api_key, cfg.base_url)

    body = {
        "model": cfg.model,
        "input": text,
    }
    if cfg.model == "embedding-3":
        body["dimensions"] = cfg.dimension

    client_timeout = httpx.Timeout(timeout, connect=min(timeout, 10.0))

    last_err: Exception | None = None
    attempts = 2
    for attempt in range(attempts):
        if attempt > 0:
            time.sleep(0.5)
        try:
            with httpx.Client(timeout=client_timeout) as client:
                resp = client.post(
                    url,
                    json=body,
                    headers={
                        "Authorization": f"Bearer {auth_token}",
                        "Content-Type": "application/json",
                    },
                )
            if resp.status_code == 200:
                data = resp.json()
                return data["data"][0]["embedding"]
            if resp.status_code in (429, 500, 502, 503, 504):
                last_err = RuntimeError(
                    f"embedding retryable error {resp.status_code}: {resp.text[:200]}")
                log.warning("embedding attempt %d/%d failed (retryable): %s",
                            attempt + 1, attempts, last_err)
                continue
            log.error("Embedding API error %s: %s", resp.status_code, resp.text[:200])
            return None
        except (httpx.TimeoutException, httpx.TransportError) as e:
            last_err = e
            log.warning("embedding attempt %d/%d failed (transport): %s",
                        attempt + 1, attempts, e)
            continue
        except Exception as e:
            log.error("Embedding API call failed: %s", e)
            return None

    log.error("embedding failed after %d attempts: %s", attempts, last_err)
    return None


_gate_lock = threading.Lock()
_gate: threading.BoundedSemaphore | None = None


def _embedding_gate() -> threading.BoundedSemaphore:
    """全局并发闸（§3.5「429 / 超时」行）。

    批量 ingest 会同时起十几个批次，单批重试又会翻倍，很容易把平台限流
    打满——一打满就是整批 429、全部进重试，吞吐反而更低。闸门把**同时
    在飞的请求**限死（默认 4，可按平台配额配），排队不丢请求。
    """
    global _gate
    if _gate is None:
        with _gate_lock:
            if _gate is None:
                n = int(getattr(get_config().embedding, "max_concurrency", 4) or 4)
                _gate = threading.BoundedSemaphore(max(1, n))
    return _gate


def _call_embedding_api_batch(texts: list[str]) -> list[list[float]] | None:
    """Call OpenAI-compatible embedding endpoint with batch input.

    始终使用全局配置的智谱 embedding-3。
    """
    cfg = get_config().embedding
    url = _build_url(cfg.base_url, "/embeddings")
    auth_token = resolve_auth_token(cfg.api_key, cfg.base_url)

    body = {
        "model": cfg.model,
        "input": texts,
    }
    if cfg.model == "embedding-3":
        body["dimensions"] = cfg.dimension

    try:
        with _embedding_gate(), httpx.Client(timeout=60.0) as client:
            resp = client.post(
                url,
                json=body,
                headers={
                    "Authorization": f"Bearer {auth_token}",
                    "Content-Type": "application/json",
                },
            )
            if resp.status_code != 200:
                log.error("Batch embedding API error %s: %s", resp.status_code, resp.text[:200])
                return None

            data = resp.json()
            return [item["embedding"] for item in data["data"]]
    except Exception as e:
        log.error("Batch embedding API call failed: %s", e)
        return None


def _build_url(base_url: str, path: str) -> str:
    """Build full URL from base_url and path."""
    base = base_url.rstrip("/")
    return f"{base}{path}"
