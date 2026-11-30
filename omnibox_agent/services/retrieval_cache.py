"""P2 完整检索缓存与可查询状态双版本（RAG-Agent三阶段升级方案 §19）。

缓存 key 为闭集字段组合（不引入未列出的维度）：

    tool name · canonical tool args / canonical query · effective retrieval
    filters · user_id · canonical sorted account_ids · retrieval result
    schema version · 向量版本 · 详情版本

双版本契约（§19 红线）：
  - SQL 内容详情与向量更新不在同一事务，两者各自维护版本——向量侧由
    向量写入/删除成功后递增（ingestion / vector_sync / chroma_store 写
    路径钩子），详情侧由影响结果的详情更新成功后递增（本进程对
    content_items 只读，无写路径；bump_detail_version 供未来写路径与
    测试调用）；
  - 缓存 key 同时携带两个版本，任一变化即失效——不得只用单一版本字段
    声称两者一致。

向量版本分用户（防缓存雪崩）：版本 = (全局 epoch, 该用户计数)。
带 user_id 的 bump 只递增该用户计数——单篇摄入只失效该用户的缓存，
其他用户不受影响（§19 语义不变：变更用户的可查询状态确实变了）；
无主变更（集合整体重置、按 content_id 删除拿不到属主）递增全局
epoch，失效所有用户。版本表容量到顶时升 epoch 并清空（等价一次
全局失效，语义仍正确）。

存储介质：进程内缓存（dict + TTL），与 rerank_service 分数缓存同构；
TTL 与上限沿用同一口径（3600s / 256 key 量级），不引入外部存储（单进程
部署，检索结果体积可控）。读写均在锁内（8-ticket 线程池并发安全）。
"""

from __future__ import annotations

import json
import logging
import threading
import time
from copy import deepcopy
from typing import Any

from omnibox_agent.core.config import get_config

log = logging.getLogger(__name__)

# 检索结果结构版本：载荷形状变化时递增（旧缓存因 key 变化自然失效）
CACHE_SCHEMA_VERSION = 2

# 向量版本 = (全局 epoch, 分用户计数)：带属主的写入只失效该用户（防雪崩），
# 无主/集合级变更升 epoch 失效全部。
_vector_epoch = 0
_user_vector_versions: dict[str, int] = {}
_USER_VERSION_CAP = 10_000        # 版本表容量上限：到顶升 epoch 并清空
_detail_version = 0

_cache_lock = threading.Lock()
_cache: dict[tuple, tuple[float, Any]] = {}     # key -> (expire_ts, value)
_cache_hits = 0
_cache_misses = 0


# ── 双版本（§19） ────────────────────────────────────────────────────────

def vector_version(user_id: str = "") -> tuple[int, int]:
    """向量侧可查询状态版本：(全局 epoch, 该用户计数)。"""
    with _cache_lock:
        return (_vector_epoch,
                _user_vector_versions.get(str(user_id or ""), 0))


def detail_version() -> int:
    """详情侧可查询状态版本（影响结果的详情更新成功后递增）。"""
    return _detail_version


def bump_vector_version(user_id: str | None = None) -> tuple[int, int]:
    """向量写入/删除提交成功后调用（ingestion / vector_sync / chroma_store）。

    传 user_id（user_code）→ 只递增该用户版本：单篇摄入只失效该用户的
    缓存（防缓存雪崩）。不传 → 递增全局 epoch（集合重置、无属主删除），
    失效所有用户。
    """
    global _vector_epoch
    with _cache_lock:
        if not user_id:
            _vector_epoch += 1
            _user_vector_versions.clear()
        else:
            uid = str(user_id)
            if uid not in _user_vector_versions \
                    and len(_user_vector_versions) >= _USER_VERSION_CAP:
                _vector_epoch += 1
                _user_vector_versions.clear()
            _user_vector_versions[uid] = \
                _user_vector_versions.get(uid, 0) + 1
        _evict_expired_locked(time.time())
        log.debug("retrieval cache: vector version bumped to %r",
                  (_vector_epoch, _user_vector_versions.get(str(user_id or ""), 0)))
        return (_vector_epoch, _user_vector_versions.get(str(user_id or ""), 0))


def bump_detail_version() -> int:
    """影响检索结果的详情更新成功后调用（content_items 写路径，当前进程只读）。

    本进程对 content_items 无写路径（MySQL 由 OmniHub_server 维护，
    ingestion.py 注释明确 read-only）；该入口供未来写路径接入与回归测试
    验证双版本失效，外部进程的详情变更由缓存 TTL 兜底。
    """
    global _detail_version
    _detail_version += 1
    _evict_expired()
    log.debug("retrieval cache: detail version bumped to %d", _detail_version)
    return _detail_version


# ── 缓存 key（闭集，§19） ───────────────────────────────────────────────

def _canon_json(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False,
                      separators=(",", ":"), default=str)


def make_cache_key(
    tool_name: str,
    canonical_args: dict,
    effective_filters: dict,
    user_id: str,
    account_ids: list[str],
) -> tuple:
    """完整检索缓存 key（闭集字段组合）。

    - canonical_args：调度器五段管道第 1 段产出的规范化参数（time_range
      已展开为 time_start/time_end，平台名已归一）；
    - effective_filters：实际生效的检索过滤（QU 继承 + 只收紧 patch 后）。
    """
    return (
        str(tool_name),
        _canon_json(canonical_args or {}),
        _canon_json(effective_filters or {}),
        str(user_id or ""),
        ",".join(sorted(str(a) for a in (account_ids or []))),
        CACHE_SCHEMA_VERSION,
        vector_version(user_id),
        _detail_version,
    )


# ── 缓存读写（线程安全，与 rerank_service 同构） ────────────────────────

def cache_get(key: tuple) -> Any | None:
    """命中返回值的深拷贝（调用方就地改写不污染缓存）；未命中返回 None。"""
    global _cache_hits, _cache_misses
    now = time.time()
    with _cache_lock:
        entry = _cache.get(key)
        if entry is None:
            _cache_misses += 1
            return None
        expire_ts, value = entry
        if expire_ts < now:
            _cache.pop(key, None)
            _cache_misses += 1
            return None
        _cache_hits += 1
        return deepcopy(value)


def cache_stats() -> dict[str, int]:
    """观测入口：命中率分母口径（摄入窗口命中率变化，问题②）。"""
    with _cache_lock:
        _evict_expired_locked(time.time())
        return {"size": len(_cache), "hits": _cache_hits,
                "misses": _cache_misses}


def cache_put(key: tuple, value: Any) -> None:
    """写入（深拷贝入缓存）；超上限时先清过期再按插入序淘汰最旧。"""
    cfg = get_config().retrieval_tools
    ttl = float(cfg.cache_ttl_s)
    cap = int(cfg.cache_max_entries)
    now = time.time()
    with _cache_lock:
        _evict_expired_locked(now)
        while len(_cache) >= cap and _cache:
            _cache.pop(next(iter(_cache)))
        _cache[key] = (now + ttl, deepcopy(value))


def cache_size() -> int:
    with _cache_lock:
        _evict_expired_locked(time.time())
        return len(_cache)


def clear_retrieval_cache() -> None:
    """清空缓存（测试用）。"""
    with _cache_lock:
        _cache.clear()


def _evict_expired(now: float | None = None) -> None:
    with _cache_lock:
        _evict_expired_locked(now if now is not None else time.time())


def _evict_expired_locked(now: float) -> None:
    for k in [k for k, (exp, _) in _cache.items() if exp < now]:
        _cache.pop(k, None)
