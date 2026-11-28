"""离线评估的 trace 读取层（仅离线脚本使用，绝不进请求路径）。

数据源：
  - ask_trace.answer（L3 埋点写入的最终答案文本）
  - ask_trace_event 中 event='qa.retrieve' 的 data.content_ids / hit_count
    （最终进入 prompt 的条目 id 全集，见 services/ask_orchestrator.py 埋点）

所有函数只读、失败返回空列表，不影响线上任何行为。
"""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from datetime import timedelta
from typing import Any

log = logging.getLogger(__name__)


@dataclass
class EvalSample:
    """一条可供离线评估的样本（一次已完成的 ask 请求）。"""

    request_id: str
    trace_id: str | None = None
    user_code: str = ""
    query: str = ""
    route: str | None = None
    answer: str = ""
    duration_ms: int | None = None
    llm_calls: int | None = None
    # qa.retrieve 事件
    retrieved_ids: list[int] = field(default_factory=list)
    hit_count: int | None = None
    rewritten_query: str = ""
    platforms: dict[str, int] = field(default_factory=dict)


def _parse_event_data(raw: Any) -> dict:
    """事件 data 可能是 dict（驱动已反序列化）或 JSON 字符串。"""
    if isinstance(raw, dict):
        return raw
    if isinstance(raw, (bytes, bytearray)):
        try:
            raw = raw.decode("utf-8", errors="ignore")
        except Exception:
            return {}
    if isinstance(raw, str) and raw:
        try:
            parsed = json.loads(raw)
            return parsed if isinstance(parsed, dict) else {}
        except (json.JSONDecodeError, TypeError):
            return {}
    return {}


def _to_int_list(values: Any) -> list[int]:
    out: list[int] = []
    for v in values or []:
        try:
            out.append(int(v))
        except (TypeError, ValueError):
            continue
    return out


def fetch_samples(
    *,
    days: int = 3,
    limit: int = 200,
    user_code: str | None = None,
    with_answer_only: bool = True,
) -> list[EvalSample]:
    """拉取最近 N 天已完成的样本（含答案文本与检索条目 id）。

    Args:
        days: 回溯天数（默认 3，对齐 trace 保留期）
        limit: 最多返回条数
        user_code: 限定用户，None 表示不限
        with_answer_only: 只要已落库答案的样本（L0/L2 评估前提）
    """
    try:
        from sqlalchemy import bindparam, text as _text

        from omnibox_agent.core.database import get_engine
    except Exception as e:
        log.warning("trace_reader: import failed: %s", e)
        return []

    try:
        engine = get_engine()
        with engine.begin() as conn:
            where = ["status = 'done'", "started_at >= (NOW() - INTERVAL :d DAY)"]
            params: dict[str, Any] = {"d": max(1, int(days)), "lim": max(1, int(limit))}
            if with_answer_only:
                where.append("answer IS NOT NULL AND answer <> ''")
            if user_code:
                where.append("user_code = :uc")
                params["uc"] = user_code

            rows = conn.execute(_text(f"""
                SELECT request_id, trace_id, user_code, query, route,
                       answer, duration_ms, llm_calls
                FROM ask_trace
                WHERE {' AND '.join(where)}
                ORDER BY started_at DESC
                LIMIT :lim
            """), params).mappings().all()

            if not rows:
                return []

            ids = [r["request_id"] for r in rows]
            events: dict[str, dict] = {}
            # 事件表按 request_id 批量取（避免 N+1）
            chunk = 200
            for i in range(0, len(ids), chunk):
                part = ids[i:i + chunk]
                ev_rows = conn.execute(
                    _text("""
                        SELECT request_id, data
                        FROM ask_trace_event
                        WHERE event = 'qa.retrieve' AND request_id IN :ids
                    """).bindparams(bindparam("ids", expanding=True)),
                    {"ids": list(part)},
                ).mappings().all()
                for er in ev_rows:
                    d = _parse_event_data(er["data"])
                    if d and er["request_id"] not in events:
                        events[er["request_id"]] = d
    except Exception as e:
        log.warning("trace_reader: fetch failed: %s", e)
        return []

    samples: list[EvalSample] = []
    for r in rows:
        ev = events.get(r["request_id"], {})
        samples.append(EvalSample(
            request_id=r["request_id"],
            trace_id=r["trace_id"],
            user_code=r["user_code"] or "",
            query=r["query"] or "",
            route=r["route"],
            answer=r["answer"] or "",
            duration_ms=r["duration_ms"],
            llm_calls=r["llm_calls"],
            retrieved_ids=_to_int_list(ev.get("content_ids")),
            hit_count=ev.get("hit_count"),
            rewritten_query=ev.get("rewritten_query") or "",
            platforms=ev.get("platforms") or {},
        ))
    return samples


def fetch_items(content_ids: list[int]) -> dict[int, dict]:
    """按 id 取条目标题/摘要（供 L2 判官做依据）。

    离线评估用途：id 均来自该用户当次检索结果，故按 id 直查即可；
    摘要截断 300 字，避免单次判官 prompt 过大。
    """
    if not content_ids:
        return {}
    try:
        from sqlalchemy import bindparam, text as _text

        from omnibox_agent.core.database import get_engine
    except Exception as e:
        log.warning("trace_reader: import failed: %s", e)
        return {}

    ids = [int(c) for c in content_ids if _safe_int(c) is not None][:200]
    if not ids:
        return {}

    try:
        with get_engine().begin() as conn:
            rows = conn.execute(
                _text("""
                    SELECT id, title, summary
                    FROM content_items
                    WHERE id IN :ids
                """).bindparams(bindparam("ids", expanding=True)),
                {"ids": tuple(ids)},
            ).mappings().all()
    except Exception as e:
        log.warning("trace_reader: fetch_items failed: %s", e)
        return {}

    out: dict[int, dict] = {}
    for r in rows:
        summary = (r.get("summary") or "")
        out[int(r["id"])] = {
            "id": int(r["id"]),
            "title": r.get("title") or "",
            "summary": summary[:300],
        }
    return out


def _safe_int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None


