"""L3 线上反馈层：记录/汇总用户对答案的显式打分。

设计要点（对主链路零影响）：
  - 独立表 `ask_trace_feedback`，与 ask_trace 解耦（避免对热表再 ALTER）；
  - 写入走与 trace 同款 fail-open 约定：任何异常只 warn，绝不抛给调用方；
  - 本模块不做任何生成/检索决策，只负责"记下来"和"汇总出来"；
  - 反馈由后端（OmniHub_server）在用户点赞/点踩时调用 record_feedback()。

留存：反馈表不随 trace 的 3 天清理删除（评估需要长期趋势），如需清理请单独执行。
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from typing import Any

log = logging.getLogger(__name__)

# rating 语义：5 = 赞，1 = 踩，其余数值保留给未来细分
VALID_RATINGS = (1, 2, 3, 4, 5)

# 反馈表**懒创建**：不放进 trace_store._DDL，避免建表权限不足时连带
# 打断 ask_trace/ask_trace_event 的 bootstrap（详见 trace_store._DDL 注释）。
_FEEDBACK_DDL = """
CREATE TABLE IF NOT EXISTS ask_trace_feedback (
  id BIGINT UNSIGNED AUTO_INCREMENT PRIMARY KEY,
  request_id VARCHAR(64) NOT NULL,
  user_code  VARCHAR(64) NOT NULL,
  rating     TINYINT      NULL,
  note       VARCHAR(200) NULL,
  created_at DATETIME(3)  NOT NULL,
  KEY idx_request (request_id),
  KEY idx_user_created (user_code, created_at)
) ENGINE=InnoDB DEFAULT CHARSET=utf8mb4
"""

_feedback_table_ready = False


def _ensure_feedback_table() -> bool:
    """首次写入时建表（幂等，失败仅 warn；反馈能力可缺席，不影响主链路）。"""
    global _feedback_table_ready
    if _feedback_table_ready:
        return True
    try:
        from sqlalchemy import text

        from omnibox_agent.core.database import get_engine

        with get_engine().begin() as conn:
            conn.execute(text(_FEEDBACK_DDL))
        _feedback_table_ready = True
        return True
    except Exception as e:
        log.warning("feedback: ensure table failed: %s", e)
        return False


def record_feedback(
    request_id: str,
    user_code: str = "",
    rating: int | None = None,
    note: str | None = None,
) -> bool:
    """记录一条反馈（fail-open，失败仅 warn 并返回 False）。"""
    if not request_id:
        return False
    try:
        from sqlalchemy import text

        from omnibox_agent.core.database import get_engine
    except Exception as e:
        log.warning("feedback: import failed: %s", e)
        return False

    if not _ensure_feedback_table():
        return False

    try:
        if rating is not None:
            try:
                rating = int(rating)
            except (TypeError, ValueError):
                rating = None
            if rating not in VALID_RATINGS:
                rating = None
        if note:
            note = str(note)[:200]

        with get_engine().begin() as conn:
            conn.execute(text("""
                INSERT INTO ask_trace_feedback
                  (request_id, user_code, rating, note, created_at)
                VALUES
                  (:request_id, :user_code, :rating, :note, :created_at)
            """), {
                "request_id": str(request_id)[:64],
                "user_code": (user_code or "")[:64],
                "rating": rating,
                "note": note,
                "created_at": datetime.now(timezone.utc).replace(tzinfo=None),
            })
        return True
    except Exception as e:
        log.warning("feedback: record failed (request_id=%s): %s", request_id, e)
        return False


def feedback_summary(days: int = 7, user_code: str | None = None) -> dict[str, Any]:
    """汇总最近 N 天反馈（用于 L3 报表）。失败返回空汇总。"""
    out: dict[str, Any] = {
        "days": days, "total": 0, "rated": 0,
        "positive": 0, "negative": 0, "satisfaction": 0.0,
        "top_notes": [],
    }
    try:
        from sqlalchemy import text

        from omnibox_agent.core.database import get_engine
    except Exception as e:
        log.warning("feedback: import failed: %s", e)
        return out

    try:
        params: dict[str, Any] = {"d": max(1, int(days))}
        where = ["created_at >= (NOW() - INTERVAL :d DAY)"]
        if user_code:
            where.append("user_code = :uc")
            params["uc"] = user_code

        with get_engine().begin() as conn:
            rows = conn.execute(text(f"""
                SELECT rating, note, COUNT(*) AS n
                FROM ask_trace_feedback
                WHERE {' AND '.join(where)}
                GROUP BY rating, note
            """), params).mappings().all()

            notes = conn.execute(text(f"""
                SELECT note, COUNT(*) AS n
                FROM ask_trace_feedback
                WHERE {' AND '.join(where)} AND note IS NOT NULL AND note <> ''
                GROUP BY note ORDER BY n DESC LIMIT 10
            """), params).mappings().all()
    except Exception as e:
        log.warning("feedback: summary failed: %s", e)
        return out

    total = sum(int(r["n"]) for r in rows)
    rated = sum(int(r["n"]) for r in rows if r["rating"] is not None)
    pos = sum(int(r["n"]) for r in rows if (r["rating"] or 0) >= 4)
    neg = sum(int(r["n"]) for r in rows if (r["rating"] or 0) <= 2)

    out["total"] = total
    out["rated"] = rated
    out["positive"] = pos
    out["negative"] = neg
    out["satisfaction"] = round(pos / rated, 4) if rated else 0.0
    out["top_notes"] = [(r["note"], int(r["n"])) for r in notes]
    return out
