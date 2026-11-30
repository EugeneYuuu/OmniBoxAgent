"""SQL data layer: tenant-scoped content lookups + plain filtered counts.

Retrieval is vector-driven (ChromaDB embedding); only the SQL functions
still used by the pipeline live here.
"""

import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any

from sqlalchemy import text

from omnibox_agent.core.database import get_session

log = logging.getLogger(__name__)


def resolve_user_id(user_code: str) -> int | None:
    """Map a public user_code (string, e.g. 'AbXyZwQr1785932997') to the
    internal bigint users.id that platform_accounts / user_ai_config reference.

    The frontend identifies users by user_code (8-char random + timestamp);
    MySQL stores the internal integer id. This resolver bridges the two so the
    rest of the pipeline can keep treating user_id as the public user_code.
    Returns None if the code is unknown.
    """
    if not user_code:
        return None
    session = get_session()
    try:
        row = session.execute(
            text("SELECT id FROM users WHERE user_code = :code"),
            {"code": user_code},
        ).fetchone()
        return row[0] if row else None
    except Exception as e:
        log.warning("resolve_user_id failed for %r: %r", user_code, e)
        return None
    finally:
        session.close()


def get_account_ids(user_id: str) -> list[str]:
    """Return the platform_accounts.id values (as strings) belonging to the
    user identified by user_code. These are what content_items.account_id
    references for tenant-scoped MySQL retrieval.

    user_id is the public user_code; it is resolved to the internal bigint id
    before querying platform_accounts.user_id (which is a bigint column).
    """
    internal = resolve_user_id(user_id)
    if internal is None:
        return []
    session = get_session()
    try:
        result = session.execute(
            text("SELECT id FROM platform_accounts WHERE user_id = :uid"),
            {"uid": internal},
        )
        return [str(row[0]) for row in result.fetchall()]
    finally:
        session.close()


def get_content_by_ids(content_ids: list[int], account_ids: list[str]) -> list[dict]:
    if not content_ids:
        return []
    session = get_session()
    try:
        result = session.execute(
            text("""
                SELECT c.id, c.title, c.summary, c.platform, c.platform_name,
                       c.author_name, c.cover, c.original_url, c.collected_at,
                       c.updated_at
                FROM content_items c
                WHERE c.id IN :ids AND c.account_id IN :aids
            """),
            {"ids": tuple(content_ids), "aids": tuple(account_ids)},
        )
        return [dict(row._mapping) for row in result.fetchall()]
    finally:
        session.close()


@dataclass(frozen=True)
class CountQueryResult:
    ok: bool
    total: int = 0
    platform_dist: dict[str, int] = field(default_factory=dict)
    error: str = ""


def count_with_filters_checked(
    account_ids: list[str],
    time_start: datetime | None = None,
    time_end: datetime | None = None,
    platform: str | None = None,
    favorite_only: bool = True,
    keywords: list[str] | None = None,
    author: str | None = None,
    content_kind: str | None = None,
) -> CountQueryResult:
    if not account_ids:
        return CountQueryResult(ok=False, error="account_ids is empty")

    conditions = ["c.account_id IN :aids"]
    params: dict[str, Any] = {"aids": tuple(account_ids)}
    if time_start:
        conditions.append("c.collected_at >= :ts")
        params["ts"] = time_start
    if time_end:
        conditions.append("c.collected_at <= :te")
        params["te"] = time_end
    if platform:
        conditions.append("c.platform = :plat")
        params["plat"] = platform
    if author:
        conditions.append("lower(c.author_name) = lower(:author)")
        params["author"] = author
    kind_sql = _content_kind_sql(content_kind)
    if kind_sql:
        conditions.append(kind_sql)

    terms = [str(k).strip() for k in (keywords or []) if str(k).strip()]
    if terms:
        conditions.append(
            "(MATCH(c.title, c.summary) AGAINST (:kw IN NATURAL LANGUAGE MODE) "
            "OR EXISTS ("
            "SELECT 1 FROM content_tags ct "
            "WHERE ct.content_item_id = c.id AND ct.tag_name IN :kws"
            "))"
        )
        params["kw"] = " ".join(terms)
        params["kws"] = tuple(terms)

    where_clause = " AND ".join(conditions)
    sql = (
        "SELECT COALESCE(c.platform_name, c.platform, 'unknown') AS platform_name, "
        "COUNT(DISTINCT c.id) AS item_count "
        "FROM content_items c "
        f"WHERE {where_clause} "
        "GROUP BY COALESCE(c.platform_name, c.platform, 'unknown')"
    )

    try:
        session = get_session()
        try:
            rows = session.execute(text(sql), params).fetchall()
        finally:
            session.close()
    except Exception as e:
        log.warning("Exact count query failed: %r", e)
        return CountQueryResult(ok=False, error=str(e))

    platform_dist: dict[str, int] = {}
    for row in rows:
        name = str(row[0] or "unknown")
        count = int(row[1] or 0)
        if count > 0:
            platform_dist[name] = platform_dist.get(name, 0) + count
    return CountQueryResult(
        ok=True,
        total=sum(platform_dist.values()),
        platform_dist=platform_dist,
    )


def count_with_filters(
    account_ids: list[str],
    time_start: datetime | None = None,
    time_end: datetime | None = None,
    platform: str | None = None,
    favorite_only: bool = True,
    keywords: list[str] | None = None,
    author: str | None = None,
    content_kind: str | None = None,
) -> int:
    """Count user content with optional structured and semantic filters.

    A full-text/index failure must surface to the caller. Falling back to an
    unfiltered count would turn a service failure into a plausible-looking
    but incorrect total.
    """
    if not account_ids:
        return 0
    session = None
    try:
        session = get_session()
        conditions = ["c.account_id IN :aids"]
        params: dict[str, Any] = {"aids": tuple(account_ids)}

        if time_start:
            conditions.append("c.collected_at >= :ts")
            params["ts"] = time_start
        if time_end:
            conditions.append("c.collected_at <= :te")
            params["te"] = time_end
        if platform:
            conditions.append("c.platform = :plat")
            params["plat"] = platform
        if author:
            conditions.append("lower(c.author_name) = lower(:author)")
            params["author"] = author
        kind_sql = _content_kind_sql(content_kind)
        if kind_sql:
            conditions.append(kind_sql)
        terms = [str(k).strip() for k in (keywords or []) if str(k).strip()]
        if terms:
            conditions.append(
                "(MATCH(c.title, c.summary) AGAINST (:kw IN NATURAL LANGUAGE MODE) "
                "OR EXISTS ("
                "SELECT 1 FROM content_tags ct "
                "WHERE ct.content_item_id = c.id AND ct.tag_name IN :kws"
                "))"
            )
            params["kw"] = " ".join(terms)
            params["kws"] = tuple(terms)

        where_clause = " AND ".join(conditions)
        sql = f"SELECT COUNT(DISTINCT c.id) FROM content_items c WHERE {where_clause}"
        result = session.execute(text(sql), params)
        return result.scalar() or 0
    except Exception as e:
        log.warning("Count query failed: %r", e)
        raise RuntimeError(f"count unavailable: {e}") from e
    finally:
        if session is not None:
            session.close()


def get_all_content_for_user(account_ids: list[str], favorite_only: bool = True) -> list[dict]:
    """库内内容即收藏。"""
    session = get_session()
    try:
        conditions = ["c.account_id IN :aids"]
        params = {"aids": tuple(account_ids)}
        where_clause = " AND ".join(conditions)
        sql = f"""
            SELECT c.id, c.title, c.summary, c.platform, c.platform_name,
                   c.author_name, c.cover, c.original_url, c.collected_at,
                   c.updated_at, c.account_id
            FROM content_items c WHERE {where_clause}
        """
        result = session.execute(text(sql), params)
        return [dict(row._mapping) for row in result.fetchall()]
    finally:
        session.close()


def list_content_by_filters(
    account_ids: list[str],
    *,
    time_start: datetime | None = None,
    time_end: datetime | None = None,
    platform: str | None = None,
    author: str | None = None,
    content_kind: str | None = None,
    limit: int | None = None,
) -> list[dict]:
    """Exact, tenant-scoped filtered listing without lexical matching."""
    if not account_ids:
        return []
    from omnibox_agent.services.time_filter import sql_time_bound

    conditions = ["c.account_id IN :aids"]
    params: dict[str, Any] = {"aids": tuple(account_ids)}
    start = sql_time_bound(time_start)
    end = sql_time_bound(time_end)
    if start is not None:
        conditions.append("c.collected_at >= :ts")
        params["ts"] = start
    if end is not None:
        conditions.append("c.collected_at <= :te")
        params["te"] = end
    if platform:
        conditions.append("c.platform = :plat")
        params["plat"] = platform
    if author:
        conditions.append("lower(c.author_name) = lower(:author)")
        params["author"] = author
    kind_sql = _content_kind_sql(content_kind)
    if kind_sql:
        conditions.append(kind_sql)
    sql = (
        "SELECT c.id AS content_id, c.title, c.summary, c.platform, "
        "c.platform_name, c.author_name, c.cover, c.original_url, "
        "c.collected_at, c.updated_at "
        "FROM content_items c "
        f"WHERE {' AND '.join(conditions)} "
        "ORDER BY c.collected_at DESC, c.id DESC"
    )
    if limit and int(limit) > 0:
        sql += " LIMIT :limit"
        params["limit"] = int(limit)
    session = get_session()
    try:
        rows = session.execute(text(sql), params).fetchall()
        return [dict(row._mapping) for row in rows]
    finally:
        session.close()


def _content_kind_sql(content_kind: str | None) -> str | None:
    kind = str(content_kind or "").strip().lower()
    has_video = "(c.video_url IS NOT NULL AND c.video_url <> '')"
    has_image = (
        "(EXISTS (SELECT 1 FROM content_images ci "
        "WHERE ci.content_item_id = c.id))"
    )
    if kind == "video":
        return has_video
    if kind == "image":
        return has_image
    if kind == "mixed":
        return f"{has_image} AND {has_video}"
    if kind == "text":
        return f"NOT {has_image} AND NOT {has_video}"
    return None
