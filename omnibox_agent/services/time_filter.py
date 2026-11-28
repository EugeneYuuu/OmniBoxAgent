"""Shared explicit-time-window semantics.

``recency`` is a ranking preference. A hard time window exists only when at
least one of ``time_range_start`` / ``time_range_end`` is present.
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any, Iterable

CST = timezone(timedelta(hours=8))


def normalize_time_bound(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=CST)
    return value.astimezone(CST)


def explicit_time_window(qu: Any) -> tuple[datetime | None, datetime | None]:
    return (
        normalize_time_bound(getattr(qu, "time_range_start", None)),
        normalize_time_bound(getattr(qu, "time_range_end", None)),
    )


def has_explicit_time_window(qu: Any) -> bool:
    start, end = explicit_time_window(qu)
    return start is not None or end is not None


def sql_time_bound(value: datetime | None) -> datetime | None:
    """MySQL stores naive local datetimes; pass CST wall time without tzinfo."""
    normalized = normalize_time_bound(value)
    return normalized.replace(tzinfo=None) if normalized is not None else None


def parse_collected_at(value: Any, collected_ts: Any = None) -> datetime | None:
    try:
        ts = int(collected_ts or 0)
    except (TypeError, ValueError):
        ts = 0
    if ts > 0:
        return datetime.fromtimestamp(ts, tz=CST)
    if isinstance(value, datetime):
        return normalize_time_bound(value)
    text = str(value or "").strip()
    if not text:
        return None
    text = text.replace("T", " ").strip()
    for fmt, width in (
        ("%Y-%m-%d %H:%M:%S.%f", 26),
        ("%Y-%m-%d %H:%M:%S", 19),
        ("%Y-%m-%d", 10),
    ):
        try:
            parsed = datetime.strptime(text[:width], fmt)
            return parsed.replace(tzinfo=CST)
        except ValueError:
            continue
    try:
        return normalize_time_bound(datetime.fromisoformat(text))
    except ValueError:
        return None


def item_in_time_window(
    item: dict,
    start: datetime | None,
    end: datetime | None,
) -> bool:
    """Explicit time windows are fail-closed for unknown collection time."""
    if start is None and end is None:
        return True
    start = normalize_time_bound(start)
    end = normalize_time_bound(end)
    collected = parse_collected_at(
        item.get("collected_at"),
        item.get("collected_ts"),
    )
    if collected is None:
        return False
    if start is not None and collected < start:
        return False
    if end is not None and collected > end:
        return False
    return True


def filter_items_by_time(
    items: Iterable[dict],
    start: datetime | None,
    end: datetime | None,
) -> list[dict]:
    if start is None and end is None:
        return list(items or [])
    return [item for item in (items or []) if item_in_time_window(item, start, end)]
