"""Deterministic citation consistency guard and final reference builder."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

CITE_RE = re.compile(r"(?<!!)\[([^\]]*)\]\(content://(\d+)\)")
BARE_CITE_RE = re.compile(r"(?<!\]\()content://(\d+)")
NO_RESULT_RE = re.compile(
    r"(未找到|没有找到|没找到|暂无|没有相关|未收录|不存在相关|"
    r"未能找到|没有符合|不包含相关|未在你的收藏中找到|"
    r"未能在你的收藏中找到|收藏中未找到)"
)
WHOLE_COLLECTION_NO_RESULT_RE = re.compile(
    r"(?:你的|您的)?收藏(?:中|里|库中|库里)?[^。！？\n]{0,24}"
    r"(?:未找到|没有找到|没找到|暂无|未收录|未能找到|没有内容)"
)
GENERIC_TITLES = {"", "条目标题", "标题", "无标题", "content_id", "内容"}


@dataclass
class AnswerGuardResult:
    text: str
    cited_ids: list[int] = field(default_factory=list)
    valid_cited_ids: list[int] = field(default_factory=list)
    fabricated_ids: list[int] = field(default_factory=list)
    platform_conflict_ids: list[int] = field(default_factory=list)
    unsupported_ids: list[int] = field(default_factory=list)
    display_reference_ids: list[int] = field(default_factory=list)
    status: str = "pass"
    reason: str = ""


def _content_id(item: dict[str, Any]) -> int | None:
    value = item.get("content_id")
    if value is None:
        value = item.get("note_id")
    try:
        return int(value)
    except (TypeError, ValueError):
        return None


def _detail_for(content_map: dict[Any, dict], cid: int) -> dict:
    detail = content_map.get(cid)
    if detail is None:
        detail = content_map.get(str(cid))
    return detail if isinstance(detail, dict) else {}


def _item_title(item: dict[str, Any], content_map: dict[Any, dict]) -> str:
    cid = _content_id(item)
    detail = _detail_for(content_map, cid) if cid is not None else {}
    return str(detail.get("title") or item.get("title") or "")


def _item_platform(item: dict[str, Any], content_map: dict[Any, dict]) -> str:
    cid = _content_id(item)
    detail = _detail_for(content_map, cid) if cid is not None else {}
    raw = str(
        detail.get("platform")
        or item.get("platform")
        or detail.get("platform_name")
        or item.get("platform_name")
        or ""
    ).strip()
    if not raw:
        return ""
    try:
        from omnibox_agent.services.query_understanding import PLATFORM_ALIASES
        return PLATFORM_ALIASES.get(raw.lower()) or PLATFORM_ALIASES.get(raw) or raw.lower()
    except Exception:
        return raw.lower()


def _ref_collected_at(item: dict, detail: dict) -> str:
    value = detail.get("collected_at") or item.get("collected_at") or ""
    if hasattr(value, "isoformat"):
        try:
            return value.isoformat(sep=" ")
        except TypeError:
            return value.isoformat()
    return str(value) if value else ""


def _ordered_unique(values: Iterable[int]) -> list[int]:
    out: list[int] = []
    seen: set[int] = set()
    for value in values:
        if value in seen:
            continue
        seen.add(value)
        out.append(value)
    return out


def _mostly_empty(text: str) -> bool:
    compact = re.sub(r"[\s#>*_`\-|:：，。,.!?！？]+", "", text or "")
    return len(compact) < 12


def guard_answer(
    text: str,
    retrieval: Any = None,
    *,
    allowed_ids: Iterable[int] | None = None,
    display_limit: int = 20,
    required_platform: str | None = None,
    enabled: bool = True,
) -> AnswerGuardResult:
    original = text or ""

    items = list(getattr(retrieval, "fused_items", None) or [])
    content_map = dict(getattr(retrieval, "content_map", None) or {})
    item_by_id: dict[int, dict] = {}
    pool_order: list[int] = []
    for item in items:
        cid = _content_id(item)
        if cid is None:
            continue
        item_by_id[cid] = item
        pool_order.append(cid)
    for cid in allowed_ids or []:
        try:
            cid_int = int(cid)
        except (TypeError, ValueError):
            continue
        item_by_id.setdefault(cid_int, {"content_id": cid_int})
        if cid_int not in pool_order:
            pool_order.append(cid_int)
    pool_order = _ordered_unique(pool_order)

    if not pool_order:
        return AnswerGuardResult(text=original)
    if not enabled:
        return AnswerGuardResult(
            text=original,
            display_reference_ids=pool_order[:max(0, int(display_limit))],
        )

    cited_order: list[int] = []
    valid_order: list[int] = []
    fabricated_order: list[int] = []
    platform_conflict_order: list[int] = []
    required = ""
    if required_platform:
        try:
            from omnibox_agent.services.query_understanding import PLATFORM_ALIASES
            required = (
                PLATFORM_ALIASES.get(str(required_platform).lower())
                or PLATFORM_ALIASES.get(str(required_platform))
                or str(required_platform).lower()
            )
        except Exception:
            required = str(required_platform).lower()

    def _replace_markdown(match: re.Match[str]) -> str:
        label = match.group(1)
        cid = int(match.group(2))
        cited_order.append(cid)
        if cid not in item_by_id:
            fabricated_order.append(cid)
            return label.strip() or "已移除引用"
        if required and _item_platform(item_by_id[cid], content_map) != required:
            platform_conflict_order.append(cid)
            return label.strip() or "已移除引用"
        valid_order.append(cid)
        title = _item_title(item_by_id[cid], content_map)
        return f"[{title}](content://{cid})" if title else f"[{label}](content://{cid})"

    repaired = CITE_RE.sub(_replace_markdown, original)

    def _replace_bare(match: re.Match[str]) -> str:
        cid = int(match.group(1))
        cited_order.append(cid)
        if cid not in item_by_id:
            fabricated_order.append(cid)
            return ""
        if required and _item_platform(item_by_id[cid], content_map) != required:
            platform_conflict_order.append(cid)
            return ""
        valid_order.append(cid)
        title = _item_title(item_by_id[cid], content_map)
        return f"[{title}](content://{cid})" if title else f"content://{cid}"

    repaired = BARE_CITE_RE.sub(_replace_bare, repaired)

    cited = _ordered_unique(cited_order)
    valid = _ordered_unique(valid_order)
    fabricated = _ordered_unique(fabricated_order)
    platform_conflict = _ordered_unique(platform_conflict_order)
    no_result = bool(NO_RESULT_RE.search(repaired))
    whole_no_result = bool(WHOLE_COLLECTION_NO_RESULT_RE.search(repaired)) or _mostly_empty(repaired)
    reason = ""

    if fabricated and not valid and _mostly_empty(repaired):
        repaired = "未在你的收藏中找到相关内容。"
        status = "degraded"
        reason = "all_fabricated_no_supported_text"
        display_ids: list[int] = []
    elif fabricated or platform_conflict:
        status = "repaired"
        reason = (
            "fabricated_reference_removed"
            if fabricated
            else "platform_conflict_reference_removed"
        )
        display_ids = valid[:max(0, int(display_limit))]
    elif cited and whole_no_result:
        status = "repaired"
        reason = "no_result_with_citations"
        display_ids = valid[:max(0, int(display_limit))]
    elif cited:
        status = "pass"
        if no_result:
            reason = "partial_no_result_with_citations"
        display_ids = valid[:max(0, int(display_limit))]
    elif no_result:
        status = "pass"
        reason = "no_result_without_citations"
        display_ids = []
    else:
        status = "pass"
        display_ids = []

    return AnswerGuardResult(
        text=repaired,
        cited_ids=cited,
        valid_cited_ids=valid,
        fabricated_ids=fabricated,
        platform_conflict_ids=platform_conflict,
        display_reference_ids=_ordered_unique(display_ids),
        status=status,
        reason=reason,
    )


def build_final_references(
    guard: AnswerGuardResult,
    retrieval: Any = None,
    *,
    details: Iterable[dict] | None = None,
) -> list[dict]:
    items = list(getattr(retrieval, "fused_items", None) or [])
    content_map = dict(getattr(retrieval, "content_map", None) or {})
    item_by_id = {
        cid: item
        for item in items
        if (cid := _content_id(item)) is not None
    }
    detail_by_id: dict[int, dict] = {}
    for detail in details or []:
        try:
            cid = int(detail.get("id"))
        except (TypeError, ValueError):
            continue
        detail_by_id[cid] = detail

    refs: list[dict] = []
    for cid in guard.display_reference_ids:
        item = item_by_id.get(cid, {})
        detail = detail_by_id.get(cid) or _detail_for(content_map, cid)
        title = detail.get("title") or item.get("title") or ""
        if not title and not detail:
            continue
        refs.append({
            "id": cid,
            "title": title,
            "cover": detail.get("cover") or item.get("cover") or "",
            "platformName": detail.get("platform_name") or item.get("platform_name") or "",
            "authorName": detail.get("author_name") or item.get("author_name") or "",
            "originalUrl": detail.get("original_url") or item.get("original_url") or "",
            "collectedAt": _ref_collected_at(item, detail),
        })
    return refs
