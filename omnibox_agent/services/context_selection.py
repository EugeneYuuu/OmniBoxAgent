"""Diversity and aspect coverage selection after reranking.

The selection stage follows two established retrieval patterns:

- MMR from LangChain: maximize lambda * relevance - (1-lambda) * redundancy.
- Aspect/subquery coverage from decomposed retrieval systems such as RAGFlow:
  at least one high-confidence candidate should cover each requested facet.

The implementation is deterministic and reuses already-returned candidates. It
never introduces evidence outside the reranked pool.
"""

from __future__ import annotations

import re
from typing import Any, Iterable

from omnibox_agent.services.quality_gate import combo_score

_ASPECT_PATTERNS: dict[str, str] = {
    "价格": r"多少钱|价格|价位|收费|花费|预算|人均|￥|¥",
    "地址": r"地址|在哪|位置|哪里|路线|怎么去",
    "营业时间": r"营业|几点|开门|关门|营业时间",
    "口味": r"口味|好吃|味道|口感|好喝",
    "优缺点": r"优缺点|优点|缺点|避坑|值得|推荐",
    "环境": r"环境|安静|氛围|装修",
    "设施": r"插座|停车|WiFi|wifi|座位|工位",
    "作者": r"作者|博主|UP主|up主",
}
_TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z0-9]{2,}")


def _item_text(item: dict) -> str:
    return "\n".join(
        str(item.get(key) or "")
        for key in ("title", "document", "summary", "tags", "matched_entities")
    )


def _tokens(text: str) -> list[str]:
    """Lightweight overlap tokens; no network or embedding call."""
    from omnibox_agent.services.bm25_search import tokenize

    values = [str(value) for value in tokenize(text or "") if len(str(value).strip()) >= 2]
    if values:
        return values
    return [value.lower() for value in _TOKEN_RE.findall(text or "")]


def requirement_covered(item: dict, requirement: str) -> bool:
    text = _item_text(item)
    value = str(requirement or "").strip()
    if not value:
        return False
    pattern = _ASPECT_PATTERNS.get(value)
    if pattern and re.search(pattern, text, re.IGNORECASE):
        return True
    wanted = set(_tokens(value))
    if not wanted:
        return value in text
    present = set(_tokens(text))
    return len(wanted & present) / len(wanted) >= 0.5


def _features(item: dict) -> set[str]:
    """Character bigrams provide a cheap, language-agnostic diversity signal."""
    text = "\n".join((
        str(item.get("title") or ""),
        str(item.get("document") or "")[:800],
        str(item.get("tags") or ""),
        str(item.get("matched_entities") or ""),
    ))
    compact = re.sub(r"\s+", "", text.lower())
    if len(compact) < 2:
        return {compact} if compact else set()
    return {compact[i:i + 2] for i in range(len(compact) - 1)}


def _similarity(left: set[str], right: set[str]) -> float:
    if not left or not right:
        return 0.0
    return len(left & right) / len(left | right)


def select_with_coverage(
    items: list[dict],
    requirements: Iterable[str],
    *,
    lambda_mult: float = 0.72,
) -> tuple[list[dict], list[str]]:
    """Select reranked items with required-aspect coverage and MMR diversity.

    Args:
        items: already reranked candidates, comments excluded by the caller.
        requirements: required aspects or focused subquery strings.
        lambda_mult: LangChain-style relevance/diversity balance.

    Returns:
        (ordered items, requirements covered by the selected prefix)
    """
    if len(items) <= 1:
        return list(items), []

    ordered = sorted(items, key=combo_score, reverse=True)
    requirements = [str(value).strip() for value in requirements if str(value).strip()]
    max_score = max((combo_score(item) for item in ordered), default=0.0) or 1.0
    selected: list[dict] = [ordered[0]]
    remaining = ordered[1:]
    covered: list[str] = []

    for requirement in requirements:
        if any(requirement_covered(item, requirement) for item in selected):
            covered.append(requirement)
            continue
        candidates = [
            item for item in remaining if requirement_covered(item, requirement)
        ]
        if not candidates:
            continue
        chosen = max(candidates, key=combo_score)
        selected.append(chosen)
        remaining.remove(chosen)
        covered.append(requirement)

    feature_map = {id(item): _features(item) for item in ordered}
    while remaining:
        selected_features = [feature_map[id(item)] for item in selected]
        best = None
        best_score = float("-inf")
        for item in remaining:
            relevance = combo_score(item) / max_score
            redundancy = max(
                (_similarity(feature_map[id(item)], existing)
                 for existing in selected_features),
                default=0.0,
            )
            score = float(lambda_mult) * relevance - (1.0 - float(lambda_mult)) * redundancy
            if score > best_score:
                best = item
                best_score = score
        if best is None:
            break
        selected.append(best)
        remaining.remove(best)
    return selected, covered
