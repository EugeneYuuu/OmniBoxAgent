"""Build the first-pass retrieval plan from Query Understanding output.

The planning contract mirrors Khoj's multi-query search: Query Understanding
produces a small set of focused, diverse queries; the retriever executes them
with the same structured filters and merges the unfinalized pools. The planner
does not invent additional semantics when the model produced no subqueries.
"""

from __future__ import annotations

from typing import Any

from omnibox_agent.models.query import Intent, QueryUnderstandingResult
from omnibox_agent.services.multi_query_retrieval import (
    PlannedSubQuery,
    QueryPlan,
)


def _normalize_query(value: str) -> str:
    return " ".join(str(value or "").strip().lower().split())


def supports_multi_query(qu: QueryUnderstandingResult) -> bool:
    """Structural gate: deterministic filters/count paths stay single-query."""
    if qu.intent in (Intent.COUNT, Intent.EXIST_CHECK):
        return False
    if qu.recency or qu.time_range_start or qu.time_range_end:
        return False
    if getattr(qu, "want_classify", False):
        return False
    return True


def build_query_plan(
    qu: QueryUnderstandingResult,
    original_query: str = "",
    *,
    max_queries: int = 3,
) -> QueryPlan:
    """Create an ordered query plan while preserving the original query first."""
    primary = (
        qu.embedding_query
        or qu.resolved_query
        or original_query
        or ""
    ).strip()
    plan = QueryPlan(original_query=original_query or qu.resolved_query or primary)
    if not primary:
        return plan

    seen = {_normalize_query(primary)}
    subqueries = [
        PlannedSubQuery(
            id="main",
            query=primary,
            priority=0,
            filters_patch={},
        )
    ]
    if not supports_multi_query(qu):
        plan.subqueries = subqueries
        plan.eligible = False
        return plan

    limit = max(1, min(3, int(max_queries or 1)))
    for value in getattr(qu, "subqueries", None) or []:
        query = str(value or "").strip()
        key = _normalize_query(query)
        if not query or key in seen:
            continue
        seen.add(key)
        subqueries.append(PlannedSubQuery(
            id=f"sub{len(subqueries)}",
            query=query,
            priority=len(subqueries),
            filters_patch={},
        ))
        if len(subqueries) >= limit:
            break

    plan.subqueries = subqueries
    plan.eligible = len(subqueries) > 1
    return plan


def plan_metadata(plan: QueryPlan) -> dict[str, Any]:
    return {
        "eligible": bool(plan.eligible),
        "queries": [item.query for item in plan.subqueries],
    }
