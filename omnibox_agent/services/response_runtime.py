"""Request-mode budgets and evidence helpers for the response runtime.

The runtime is deliberately independent from the HTTP layer so the QA and
Creative graphs can share the same deterministic policy in tests and in
production.
"""

from __future__ import annotations

import hashlib
import json
import re
import time
from dataclasses import dataclass, field
from enum import Enum
from typing import Any, Iterable


class ResponseMode(str, Enum):
    QUICK = "quick"
    STANDARD = "standard"
    DEEP = "deep"


@dataclass(frozen=True)
class EvidencePolicy:
    min_objectives: int
    max_objectives: int
    gap_fill_rounds: int


EVIDENCE_POLICIES: dict[ResponseMode, EvidencePolicy] = {
    ResponseMode.QUICK: EvidencePolicy(1, 2, 0),
    ResponseMode.STANDARD: EvidencePolicy(2, 4, 0),
    ResponseMode.DEEP: EvidencePolicy(2, 5, 1),
}


def normalize_response_mode(value: str | ResponseMode | None) -> ResponseMode:
    """Return the explicit mode, with legacy/omitted requests using standard.

    ``standard`` is the compatibility profile: it preserves the existing
    Creative workflow while making its budget bounds observable.
    """
    if value is None or value == "":
        return ResponseMode.STANDARD
    if isinstance(value, ResponseMode):
        return value
    try:
        return ResponseMode(str(value).strip().lower())
    except ValueError as exc:
        allowed = ", ".join(mode.value for mode in ResponseMode)
        raise ValueError(f"response_mode must be one of: {allowed}") from exc


def resolve_response_mode(
    requested: str | ResponseMode | None,
    resume_context: dict[str, Any] | None,
) -> ResponseMode:
    """An explicit clarify resume must retain the original request mode."""
    saved = (resume_context or {}).get("response_mode")
    return normalize_response_mode(saved if saved else requested)


@dataclass
class RequestRuntimeBudget:
    """Monotonic research/writer budget for one request.

    Research must stop before the writer reserve. The writer stage gets its
    own deadline, so a slow retrieval or evidence pass cannot starve the
    final response.
    """

    mode: ResponseMode
    research_budget_s: float
    writer_reserve_s: float
    max_additional_searches: int
    started_at: float = field(default_factory=time.monotonic)
    research_started_at: float | None = None
    writer_started_at: float | None = None
    evidence_target_count: int = 0
    gap_fill_rounds: int = 0

    @property
    def research_deadline(self) -> float:
        return self.started_at + max(0.0, float(self.research_budget_s))

    @property
    def writer_deadline(self) -> float:
        return self.research_deadline + max(0.0, float(self.writer_reserve_s))

    def remaining_research_seconds(self) -> float:
        return max(0.0, self.research_deadline - time.monotonic())

    def remaining_writer_seconds(self) -> float:
        return max(0.0, self.writer_deadline - time.monotonic())

    def research_allowed(self) -> bool:
        return self.remaining_research_seconds() > 0

    def writer_allowed(self) -> bool:
        return self.remaining_writer_seconds() > 0

    def research_timeout(self, fallback_s: float) -> float:
        """Clamp an existing per-task timeout to the shared research budget."""
        return max(0.0, min(float(fallback_s), self.remaining_research_seconds()))

    def writer_timeout(self, fallback_s: float) -> float:
        # Writer may consume research time that was not used, plus its hard
        # reserve. If research ran to its deadline, only the reserve remains.
        available = (
            self.remaining_research_seconds()
            + self.remaining_writer_seconds()
        )
        return max(0.0, min(float(fallback_s), available))

    def clamp_additional_searches(self, configured: int) -> int:
        return max(0, min(int(configured), int(self.max_additional_searches)))

    def begin_research(self) -> None:
        if self.research_started_at is None:
            self.research_started_at = time.monotonic()

    def begin_writer(self) -> None:
        if self.writer_started_at is None:
            self.writer_started_at = time.monotonic()

    def snapshot(self) -> dict[str, Any]:
        now = time.monotonic()
        return {
            "mode": self.mode.value,
            "research_budget_s": round(float(self.research_budget_s), 3),
            "writer_reserve_s": round(float(self.writer_reserve_s), 3),
            "max_additional_searches": int(self.max_additional_searches),
            "research_remaining_s": round(max(0.0, self.research_deadline - now), 3),
            "writer_remaining_s": round(max(0.0, self.writer_deadline - now), 3),
            "evidence_target_count": int(self.evidence_target_count),
            "gap_fill_rounds": int(self.gap_fill_rounds),
            "research_started": self.research_started_at is not None,
            "writer_started": self.writer_started_at is not None,
        }


def build_request_budget(mode: str | ResponseMode | None, cfg: Any) -> RequestRuntimeBudget:
    """Build a request budget from the app configuration."""
    profile = normalize_response_mode(mode)
    runtime_cfg = getattr(cfg, "response_runtime")
    research_budget = float(getattr(runtime_cfg, f"{profile.value}_research_budget_s"))
    writer_reserve = float(getattr(runtime_cfg, f"{profile.value}_writer_reserve_s"))
    max_additional = int(getattr(
        runtime_cfg, f"{profile.value}_max_additional_searches"))
    policy = EVIDENCE_POLICIES[profile]
    return RequestRuntimeBudget(
        mode=profile,
        research_budget_s=max(0.0, research_budget),
        writer_reserve_s=max(0.0, writer_reserve),
        max_additional_searches=max(0, max_additional),
        evidence_target_count=policy.max_objectives,
        gap_fill_rounds=policy.gap_fill_rounds,
    )


def ensure_request_budget(ctx: Any, cfg: Any = None) -> RequestRuntimeBudget:
    """Get or lazily create the request budget stored on ``ctx``."""
    artifacts = getattr(ctx, "artifacts", None)
    if artifacts is None:
        artifacts = {}
        ctx.artifacts = artifacts
    budget = artifacts.get("response_budget")
    if isinstance(budget, RequestRuntimeBudget):
        return budget
    if cfg is None:
        from omnibox_agent.core.config import get_config

        cfg = get_config()
    mode = (getattr(ctx, "input", None) or {}).get("response_mode")
    budget = build_request_budget(mode, cfg)
    artifacts["response_budget"] = budget
    return budget


def apply_evidence_policy(
    tasks: Iterable[Any], budget: RequestRuntimeBudget,
) -> list[str]:
    """Return bounded, de-duplicated canonical evidence objectives.

    The planner may already provide objectives. If it does not (legacy
    snapshots or older plans), the task query is the canonical objective.
    """
    objectives: list[str] = []
    seen: set[str] = set()
    for task in tasks:
        if getattr(task, "type", "section") != "section":
            continue
        raw_items = getattr(task, "evidence_objectives", None) or [
            getattr(task, "query", "")
        ]
        for raw in raw_items:
            objective = _canonical_text(str(raw or ""))
            if not objective or objective in seen:
                continue
            seen.add(objective)
            objectives.append(objective)
    policy = EVIDENCE_POLICIES[budget.mode]
    if len(objectives) > policy.max_objectives:
        objectives = objectives[:policy.max_objectives]
    return objectives


def canonical_query(text: str) -> str:
    """Normalize a query without changing its semantic content."""
    value = re.sub(r"\s+", " ", str(text or "")).strip().lower()
    return re.sub(r"[\s，。！？；：、,.!?;:]+$", "", value)


def retrieval_cache_key(
    query: str,
    *,
    user_id: str,
    account_ids: Iterable[str],
    filters: dict[str, Any] | None = None,
    schema: str = "v1",
) -> str:
    """Stable tenant/filter/query-scoped key for cross-task retrieval reuse."""
    payload = {
        "schema": schema,
        "query": canonical_query(query),
        "user_id": str(user_id or ""),
        "account_ids": sorted(str(x) for x in (account_ids or [])),
        "filters": filters or {},
    }
    encoded = json.dumps(payload, ensure_ascii=False, sort_keys=True, default=str)
    return hashlib.sha256(encoded.encode("utf-8")).hexdigest()


def _canonical_text(text: str) -> str:
    return re.sub(r"\s+", " ", str(text or "")).strip()
