"""v4.1 data models for ingestion pipeline."""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Any


class MediaStatus(str, Enum):
    """Parsing status of a media item."""
    PENDING = "pending"
    PARSED = "parsed"
    FAILED = "failed"
    SKIPPED = "skipped"


@dataclass
class ImageRef:
    """Reference to an image in a note."""
    id: str = ""
    url: str = ""
    note_id: str = ""
    status: MediaStatus = MediaStatus.PENDING
    cdn_hash: str = ""
    parsed_text: str = ""
    is_cover: bool = False

    def mark_parsed(self, text: str):
        self.status = MediaStatus.PARSED
        self.parsed_text = text

    def mark_failed(self):
        self.status = MediaStatus.FAILED


@dataclass
class VideoRef:
    """Reference to a video in a note."""
    id: str = ""
    url: str = ""
    note_id: str = ""
    status: MediaStatus = MediaStatus.PENDING
    task_id: str = ""
    parsed_text: str = ""

    def mark_parsed(self, text: str):
        self.status = MediaStatus.PARSED
        self.parsed_text = text

    def mark_failed(self):
        self.status = MediaStatus.FAILED


@dataclass
class CommentRef:
    """Reference to a comment from content_comments table."""
    comment_id: str = ""
    content: str = ""
    author_name: str = ""
    like_count: int = 0
    create_time: int = 0
    reply_to: str = ""


@dataclass
class NoteRecord:
    """A note as seen by the ingestion pipeline.

    Maps from MySQL content_items + media metadata.
    This is the central data structure for the v4.1 ingestion layer.
    """
    id: str = ""
    user_id: str = ""
    account_ids: list[str] = field(default_factory=list)
    title: str = ""
    content: str = ""
    summary: str = ""
    platform: str = ""
    platform_name: str = ""
    author_name: str = ""
    cover_url: str = ""
    original_url: str = ""
    collected_at: str = ""
    tags: str = ""
    images: list[ImageRef] = field(default_factory=list)
    videos: list[VideoRef] = field(default_factory=list)
    comments: list[CommentRef] = field(default_factory=list)

    def has_unparsed_images(self) -> bool:
        """Check if any images are still pending (for query-time on-demand parse)."""
        return any(img.status == MediaStatus.PENDING for img in self.images)

    def has_content_images(self) -> bool:
        """Whether the note has real image attachments, excluding cover fallback."""
        return any(not getattr(img, "is_cover", False) for img in self.images)

    def unparsed_images(self) -> list[ImageRef]:
        """Get all pending images."""
        return [img for img in self.images if img.status == MediaStatus.PENDING]


@dataclass
class SubTask:
    """v4.1 Section 9.2: SubTask for creative Plan-Solve-Reflect."""
    id: str = ""
    type: str = "section"
    query: str = ""
    filters: dict[str, Any] = field(default_factory=dict)
    constraints: dict[str, Any] = field(default_factory=dict)
    requires: list[str] = field(default_factory=list)
    produces: list[str] = field(default_factory=list)
    evidence_objectives: list[str] = field(default_factory=list)


@dataclass
class EvidenceItem:
    """A claim-level evidence unit shared by evidence agents and the writer."""
    content_id: str = ""
    claim: str = ""
    quote: str = ""
    source: str = ""
    source_kind: str = "collection"
    confidence: str = "normal"
    gap: str = ""


@dataclass
class SubResult:
    """Result of a sub-task execution."""
    sub_task_id: str = ""
    section_text: str = ""
    confidence: str = "normal"
    coverage_status: str = "sufficient"
    sources: list[str] = field(default_factory=list)
    dep_snapshot: dict[str, Any] = field(default_factory=dict)
    degraded_reason: str = ""
    partial: bool = False
    evidence: list[EvidenceItem] = field(default_factory=list)
    gaps: list[str] = field(default_factory=list)

    @staticmethod
    def degraded(task: SubTask, reason: str = "missing_dependency") -> SubResult:
        return SubResult(
            sub_task_id=task.id,
            section_text="",
            confidence="low",
            coverage_status="empty",
            degraded_reason=reason,
        )


@dataclass
class SubTaskOverride:
    """Re-Plan override for a specific sub-task (§9.3/9.5).

    Three replan strategies (decided by LLM in Reflect):
      Strategy 1: Only change execution strategy (broaden query, switch source)
                  → output contract unchanged, downstream B waits for A to re-run.
      Strategy 2: Changed task goal/output structure → cascade replan downstream.
      Strategy 3: Major restructure → freeze completed nodes, rebuild sub-DAG.
    """
    query: str = ""
    feedback: str = ""
    mode: str = "regenerate"
    strategy: int = 0


@dataclass
class HallucinationReport:
    """§9.4: Rule-based hallucination detection result (zero LLM)."""
    has_hallucination: bool = False
    unsupported_entities: list[str] = field(default_factory=list)
    number_mismatches: list[str] = field(default_factory=list)
    unsupported_sentences: list[str] = field(default_factory=list)


@dataclass
class ConflictPair:
    """§9.4: Inter-section conflict detected by Reflect consistency dimension."""
    sections: list[str] = field(default_factory=list)
    issue: str = ""
    arbitrate: str = ""


@dataclass
class ReflectResult:
    """§9.4: Four-dimensional evaluation result for one Re-Plan round."""
    coverage: dict[str, str] = field(default_factory=dict)
    compliance: dict[str, str] = field(default_factory=dict)
    quality: dict[str, str] = field(default_factory=dict)
    hallucinations: dict[str, HallucinationReport] = field(default_factory=dict)
    conflicts: list[ConflictPair] = field(default_factory=list)
    replan_actions: dict[str, SubTaskOverride] = field(default_factory=dict)
    all_pass: bool = False
    all_empty: bool = False
    has_fixable: bool = False

    def get_problem_task_ids(self) -> list[str]:
        """Return task IDs that need Re-Plan (non-empty, non-conflict problems)."""
        problems = []
        for tid, cov in self.coverage.items():
            if cov == "sparse":
                problems.append(tid)
            elif cov == "empty":
                if tid in self.replan_actions:
                    problems.append(tid)
            elif self.compliance.get(tid) == "violation":
                problems.append(tid)
            elif self.quality.get(tid) == "poor":
                problems.append(tid)
            elif self.hallucinations.get(tid) and self.hallucinations[tid].has_hallucination:
                problems.append(tid)
        return problems


@dataclass
class PlanOutput:
    """§9.2: Plan phase output — list of SubTasks + validity flag."""
    tasks: list[SubTask] = field(default_factory=list)
    valid: bool = False
    error: str = ""

    def __iter__(self):
        return iter(self.tasks)

    def __len__(self):
        return len(self.tasks)


class CreativeState(str, Enum):
    """§10.2: Creative task state machine — 6 states, 9 transitions."""
    PLAN = "plan"
    SOLVE = "solve"
    REFLECT = "reflect"
    REPLAN = "replan"
    SYNTHESIZE = "synthesize"
    DONE = "done"


def dedupe_by_cdn_hash(images: list[ImageRef]) -> list[ImageRef]:
    """Deduplicate images by CDN hash — same image only parsed once."""
    seen: dict[str, ImageRef] = {}
    for img in images:
        key = img.cdn_hash or img.url
        if key not in seen:
            seen[key] = img
        else:
            img.status = seen[key].status
            img.parsed_text = seen[key].parsed_text
    return list(seen.values())
