"""Claim-level evidence extraction and a shared evidence pool."""

from __future__ import annotations

import json
import re
from typing import Any, Iterable

from omnibox_agent.models.note import EvidenceItem, SubTask
from omnibox_agent.chunking.tokenizer import count_tokens


_EVIDENCE_RE = re.compile(
    r"\[EVIDENCE\]\s*(.*?)\s*\[/EVIDENCE\]",
    re.DOTALL,
)


def parse_evidence_block(
    raw_output: str,
    task: SubTask,
    docs: list[dict],
) -> tuple[str, list[EvidenceItem], list[str]]:
    """Parse a deterministic evidence block, falling back to retrieval snippets.

    Evidence agents may return ``[EVIDENCE]`` JSON. The fallback keeps the
    contract available for older prompts and partial model output without
    adding a second LLM call.
    """
    clean = raw_output or ""
    evidence: list[EvidenceItem] = []
    gaps: list[str] = []
    match = _EVIDENCE_RE.search(clean)
    if match:
        clean = _EVIDENCE_RE.sub("", clean).strip()
        parsed = _decode(match.group(1))
        evidence, gaps = _normalize_evidence(parsed, docs)

    if not evidence:
        evidence = _fallback_evidence(task, docs)
    if not evidence and not gaps:
        gaps = list(task.evidence_objectives or [task.query])

    return clean, evidence, gaps


def merge_evidence(results: Iterable[Any]) -> list[EvidenceItem]:
    """Build a content_id-deduplicated pool and preserve first-seen order."""
    pooled: dict[str, EvidenceItem] = {}
    for result in results:
        for item in getattr(result, "evidence", None) or []:
            if not isinstance(item, EvidenceItem):
                continue
            key = str(item.content_id or item.source or "").strip()
            if not key:
                continue
            current = pooled.get(key)
            if current is None:
                pooled[key] = item
                continue
            if item.claim and item.claim not in current.claim:
                current.claim = (current.claim + "；" + item.claim).strip("；")
            if item.quote and item.quote not in current.quote:
                current.quote = (current.quote + "\n" + item.quote).strip()
    return list(pooled.values())


def format_evidence_pool(items: list[EvidenceItem]) -> str:
    if not items:
        return ""
    blocks: list[str] = []
    for index, item in enumerate(items, start=1):
        lines = [
            f"[证据 {index}]",
            f"结论: {item.claim}",
            f"原文: {item.quote}",
            f"来源: {item.source or item.content_id}",
            f"类型: {item.source_kind}",
        ]
        if item.gap:
            lines.append(f"缺口: {item.gap}")
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def fit_evidence_text(text: str, max_tokens: int) -> str:
    """Bound the writer input using the project's unified tokenizer."""
    value = str(text or "")
    if max_tokens <= 0 or not value:
        return ""
    tokens = count_tokens(value)
    if tokens <= max_tokens:
        return value
    ratio = max_tokens / max(1, tokens)
    value = value[:max(1, int(len(value) * ratio))]
    while value and count_tokens(value) > max_tokens:
        value = value[:-max(1, len(value) // 20)]
    return value.rstrip() + "\n…（证据已按 token 预算截断）"


def _decode(raw: str) -> Any:
    text = raw.strip()
    if text.startswith("```"):
        text = re.sub(r"^```(?:json)?\s*|\s*```$", "", text, flags=re.DOTALL)
    try:
        return json.loads(text)
    except (TypeError, ValueError):
        return None


def _normalize_evidence(
    parsed: Any, docs: list[dict],
) -> tuple[list[EvidenceItem], list[str]]:
    if isinstance(parsed, dict):
        rows = parsed.get("evidence") or []
        gaps = [str(x).strip() for x in (parsed.get("gaps") or []) if str(x).strip()]
    elif isinstance(parsed, list):
        rows = parsed
        gaps = []
    else:
        return [], []

    allowed = {str(d.get("content_id")) for d in docs if d.get("content_id") is not None}
    evidence: list[EvidenceItem] = []
    for row in rows:
        if not isinstance(row, dict):
            continue
        content_id = str(row.get("content_id") or "").strip()
        source = str(row.get("source") or "").strip()
        source_kind = str(row.get("source_kind") or "collection").strip()
        if source_kind != "external" and content_id not in allowed:
            continue
        if not content_id and source_kind != "external":
            continue
        evidence.append(EvidenceItem(
            content_id=content_id,
            claim=str(row.get("claim") or "").strip(),
            quote=str(row.get("quote") or "").strip(),
            source=source or (f"content://{content_id}" if content_id else ""),
            source_kind=source_kind,
            confidence=str(row.get("confidence") or "normal").strip(),
            gap=str(row.get("gap") or "").strip(),
        ))
    return evidence, gaps


def _fallback_evidence(task: SubTask, docs: list[dict]) -> list[EvidenceItem]:
    evidence: list[EvidenceItem] = []
    objectives = list(task.evidence_objectives or [task.query])
    for index, doc in enumerate(docs):
        content_id = str(doc.get("content_id") or "")
        if not content_id:
            continue
        quote = str(
            doc.get("document")
            or doc.get("summary")
            or doc.get("content")
            or doc.get("title")
            or ""
        ).strip()
        if not quote:
            continue
        evidence.append(EvidenceItem(
            content_id=content_id,
            claim=objectives[min(index, len(objectives) - 1)],
            quote=quote[:600],
            source=f"content://{content_id}",
            source_kind="collection",
            confidence="sparse" if doc.get("is_comment_match") else "normal",
        ))
    return evidence
