"""L-1 切片层指标（§4.1）：纯规则、零 LLM、可进 CI。

现有 L0/L1/L2/L3 全是**答案侧**指标，缺"索引前"这一层——没有这层，chunk
改坏了也看不出来。八项指标里六项可由本模块直接算出（覆盖率、边界完整率、
孤儿率、超限块率、尺寸分布、token-level 三指标），另两项
（幂等命中率 / embedding 成功率 / API 效率）是运行指标，由调用方把
`index_result` 传进来累加。

口径说明：token 一律走 `tokenizer.count_tokens`（与切分同口径）；
合格线数值（0.98 / 0.95 / …）是**本项目自定**，需靠 §4.3 消融实验标定。
"""

from __future__ import annotations

from typing import Any, Iterable, Sequence

from omnibox_agent.chunking.tokenizer import count_tokens
from omnibox_agent.chunking.types import Chunk, ChunkBuildResult

BOUNDARY_CHARS = set("。！？.!?…；;\n）)】」』》〉\"'”’]")

GATES: dict[str, float] = {
    "coverage": 0.98,
    "boundary_ok_rate": 0.95,
    "orphan_rate": 0.0,
    "overflow_rate": 0.02,
    "idempotency_hit_rate": 0.95,
    "embed_success_rate": 0.99,
}


def boundary_ok(text: str) -> bool:
    """chunk 末字符是否落在句末标点 / 段落边界。

    只裁空格与全角空格，**不裁换行**——段落边界（`\\n`）本身就是合格的
    切分边界（§2 S3 硬约束第一条）。
    """
    t = (text or "").rstrip(" \t\u3000")
    if not t:
        return False
    return t[-1] in BOUNDARY_CHARS


def merge_intervals(ranges: Iterable[tuple[int, int]]) -> int:
    """区间并集长度（overlap 造成重复时不重复计数）。"""
    items = sorted((s, e) for s, e in ranges if e > s)
    if not items:
        return 0
    total = 0
    cur_s, cur_e = items[0]
    for s, e in items[1:]:
        if s <= cur_e:
            cur_e = max(cur_e, e)
        else:
            total += cur_e - cur_s
            cur_s, cur_e = s, e
    total += cur_e - cur_s
    return total


def percentile(values: Sequence[int], p: float) -> int:
    if not values:
        return 0
    items = sorted(values)
    if len(items) == 1:
        return int(items[0])
    k = (len(items) - 1) * (p / 100.0)
    lo = int(k)
    hi = min(lo + 1, len(items) - 1)
    frac = k - lo
    return int(round(items[lo] * (1 - frac) + items[hi] * frac))


def note_coverage(result: ChunkBuildResult) -> float:
    """单篇覆盖率 = 正文 chunk 区间并集 / 正文清洗后字数。

    分母用 `body_text`（S1 清洗后），分子用 body chunk 的绝对 char_range
    并集——overlap 与重复内容不会被算成"覆盖率 > 1"。
    无正文（只有标题 / 只有图 / 只有评论）时覆盖率不适用，记 1.0。
    """
    source = len(result.body_text or "")
    if source <= 0:
        return 1.0
    covered = merge_intervals(
        c.char_range for c in result.by_kind("body") if c.char_range[1] > c.char_range[0]
    )
    return min(covered / source, 1.0)


def compute_metrics(
    results: Sequence[ChunkBuildResult],
    *,
    idempotency_hits: int = 0,
    idempotency_total: int = 0,
    embed_success: int = 0,
    embed_total: int = 0,
    api_calls: int = 0,
) -> dict[str, Any]:
    """算全库 L-1 指标（聚合 + 最差 10 篇）。"""
    notes = [r for r in results]
    all_chunks: list[Chunk] = [c for r in notes for c in r.chunks]
    body_chunks = [c for c in all_chunks if c.source_kind == "body"]
    measured_body = body_chunks
    split_note_ids = {
        r.note_id
        for r in notes
        if len([c for c in r.by_kind("body") if not c.atomic]) > 1
    }
    boundary_pool = [
        c for c in measured_body
        if not c.atomic and c.parent_id in split_note_ids
    ]

    source_chars = sum(len(r.body_text or "") for r in notes)
    covered_chars = sum(
        merge_intervals(c.char_range for c in r.by_kind("body")) for r in notes
    )
    coverage = (covered_chars / source_chars) if source_chars else 1.0

    boundary_rate = (
        sum(1 for c in boundary_pool if boundary_ok(c.text)) / len(boundary_pool)
        if boundary_pool else 1.0
    )
    orphans = sum(
        1 for r in notes for c in r.chunks
        if not c.parent_id or c.parent_id != r.note_id
    )
    orphan_rate = orphans / len(all_chunks) if all_chunks else 0.0

    overflow_rate = (
        sum(1 for c in all_chunks if c.overflow) / len(all_chunks) if all_chunks else 0.0
    )
    tokens = [c.token_count for c in all_chunks]
    body_tokens = [c.token_count for c in measured_body]

    idem_rate = (idempotency_hits / idempotency_total) if idempotency_total else 1.0
    embed_rate = (embed_success / embed_total) if embed_total else 1.0
    api_per_note = (api_calls / len(notes)) if notes else 0.0
    api_per_chunk = (api_calls / len(all_chunks)) if all_chunks else 0.0

    worst_coverage = sorted(
        ({"note_id": r.note_id, "coverage": round(note_coverage(r), 4)} for r in notes),
        key=lambda x: x["coverage"],
    )[:10]
    worst_boundary = sorted(
        (
            {
                "note_id": r.note_id,
                "boundary_ok_rate": round(_note_boundary_rate(r), 4),
                "body_chunks": len(r.by_kind("body")),
            }
            for r in notes
        ),
        key=lambda x: x["boundary_ok_rate"],
    )[:10]

    metrics = {
        "notes": len(notes),
        "notes_empty": sum(1 for r in notes if r.status == "empty"),
        "empty_note_rate": round(
            sum(1 for r in notes if r.status == "empty") / len(notes), 4
        ) if notes else 0.0,
        "chunks_total": len(all_chunks),
        "body_chunks": len(body_chunks),
        "body_chunks_measured": len(measured_body),
        "media_chunks": sum(1 for c in all_chunks if c.source_kind == "media"),
        "comment_chunks": sum(1 for c in all_chunks if c.source_kind == "comment"),
        "coverage": round(coverage, 4),
        "boundary_ok_rate": round(boundary_rate, 4),
        "orphan_rate": round(orphan_rate, 4),
        "overflow_rate": round(overflow_rate, 4),
        "token_p50": percentile(tokens, 50),
        "token_p95": percentile(tokens, 95),
        "token_max": max(tokens) if tokens else 0,
        "body_token_p50": percentile(body_tokens, 50) if measured_body else None,
        "body_token_p95": percentile(body_tokens, 95) if measured_body else None,
        "idempotency_hit_rate": round(idem_rate, 4),
        "embed_success_rate": round(embed_rate, 4),
        "api_calls_per_note": round(api_per_note, 2),
        "api_calls_per_chunk": round(api_per_chunk, 2),
        "worst_coverage": worst_coverage,
        "worst_boundary": worst_boundary,
    }
    metrics["gate_failures"] = gate_failures(metrics)
    return metrics


def _note_boundary_rate(result: ChunkBuildResult) -> float:
    body = [c for c in result.by_kind("body") if not c.atomic]
    if not body:
        return 1.0
    return sum(1 for c in body if boundary_ok(c.text)) / len(body)


def gate_failures(metrics: dict[str, Any]) -> list[str]:
    """对照 §4.4 门禁断言，返回不达标的指标名（空 = 全绿）。"""
    failed: list[str] = []
    if metrics.get("coverage", 0) < GATES["coverage"]:
        failed.append("coverage")
    if metrics.get("boundary_ok_rate", 1) < GATES["boundary_ok_rate"]:
        failed.append("boundary_ok_rate")
    if metrics.get("orphan_rate", 0) > GATES["orphan_rate"]:
        failed.append("orphan_rate")
    if metrics.get("overflow_rate", 0) > GATES["overflow_rate"]:
        failed.append("overflow_rate")
    if metrics.get("idempotency_hit_rate", 1) < GATES["idempotency_hit_rate"]:
        failed.append("idempotency_hit_rate")
    if metrics.get("embed_success_rate", 1) < GATES["embed_success_rate"]:
        failed.append("embed_success_rate")
    p95 = metrics.get("token_p95", 0)
    if p95 > 900:
        failed.append("token_p95")
    p50 = metrics.get("body_token_p50")
    if p50 is not None and metrics.get("body_chunks_measured"):
        if not (80 <= p50 <= 500):
            failed.append("token_p50")
    return failed


def token_precision_recall_iou(
    gold_spans: Sequence[tuple[int, int]],
    chunk_spans: Sequence[tuple[int, int]],
) -> dict[str, float]:
    """Chroma 口径的 token-level precision / recall / IoU。

    把 chunk 当 bounding box、gold 的 exact relevant spans 当 ground truth：
    关心"相关片段有没有被完整框进某个 chunk"，而不是 nDCG@K / MAP@K
    （Chroma《Evaluating Chunking Strategies for Retrieval》的结论）。
    单位是字符/token 位置，调用方需保证两套区间同一坐标。
    """
    gold = set(_expand(gold_spans))
    got = set(_expand(chunk_spans))
    if not gold and not got:
        return {"precision": 1.0, "recall": 1.0, "iou": 1.0}
    inter = len(gold & got)
    precision = inter / len(got) if got else 0.0
    recall = inter / len(gold) if gold else 0.0
    union = len(gold | got)
    iou = inter / union if union else 1.0
    return {
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "iou": round(iou, 4),
    }


def _expand(spans: Sequence[tuple[int, int]]) -> Iterable[int]:
    for s, e in spans:
        yield from range(int(s), int(e))


def count_tokens_of(text: str) -> int:
    """便捷透出（评测脚本与 CI 用同一口径）。"""
    return count_tokens(text)
