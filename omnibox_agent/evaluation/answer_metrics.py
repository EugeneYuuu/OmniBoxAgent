"""L0 结构层评估：纯规则答案指标（零 LLM、零 IO、零副作用）。

设计约束（对主链路零影响）：
  - 本模块**不进请求路径**，只在离线批跑 / 单测中被调用；
  - 全部为纯函数：不读库、不调 LLM、不改任何全局状态；
  - 数据源来自 ask_trace.answer + 事件 qa.retrieve.data.content_ids（见
    core/trace_store.py 与 services/ask_orchestrator.py 的埋点）。

能回答的问题：
  1. 幻觉引用：答案引用了召回集里根本不存在的 content_id → 编造；
  2. 引用质量：答案引用的条目里，有多少是标注的相关条目；
  3. 计数一致性：intent=count 时答案给出的数字是否等于检索 total_count；
  4. 空答/拒答率：检索有结果却回答"没找到"这类失败。

引用抽取正则与 services/memory_manager.py::_extract_content_ids 同口径
（`content://<digits>`），保证评估口径与线上引用角标一致。此处独立实现
仅为让评估模块保持零依赖，不引入 memory_manager 的重型导入。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable

# 与线上一致的引用正则（context_builder 强制 [标题](content://content_id)）
_CITATION_RE = re.compile(r"content://(\d+)")

# 计数类答案的数字抽取：优先"共 N 条 / 一共 N 条 / 总计 N 条"，退化为首个 N 条
_COUNT_PATTERNS = [
    re.compile(r"(?:共|一共|总共|合计|总计)\s*(\d+)\s*(?:条|个|篇|份|则|张|部|款|首|本|段)?"),
    re.compile(r"(\d+)\s*(?:条|个|篇|份|则|张|部|款|首|本|段)"),
]

# 拒答 / 未找到话术（与 context_builder 注入的措辞对齐）
_REFUSAL_PATTERNS = [
    "未在你的收藏中找到",
    "没有在你的收藏中找到",
    "未找到相关",
    "没有找到相关",
    "你的收藏中没有",
    "收藏中暂无",
]


def extract_cited_ids(text: str) -> list[int]:
    """从答案文本解析引用的 content_id（去重、保序）。"""
    if not text:
        return []
    seen: list[int] = []
    for m in _CITATION_RE.finditer(text):
        try:
            cid = int(m.group(1))
        except ValueError:
            continue
        if cid not in seen:
            seen.append(cid)
    return seen


def extract_count(text: str) -> int | None:
    """抽取计数类答案里的数字（找不到返回 None）。"""
    if not text:
        return None
    for pat in _COUNT_PATTERNS:
        m = pat.search(text)
        if m:
            try:
                return int(m.group(1))
            except ValueError:
                continue
    return None


def is_refusal(text: str) -> bool:
    """是否命中"收藏里没有"类拒答话术。"""
    if not text:
        return True
    return any(p in text for p in _REFUSAL_PATTERNS)


@dataclass
class AnswerMetrics:
    """单条答案的结构层指标。"""

    answer_chars: int = 0
    is_empty: bool = True
    is_refusal: bool = True

    cited_ids: list[int] = field(default_factory=list)
    retrieved_ids: list[int] = field(default_factory=list)

    # 幻觉引用：引用了但不在召回集里（编造的 content_id）
    hallucinated_ids: list[int] = field(default_factory=list)
    hallucination_rate: float = 0.0

    # 引用质量（需 expected_ids 标注；无标注时保持 0.0 且不计入聚合）
    has_expected: bool = False
    citation_precision: float = 0.0
    citation_recall: float = 0.0

    # 计数一致性（intent=count 且给出 total_count 时才有意义）
    has_count_expected: bool = False
    count_in_answer: int | None = None
    count_expected: int | None = None
    count_match: bool | None = None

    @property
    def has_citation(self) -> bool:
        return bool(self.cited_ids)


def compute_answer_metrics(
    answer_text: str,
    retrieved_ids: Iterable[Any] | None = None,
    *,
    expected_ids: Iterable[Any] | None = None,
    total_count: int | None = None,
) -> AnswerMetrics:
    """计算单条答案的 L0 指标。

    Args:
        answer_text: 最终答案文本（ask_trace.answer）
        retrieved_ids: 最终进入 prompt 的条目 id（qa.retrieve.data.content_ids）
        expected_ids: 人工标注的相关条目 id（可选；无则跳过引用质量指标）
        total_count: 检索统计条数（可选；用于 count 意图的数字一致性）
    """
    text = answer_text or ""
    retrieved = {int(x) for x in (retrieved_ids or []) if _to_int(x) is not None}
    cited = extract_cited_ids(text)

    hallucinated = [c for c in cited if c not in retrieved]

    m = AnswerMetrics(
        answer_chars=len(text),
        is_empty=not text.strip(),
        is_refusal=is_refusal(text),
        cited_ids=cited,
        retrieved_ids=sorted(retrieved),
        hallucinated_ids=hallucinated,
        hallucination_rate=(len(hallucinated) / len(cited)) if cited else 0.0,
    )

    expected = {int(x) for x in (expected_ids or []) if _to_int(x) is not None}
    if expected:
        m.has_expected = True
        hit = [c for c in cited if c in expected]
        m.citation_precision = (len(hit) / len(cited)) if cited else 0.0
        m.citation_recall = len(hit) / len(expected)

    if total_count is not None:
        n = extract_count(text)
        m.has_count_expected = True
        m.count_in_answer = n
        m.count_expected = int(total_count)
        m.count_match = (n == int(total_count)) if n is not None else None

    return m


def aggregate(metrics: list[AnswerMetrics]) -> dict[str, Any]:
    """聚合多条答案的 L0 指标（只在有对应数据的样本上求均值）。"""
    total = len(metrics)
    if total == 0:
        return {"samples": 0}

    def _avg(values: list[float]) -> float:
        return round(sum(values) / len(values), 4) if values else 0.0

    with_expected = [m for m in metrics if m.has_expected]
    with_count = [m for m in metrics if m.has_count_expected]
    with_citation = [m for m in metrics if m.has_citation]
    count_judged = [m for m in with_count if m.count_match is not None]

    return {
        "samples": total,
        # 幻觉：只看真正引用了条目的样本，避免"零引用"稀释指标
        "cited_samples": len(with_citation),
        "hallucination_rate": _avg([m.hallucination_rate for m in with_citation]),
        "hallucinated_samples": sum(1 for m in with_citation if m.hallucinated_ids),
        # 引用质量（需标注集）
        "labeled_samples": len(with_expected),
        "citation_precision": _avg([m.citation_precision for m in with_expected]),
        "citation_recall": _avg([m.citation_recall for m in with_expected]),
        # 计数一致性
        "count_samples": len(with_count),
        "count_judged_samples": len(count_judged),
        "count_match_rate": _avg([1.0 if m.count_match else 0.0 for m in count_judged]),
        # 空答 / 拒答
        "empty_rate": _avg([1.0 if m.is_empty else 0.0 for m in metrics]),
        "refusal_rate": _avg([1.0 if m.is_refusal else 0.0 for m in metrics]),
        "avg_answer_chars": round(
            sum(m.answer_chars for m in metrics) / total, 1),
    }


def _to_int(v: Any) -> int | None:
    try:
        return int(v)
    except (TypeError, ValueError):
        return None
