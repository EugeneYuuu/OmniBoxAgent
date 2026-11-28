"""Ragas 口径的上下文指标（docs/rag-slice-index-redesign.md §4.2）。

为什么在本仓重写而不是装 `ragas`：

  - ragas 的两个指标把"该 context 是否对答案有用"、"该 claim 是否被 context
    支持"交给 LLM 判。那是**建金标时**付一次的成本，不该在每次回归里重付；
    本仓金标是硬标（token-level spans，与 `chunk.char_range` 同坐标），
    相关判定可以退化成**区间重叠**，零 LLM、确定性、可进 CI。
  - 公式本身严格照 Ragas 定义，不改口径：
      context_precision = Σ_{i: v_i=1} (Σ_{j≤i} v_j / i) / Σ_i v_i    （AP 口径）
      context_recall    = 被引用 claim 数 / claim 总数
  - 没有对应关系（verdicts）时**不猜**：返回 `None` 而不是 0.0，让上层显式
    跳过。把"没测"和"测了是 0 分"混成同一个值，是评测里最容易骗自己的错。

两个入口：
  - 区间口径（硬标，默认）：`context_precision` / `context_recall`
  - 文本口径（LLM 合成的 claims）：`claims_attribution` —— 只做归一下的
    子串/字符 bigram 判定，仍不调 LLM

坐标约定：`gold_spans` 与 `chunk.char_range` 必须同坐标系（body chunk 是
正文清洗后文本的绝对区间）。坐标系不一致时所有分数会一起掉，且**不会报错**
——这是本模块唯一的静默失败模式，调用方须自行保证。
"""

from __future__ import annotations

import re
from typing import Any, Iterable, Sequence

Span = tuple[int, int]

# 一个 chunk 覆盖到 gold span 多大比例才算"相关"。
# 取 0.5 而不是 1.0：chunk 边界天然会切在 gold span 边缘上，要求全覆盖等于
# 要求"每次切分都恰好把相关片段框死"，会把正常切片判成不相关。
DEFAULT_MIN_RATIO = 0.5

# claims 文本口径的相似度阈值（字符 bigram 包含率）。
# 用"包含率 |A∩B|/|A|"而不是 Jaccard：context 一定比 claim 长，Jaccard 的分母
# 被 context 撑大后，正常插入一个虚词（"停车十元" vs "停车收费十元"）就掉到
# 0.55 被判不相关。包含率问的才是该问的事——claim 的内容在不在 context 里。
DEFAULT_CLAIM_THRESHOLD = 0.8

_PUNCT_CHARS = (
    " \t\r\n\u3000"
    "，。！？、；："
    "“”‘’\"'"
    "（）()【】[]〔〕{}<>《》〈〉「」『』"
    ",.!?;:"
    "~～·—–-—_+=|/\\@#$%^&*`"
)
_PUNCT_RE = re.compile("[" + re.escape(_PUNCT_CHARS) + "]+")


# ── 区间原语 ─────────────────────────────────────────────────────────


def _valid(r: Any) -> bool:
    try:
        s, e = int(r[0]), int(r[1])
    except (TypeError, ValueError, IndexError):
        return False
    return e > s >= 0


def normalize_spans(spans: Iterable[Any]) -> list[Span]:
    """丢掉非法/空区间，按起点排序（不做合并——合并会吃掉"多处相关"的语义）。"""
    out = [(int(x[0]), int(x[1])) for x in spans if _valid(x)]
    return sorted(out)


def merge_ranges(ranges: Iterable[Span]) -> list[Span]:
    """区间并集（overlap 造成重复时按并集算，避免 recall > 1）。"""
    items = normalize_spans(ranges)
    if not items:
        return []
    merged = [items[0]]
    for s, e in items[1:]:
        ps, pe = merged[-1]
        if s <= pe:
            merged[-1] = (ps, max(pe, e))
        else:
            merged.append((s, e))
    return merged


def overlap_len(a: Span, b: Span) -> int:
    return max(0, min(a[1], b[1]) - max(a[0], b[0]))


def coverage_ratio(target: Span, covers: Sequence[Span]) -> float:
    """`covers`（可重叠）覆盖 `target` 的比例。>1 不可能，封顶 1.0。"""
    if not _valid(target):
        return 0.0
    total = sum(overlap_len(target, c) for c in covers)
    return min(1.0, total / (target[1] - target[0]))


# ── 区间口径（硬标，默认） ───────────────────────────────────────────


def relevance_verdicts(
    context_ranges: Sequence[Span],
    gold_spans: Sequence[Span],
    *,
    min_ratio: float = DEFAULT_MIN_RATIO,
) -> list[int]:
    """逐位给出 1/0：该 context 是否覆盖了任一条 gold span 的 `min_ratio` 以上。

    **保持召回顺序**——Ragas 的 precision 是位置敏感的，先排序再算会把
    "相关项排在第 9 位"洗成"排在第 1 位"，指标虚高。
    """
    gold = normalize_spans(gold_spans)
    if not gold:
        return []
    verdicts = []
    for r in context_ranges:
        if not _valid(r):
            verdicts.append(0)
            continue
        verdicts.append(
            1 if any(coverage_ratio(g, [tuple(r)]) >= min_ratio for g in gold) else 0
        )
    return verdicts


def context_precision(
    context_ranges: Sequence[Span],
    gold_spans: Sequence[Span],
    *,
    min_ratio: float = DEFAULT_MIN_RATIO,
) -> float | None:
    """Ragas context_precision（AP 口径）。无金标 = None（不是 0）。"""
    verdicts = relevance_verdicts(context_ranges, gold_spans, min_ratio=min_ratio)
    if not verdicts:
        return None
    n_rel = sum(verdicts)
    if n_rel == 0:
        return 0.0
    score = 0.0
    seen = 0
    for i, v in enumerate(verdicts, 1):
        if v:
            seen += 1
            score += seen / i          # precision@i，只在相关位置累加
    return round(score / n_rel, 4)


def context_recall(
    context_ranges: Sequence[Span],
    gold_spans: Sequence[Span],
    *,
    min_ratio: float = DEFAULT_MIN_RATIO,
) -> float | None:
    """Ragas context_recall 的区间版：gold span 被上下文覆盖的比例均值。

    每个 gold span 视作一条 claim；`min_ratio` 是"算被引用"的门槛。
    用并集而不是逐 chunk 相加——parent 展开会带回 ±1 邻居，同一段会被
    多个 context 覆盖，逐块相加会让 recall 超过 1。
    """
    gold = normalize_spans(gold_spans)
    if not gold:
        return None
    covers = merge_ranges(context_ranges)
    if not covers:
        return 0.0
    hit = sum(1 for g in gold if coverage_ratio(g, covers) >= min_ratio)
    return round(hit / len(gold), 4)


# ── 文本口径（LLM 合成的 claims，仍不调 LLM） ────────────────────────


def _norm_text(text: str) -> str:
    return _PUNCT_RE.sub("", (text or "").lower())


def _bigrams(s: str) -> set[str]:
    return {s[i:i + 2] for i in range(len(s) - 1)} if len(s) > 1 else {s}


def claim_supported(claim: str, context: str, *, threshold: float = DEFAULT_CLAIM_THRESHOLD) -> bool:
    """单条 claim 是否被单段上下文支持。

    先做归一下的子串判定（覆盖"原文引用"这种最常见形态），不中再退回字符
    bigram **包含率**（覆盖轻度改写）。纯规则，不调 LLM。

    极短 claim（归一后 < 3 字，只剩 1~2 个 bigram）不走相似度：两个 bigram
    里中一个就够 0.8，等于"沾边即相关"。这类只认子串。
    """
    c, ctx = _norm_text(claim), _norm_text(context)
    if not c:
        return False
    if c in ctx:
        return True
    a, b = _bigrams(c), _bigrams(ctx)
    if len(a) < 2 or not b:
        return False
    return len(a & b) / len(a) >= threshold


def claims_attribution(
    context_texts: Sequence[str],
    claims: Sequence[str],
    *,
    threshold: float = DEFAULT_CLAIM_THRESHOLD,
) -> list[int]:
    """逐条 claim 判定 1/0（任一 context 支持即算 attributed）。"""
    out = []
    for claim in claims or []:
        out.append(1 if any(claim_supported(claim, t, threshold=threshold)
                            for t in context_texts or []) else 0)
    return out


def context_recall_claims(
    context_texts: Sequence[str],
    claims: Sequence[str],
    *,
    threshold: float = DEFAULT_CLAIM_THRESHOLD,
) -> float | None:
    """文本口径的 context_recall（Ragas 原定义：attributed claims / total）。"""
    if not claims:
        return None
    verdicts = claims_attribution(context_texts, claims, threshold=threshold)
    return round(sum(verdicts) / len(verdicts), 4)


# ── 批量 ─────────────────────────────────────────────────────────────


def evaluate_case(
    query: str,
    context_ranges: Sequence[Span],
    gold_spans: Sequence[Span],
    *,
    claim_texts: Sequence[str] | None = None,
    context_texts: Sequence[str] | None = None,
    min_ratio: float = DEFAULT_MIN_RATIO,
    claim_threshold: float = DEFAULT_CLAIM_THRESHOLD,
) -> dict[str, Any]:
    """单条评测：区间口径必出，文本口径（有 claims 时）附加。"""
    row: dict[str, Any] = {
        "query": query,
        "n_contexts": len(list(context_ranges)),
        "n_gold": len(normalize_spans(gold_spans)),
        "context_precision": context_precision(context_ranges, gold_spans, min_ratio=min_ratio),
        "context_recall": context_recall(context_ranges, gold_spans, min_ratio=min_ratio),
    }
    if claim_texts:
        row["context_recall_claims"] = context_recall_claims(
            context_texts or [], claim_texts, threshold=claim_threshold
        )
    return row


def aggregate(rows: Sequence[dict[str, Any]]) -> dict[str, Any]:
    """多 case 汇总。`None` 的 case 从均值里剔除并单独计数。

    为什么剔除而不是补 0：没金标 / 没 claims 的 case 参与平均，等于用"没测"
    拉低分数，指标就失去可比性。`*_cases` 字段让"参与了几条"是显式的。
    """
    keys = ("context_precision", "context_recall", "context_recall_claims")
    out: dict[str, Any] = {"cases": len(rows)}
    for k in keys:
        vals = [r[k] for r in rows if r.get(k) is not None]
        out[k] = round(sum(vals) / len(vals), 4) if vals else None
        out[f"{k}_cases"] = len(vals)
    return out
