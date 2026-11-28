"""查询整形（§3.4「空查询 / 超长查询」行）。

超长查询（用户粘了一整段文章、或多轮对话把历史都塞进来）直接 embed 有两个
问题：一是 embedding 模型有输入上限，二是语义被大段噪声稀释，命中的是
"和这段文字整体最像"的笔记而不是用户真正问的那点。

按文档的处理：**取前 N token 的语义核**，不做摘要、不改写（改写属于生成侧，
检索侧只做截断，保证可解释）。

参照 FlashRAG 的 query 预处理与 `chunking_evaluation` 的 span 口径：截断在
句末边界收口，不把一句话劈成两半。
"""

from __future__ import annotations

import logging

from omnibox_agent.chunking.tokenizer import count_tokens

log = logging.getLogger(__name__)

DEFAULT_MAX_QUERY_TOKENS = 512

# 句末边界：与 chunking/metrics.BOUNDARY_CHARS 同口径（中文句号/问号/感叹号 +
# 英文 + 换行）。截断只在这些字符之后收口。
_SENT_END = "。！？.!?\n；;"


def shape_query(text: str, max_tokens: int = DEFAULT_MAX_QUERY_TOKENS) -> str:
    """把查询压到 ≤ max_tokens，优先在句末收口；未超限时原样返回。

    Args:
        text: 检索词（已做过指代消解）
        max_tokens: 语义核上限（加权 token 口径，中 1.0 / 英 0.3）

    Returns:
        截断后的查询；原文为空时返回空串。
    """
    q = (text or "").strip()
    if not q:
        return ""
    limit = int(max_tokens or 0)
    if limit <= 0 or count_tokens(q) <= limit:
        return q

    # 逐句累积：累计到超限为止，回退到上一句末尾（不劈句）
    out: list[str] = []
    used = 0
    start = 0
    for i, ch in enumerate(q):
        if ch not in _SENT_END:
            continue
        piece = q[start:i + 1]
        cost = count_tokens(piece)
        if used + cost > limit:
            break
        out.append(piece)
        used += cost
        start = i + 1
    if start < len(q) and used < limit:
        # 全篇没有句末标点（或第一句就超限）：按字符退让到预算内
        head = q[: max(1, int(limit))]
        if count_tokens(head) > limit:
            # 中文 1 token/字，英文约 0.3，按预算反推安全长度
            head = q[: max(1, limit)]
        if not out:
            out.append(head)

    shaped = "".join(out).strip()
    if not shaped:
        return q[: max(1, limit)]
    log.info("query shaped: %d → %d tokens (limit=%d)",
             count_tokens(q), count_tokens(shaped), limit)
    return shaped
