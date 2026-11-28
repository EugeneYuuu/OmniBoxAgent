"""S4 上下文增强（§2 S4）：Anthropic Contextual Retrieval / Onyx
`add_contextual_summaries` 的降档落地。

档 A（默认，零 LLM）——规则前缀：
    【笔记：{title}｜{section}｜第 {ordinal}/{total} 段｜来源：{kind}】
    {chunk.text}

档 B（长文档 / 高价值笔记，抽样 LLM）——一句 ≤80 字语境说明。

**关键约束（会在生成侧产生脏数据，必须守住）**：前缀只进 embedding，
不进生成上下文。检索命中后返回的是 `chunk.text` 原文 + 同 parent 的相邻
chunk；前缀绝不进 prompt，否则答案里会出现"第 3/7 段"这种噪声。
"""

from __future__ import annotations

import hashlib
import logging
from typing import Any, Awaitable, Callable

from omnibox_agent.chunking.tokenizer import count_tokens
from omnibox_agent.chunking.types import Chunk

log = logging.getLogger(__name__)

PREFIX_TEMPLATE = "【笔记：{title}｜{section}｜第 {ordinal}/{total} 段｜来源：{kind}】"

_KIND_LABEL = {
    "body": "正文",
    "media": "图片/视频解析",
    "comment": "评论",
    "title": "标题",
}

MAX_PREFIX_CHARS = 200
LLM_PREFIX_MAX_CHARS = 80

LlmCall = Callable[[list[dict[str, str]]], Awaitable[str]]


def rule_prefix(
    *,
    title: str,
    section_label: str,
    ordinal: int,
    total: int,
    kind: str,
    extra: str = "",
) -> str:
    """档 A 规则前缀（纯函数，零成本）。"""
    section = (section_label or "").strip() or "全篇"
    prefix = PREFIX_TEMPLATE.format(
        title=(title or "").strip(),
        section=section,
        ordinal=ordinal + 1,
        total=max(total, 1),
        kind=_KIND_LABEL.get(kind, kind),
    )
    if extra:
        prefix = f"{prefix[:-1]}｜{extra}】"
    return prefix[:MAX_PREFIX_CHARS]


def chunk_hash(text: str, prefix: str) -> str:
    """chunk 级幂等指纹 = sha256(text + ctx_prefix)（§2 S5 第二层）。

    前缀参与哈希：前缀模板/标题变了，embedding 输入就变了，必须重算。
    """
    raw = f"{(prefix or '').strip()}\n{(text or '')}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def apply_prefix(chunk: Chunk, prefix: str, *, hash_prefix: str | None = None) -> Chunk:
    """把前缀写进 chunk 并刷新 chunk_hash（text 永不变）。

    `hash_prefix` 用于档 B：LLM 生成的前缀每次措辞会漂移，若让它参与
    chunk_hash，同一篇笔记每次 ingest 都判"变了" → 全量重算 + 每次都再调
    LLM，幂等直接失效。所以哈希固定用档 A 的稳定前缀（标题/模板/正文变了
    才重算），LLM 前缀只改 embedding 输入。
    """
    chunk.context_prefix = prefix
    chunk.chunk_hash = chunk_hash(chunk.text, hash_prefix if hash_prefix is not None else prefix)
    return chunk


def should_use_llm_prefix(
    chunk: Chunk,
    *,
    doc_tokens: int,
    cfg: Any,
    used: int = 0,
) -> bool:
    """档 B 抽样条件：长文档 + 单块够大 + 未超本篇配额。

    抽样（而非全量）是成本决策：档 B 每条 chunk 一次 LLM 调用，
    万级笔记全量不可接受（§2 S4「按成本选」）。
    """
    if str(getattr(cfg, "context_prefix_mode", "rule")).lower() != "llm":
        return False
    if doc_tokens < int(getattr(cfg, "llm_prefix_min_doc_tokens", 1500)):
        return False
    if used >= int(getattr(cfg, "llm_prefix_max_per_note", 20)):
        return False
    return count_tokens(chunk.text) >= int(getattr(cfg, "llm_prefix_min_chunk_tokens", 120))


async def llm_prefix(
    chunk: Chunk,
    *,
    title: str,
    section_label: str,
    llm_call: LlmCall,
) -> str:
    """档 B：生成一句 ≤80 字语境说明；失败回退档 A（绝不阻断写入）。"""
    section = (section_label or "").strip() or "全篇"
    messages = [
        {"role": "system", "content": (
            "你在为检索索引补充语境。只输出一句话，不要解释、不要引号、"
            f"不超过 {LLM_PREFIX_MAX_CHARS} 字。句式："
            "这段讲的是《标题》里关于 X 的部分，属于 Y，用于回答 Z 类问题。"
        )},
        {"role": "user", "content": (
            f"笔记标题：{title}\n所属小节：{section}\n片段正文：\n{chunk.text[:1200]}"
        )},
    ]
    try:
        text = (await llm_call(messages) or "").strip()
        text = text.strip("\"'“”「」").replace("\n", " ")
        if not text:
            raise ValueError("empty llm prefix")
        return text[:LLM_PREFIX_MAX_CHARS]
    except Exception as e:
        log.warning("llm_prefix failed (fallback to rule prefix): %s", e)
        return rule_prefix(
            title=title,
            section_label=section,
            ordinal=chunk.ordinal,
            total=chunk.meta.get("_total_chunks", 0) or 1,
            kind=chunk.source_kind,
        )


def default_llm_call(messages: list[dict[str, str]]) -> Awaitable[str]:
    """默认档 B 调用（lazy import，未配置模型时抛错由上层降档）。"""
    from omnibox_agent.services.llm_langchain import _call_llm

    return _call_llm(messages, temperature=0.1, max_tokens=200, no_thinking=True)
