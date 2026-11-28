"""S2 结构化（§2 S2）：社交笔记没有版面，但有弱结构，够用了。

判定表（§2 弱结构信号表）：
  | `\\n\\n` 双换行      | 段落边界   | paragraph          |
  | 行首 #/##/【】/一、  | 小标题     | section 开新节点   |
  | 行首 -/*/1./•/①     | 列表项     | list_item（不切断列表）|
  | 行首 @xxx           | 提及       | 并入当前段         |
  | 媒体占位            | 图文对应   | media 挂到最近 section |

无任何结构信号的纯流水文本 → 单 section，交给 S3 按句子切。

硬规则（§3.2）：**列表优先——section 边界让位于列表完整性**。因此列表项
永远不触发新 section，即使它长得像小标题。
"""

from __future__ import annotations

import re
from typing import Any

from omnibox_agent.chunking.types import Section, Segment

_HEADING_PATTERNS = (
    re.compile(r"^#{1,6}\s+\S"),
    re.compile(r"^【[^】]{1,40}】"),
    re.compile(r"^[一二三四五六七八九十]{1,3}[、.．]\s*\S"),
    re.compile(r"^第[一二三四五六七八九十百零]{1,4}[章节条部]\s*[、.．:：]?\s*\S"),
)

_LIST_RE = re.compile(r"^\s*(?:[-*•·+]|\d{1,2}[.、)）]|[①-⑳])\s*")
_MENTION_RE = re.compile(r"^\s*@\S+")
_HEADING_PREFIX_RE = re.compile(
    r"^(?:#{1,6}\s*|[一二三四五六七八九十]{1,3}[、.．]\s*|"
    r"第[一二三四五六七八九十百零]{1,4}[章节条部]\s*[、.．:：]?\s*)"
)


def is_heading_line(line: str) -> bool:
    """是否小标题行。列表项优先：`1. xxx` 判列表，不判标题。"""
    if not line or _LIST_RE.match(line):
        return False
    return any(p.match(line.strip()) for p in _HEADING_PATTERNS)


def is_list_item(line: str) -> bool:
    return bool(_LIST_RE.match(line))


def is_mention_line(line: str) -> bool:
    return bool(_MENTION_RE.match(line))


def heading_text(line: str) -> str:
    """去掉标题标记后的标题文本（【交通】→ 交通，一、交通 → 交通）。"""
    s = line.strip()
    if s.startswith("【") and "】" in s:
        head, tail = s[1:].split("】", 1)
        return (head + tail).strip()
    return _HEADING_PREFIX_RE.sub("", s).strip() or s


def parse_sections(text: str) -> list[Section]:
    """把正文解析为弱结构树（section 列表）。

    char_range 是该 section 在传入 text 内的绝对区间（含标题行），
    供 S3 切分后回填 Chunk.char_range（区间去重与定位都依赖它）。
    """
    if not text or not text.strip():
        return []

    sections: list[Section] = []
    heading: str | None = None
    paragraphs: list[str] = []
    buf: list[str] = []
    sec_start: int | None = None
    sec_end = 0
    offset = 0

    def flush_paragraph() -> None:
        nonlocal buf
        if buf:
            joined = "\n".join(buf).strip()
            if joined:
                paragraphs.append(joined)
            buf = []

    def close_section() -> None:
        nonlocal heading, paragraphs, sec_start
        flush_paragraph()
        keep = [p for p in paragraphs if p.strip()]
        if heading is not None or keep:
            start = sec_start if sec_start is not None else 0
            sections.append(Section(
                heading=heading,
                paragraphs=keep,
                media=[],
                ordinal=len(sections),
                char_range=(start, max(sec_end, start)),
            ))
        heading = None
        paragraphs = []
        sec_start = None

    for raw in text.splitlines(keepends=True):
        line = raw.rstrip("\n")
        line_start = offset
        offset += len(raw)

        if not line.strip():
            flush_paragraph()
            continue

        if is_heading_line(line):
            close_section()
            heading = heading_text(line)
            sec_start = line_start
            sec_end = line_start + len(line)
            continue

        if sec_start is None:
            sec_start = line_start
        buf.append(line)
        sec_end = line_start + len(line)

    close_section()

    if not sections:
        return [Section(heading=None, paragraphs=[text.strip()], media=[], ordinal=0,
                        char_range=(0, len(text)))]
    return sections


def section_label(section: Section, index: int) -> str:
    """渲染用标签：有标题用标题，否则"第 N 节"。"""
    if section.heading:
        return section.heading
    return f"第{index + 1}节"


def attach_media(sections: list[Section], media: list[Segment]) -> list[Section]:
    """把媒体段挂到 section 上（图文绑定）。

    社交笔记抓取后正文里没有图片位置标记，无法精确定位"这张图属于哪段"。
    规则：默认挂第 0 节（全篇首节，通常是总述），若 Segment.meta 带
    `anchor_ordinal` 则按其显式指定（来源侧有位置信息时用）。
    这样 chunk 前缀恒带"笔记标题｜第 N 节"，问"图里的架构"时不会只有图描述。
    """
    if not media:
        return sections
    if not sections:
        return [Section(heading=None, paragraphs=[], media=list(media), ordinal=0,
                        char_range=(0, 0))]

    for seg in media:
        anchor = seg.meta.get("anchor_ordinal")
        idx = anchor if isinstance(anchor, int) and 0 <= anchor < len(sections) else 0
        sections[idx].media.append(seg)

    for i, sec in enumerate(sections):
        sec.ordinal = i
    return sections


def sections_from_text(text: str, media: list[Segment] | None = None) -> list[Section]:
    """便捷入口：正文 → sections（含媒体挂载）。"""
    return attach_media(parse_sections(text), list(media or []))


def split_paragraphs(text: str) -> list[str]:
    """按双换行拆段（供 S3 段落级切分复用）。"""
    if not text:
        return []
    return [p.strip() for p in re.split(r"\n{2,}", text) if p.strip()]
