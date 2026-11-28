"""chunking 数据契约（docs/rag-slice-index-redesign.md §2）。

五段管线（S1 归一化 → S2 结构化 → S3 切分 → S4 上下文增强 → S5 向量化）
之间只通过本模块的数据结构传递，禁止裸 dict 穿透（对应 haystack typed
pipeline 的显式传播约束，§8.3）。

三条硬约束（对应 §6）：
  1. `Chunk.text` 是原文，永不截断、永不重写——它是 `content://` 引用溯源的锚。
  2. 上下文前缀只进 embedding（`embedding_text`），绝不进生成上下文。
  3. `parent_id` 恒为 note_id；parent 不向量化，只用于召回后回取。
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

CHUNK_ALGO_VERSION = "chunk-v2"

SegmentKind = Literal["title", "body", "media", "comment", "tag"]
ChunkKind = Literal["body", "media", "comment"]


@dataclass(frozen=True)
class Segment:
    """S1 归一化产物：按来源拆开的独立片段（不做"拼成一坨"）。"""

    kind: SegmentKind
    text: str
    ordinal: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def char_len(self) -> int:
        return len(self.text)


@dataclass
class Section:
    """S2 结构化产物：弱结构树的一节（社交笔记无版面，只有弱结构）。"""

    heading: str | None = None
    paragraphs: list[str] = field(default_factory=list)
    media: list[Segment] = field(default_factory=list)
    ordinal: int = 0
    char_range: tuple[int, int] = (0, 0)

    @property
    def text(self) -> str:
        return "\n\n".join(p for p in self.paragraphs if p)

    def is_empty(self) -> bool:
        return not self.text.strip() and not self.media


@dataclass
class DraftChunk:
    """S3/S2 中间产物：尚未编号、未加前缀的候选块。

    body 由 splitter 产出（区间基于正文绝对偏移）；media / comment 由
    media.py / pipeline 产出（区间基于自身文本）。编号与 ordinal 在
    pipeline 统一分配，避免各段各编一套。
    """

    text: str
    source_kind: ChunkKind
    section_ordinal: int = -1
    char_range: tuple[int, int] = (0, 0)
    heading: str | None = None
    overflow: bool = False
    atomic: bool = False
    short: bool = False
    meta: dict[str, Any] = field(default_factory=dict)


@dataclass
class Chunk:
    """S3 产物 + S4 前缀，检索与写入的最小单位。

    char_range 语义：
      - body chunk：正文（note.content 清洗后）内的绝对字符区间，供同 parent
        多 chunk 命中时按区间去重（§3.2 overlap 行）。
      - comment / media chunk：相对其自身 segment 文本的区间（0..len），
        这两类不参与正文区间去重。
    """

    chunk_id: str
    parent_id: str
    section_ordinal: int
    ordinal: int
    source_kind: ChunkKind
    text: str
    token_count: int
    char_range: tuple[int, int] = (0, 0)
    overflow: bool = False
    atomic: bool = False
    short: bool = False
    heading: str | None = None
    section_label: str = ""
    context_prefix: str = ""
    chunk_hash: str = ""
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def embedding_text(self) -> str:
        """进 embedding 的文本 = 前缀 + 原文。前缀绝不进生成上下文。"""
        if self.context_prefix:
            return f"{self.context_prefix}\n{self.text}"
        return self.text

    @property
    def char_len(self) -> int:
        return len(self.text)


@dataclass
class ChunkBuildResult:
    """一篇笔记的切分结果（S1–S4 完整体）。"""

    note_id: str
    chunks: list[Chunk] = field(default_factory=list)
    body_text: str = ""
    canonical_text: str = ""
    status: str = "ok"
    warnings: list[str] = field(default_factory=list)
    stats: dict[str, Any] = field(default_factory=dict)

    def by_kind(self, kind: ChunkKind) -> list[Chunk]:
        return [c for c in self.chunks if c.source_kind == kind]
