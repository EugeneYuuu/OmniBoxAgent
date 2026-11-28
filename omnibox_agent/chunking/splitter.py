"""S3 切分（§2 S3）：策略选择器 + chonkie 切分器本体。

**本项目不写切分算法**。§0 总纲里这一行是"直接复用"：切分本体交给
`feyninc/chonkie` 的 `RecursiveChunker`（token 预算内递归降级）与
`SentenceChunker`（句子边界 + overlap），本项目只负责：

  1. **策略选择**（下表）——按全文尺寸选原子块 / section 切分 / 句子切分；
  2. **喂进去之前的社会笔记弱结构预处理**（S1/S2 的产物）：section 边界、
     表格/代码块保护、评论逐条；
  3. **把 chonkie 的字符偏移换算成正文绝对偏移**，打 overflow / atomic 标记。

| 条件                | 策略                                        | 目标尺寸      |
|---------------------|---------------------------------------------|---------------|
| 全文 ≤ 400 token    | 原子块，不切                                | 1 chunk       |
| 400–1500 token      | 按 section 边界切，section 超限再按段落     | 300–500 token |
| > 1500 token        | section 内按句子切，overlap 50 token        | 300–500 token |
| 评论                | 每条评论一个 chunk，超长才按句切            | 50–300 token  |
| 媒体                | 每个解析结果一个 chunk，不切                | 不切          |

硬约束（每条都有单测）：
  - chunk 必须在句末标点 / 段落边界结束，禁止字符硬切
  - 无标点超长 → 递归到最后一层才按字符硬切，并打 `overflow=True`
  - overlap 只在长文档（> 1500 token）启用
  - 尺寸判定与 L-1 统计共用 `tokenizer.ChunkTokenizer`（同一个对象，口径唯一）
  - 表格 / 代码块整块不切（`atomic=True`）
"""

from __future__ import annotations

import logging
from dataclasses import dataclass
from typing import Any, Iterable, Sequence

from chonkie import RecursiveChunker, RecursiveLevel, RecursiveRules, SentenceChunker

from omnibox_agent.chunking import structure
from omnibox_agent.chunking.tokenizer import ChunkTokenizer, count_tokens
from omnibox_agent.chunking.types import DraftChunk, Section, Segment

log = logging.getLogger(__name__)


_RULES = RecursiveRules(levels=[
    RecursiveLevel(delimiters=["\n\n", "\r\n", "\n"]),
    RecursiveLevel(delimiters=["。", "！", "？", "；", "…", ". ", "! ", "? ", "; "]),
    RecursiveLevel(delimiters=["，", "、", "：", ",", ":", "——"]),
    RecursiveLevel(whitespace=True),
    RecursiveLevel(),
])

_SENTENCE_DELIMS = ["。", "！", "？", "\n", ". ", "! ", "? "]

_MIN_CHARS_PER_CHUNK = 8
_MIN_CHARS_PER_SENTENCE = 12

_RECURSIVE_CACHE: dict[int, RecursiveChunker] = {}
_SENTENCE_CACHE: dict[tuple[int, int], SentenceChunker] = {}


def chunk_tokenizer() -> ChunkTokenizer:
    """切分与指标共用的 tokenizer（同一实现，同一口径）。"""
    global _TOKENIZER
    if _TOKENIZER is None:
        _TOKENIZER = ChunkTokenizer()
    return _TOKENIZER


_TOKENIZER: ChunkTokenizer | None = None


def _recursive_chunker(chunk_size: int) -> RecursiveChunker:
    ch = _RECURSIVE_CACHE.get(chunk_size)
    if ch is None:
        ch = RecursiveChunker(
            tokenizer=chunk_tokenizer(),
            chunk_size=chunk_size,
            rules=_RULES,
            min_characters_per_chunk=_MIN_CHARS_PER_CHUNK,
        )
        _RECURSIVE_CACHE[chunk_size] = ch
    return ch


def _sentence_chunker(chunk_size: int, overlap: int) -> SentenceChunker:
    key = (chunk_size, overlap)
    ch = _SENTENCE_CACHE.get(key)
    if ch is None:
        ch = SentenceChunker(
            tokenizer=chunk_tokenizer(),
            chunk_size=chunk_size,
            chunk_overlap=overlap,
            min_characters_per_sentence=_MIN_CHARS_PER_SENTENCE,
            delim=_SENTENCE_DELIMS,
        )
        _SENTENCE_CACHE[key] = ch
    return ch


@dataclass
class _Span:
    """一段连续文本区间（正文绝对偏移）+ 质量标记。"""

    start: int
    end: int
    overflow: bool = False



def _is_table_line(line: str) -> bool:
    s = line.strip()
    if not s:
        return False
    return s.count("|") >= 2 or s.count("\t") >= 2


def _line_offsets(text: str) -> list[tuple[int, int]]:
    """每行的 (start, end)，end 不含换行符。"""
    out: list[tuple[int, int]] = []
    pos = 0
    for raw in text.split("\n"):
        out.append((pos, pos + len(raw)))
        pos += len(raw) + 1
    return out


def protected_spans(text: str) -> list[tuple[int, int]]:
    """代码块 / 表格的绝对区间：整块不切，交给 chonkie 之外单独成块。"""
    lines = _line_offsets(text)
    spans: list[tuple[int, int]] = []
    i = 0
    while i < len(lines):
        start, _ = lines[i]
        stripped = text[start:lines[i][1]].strip()
        if stripped.startswith("```"):
            j = i + 1
            while j < len(lines):
                if text[lines[j][0]:lines[j][1]].strip().startswith("```"):
                    spans.append((start, lines[j][1]))
                    i = j + 1
                    break
                j += 1
            else:
                spans.append((start, lines[-1][1]))
                i = len(lines)
            continue
        if _is_table_line(text[start:lines[i][1]]):
            j = i
            while j + 1 < len(lines) and _is_table_line(text[lines[j + 1][0]:lines[j + 1][1]]):
                j += 1
            if j > i:
                spans.append((start, lines[j][1]))
                i = j + 1
                continue
        i += 1
    return spans


def _subtract(span: tuple[int, int], holes: Sequence[tuple[int, int]]) -> list[tuple[int, int]]:
    """从 span 中挖掉 holes（保序）。"""
    s, e = span
    out: list[tuple[int, int]] = []
    cur = s
    for hs, he in holes:
        if he <= cur or hs >= e:
            continue
        if hs > cur:
            out.append((cur, min(hs, e)))
        cur = max(cur, he)
        if cur >= e:
            break
    if cur < e:
        out.append((cur, e))
    return [(a, b) for a, b in out if b > a]


def _extend_to_heading(text: str, start: int, end: int) -> tuple[int, int]:
    """把原子块向上吃掉紧邻的标题行。

    否则 `# 花费\\n| 项目 | 金额 |` 里的标题会留在上一块的尾巴上：表格块
    丢了所属小节、上一块多了别人的标题，两侧语义都不完整。
    """
    head = text[:start].rstrip("\n")
    if head.strip():
        line_start = head.rfind("\n") + 1
        if structure.is_heading_line(head[line_start:]):
            start = line_start
    while end < len(text) and text[end] == "\n":
        end += 1
    return start, end



def _shift(piece: str, base: int, pieces: Iterable[Any]) -> list[_Span]:
    """chonkie Chunk（相对当前片段的偏移）→ 正文绝对偏移 span。

    chonkie 自己算的 `start_index/end_index` 是累加的，正常情况下精确；
    这里再做一次文本校验，不匹配就按顺序 `find` 兜底，避免偏移错位把
    覆盖率指标算歪（§4.1 覆盖率是 L-1 第一指标）。
    """
    spans: list[_Span] = []
    cursor = 0
    n = len(piece)
    for ch in pieces:
        body = (getattr(ch, "text", "") or "")
        if not body.strip():
            continue
        cs = int(getattr(ch, "start_index", 0) or 0)
        ce = int(getattr(ch, "end_index", 0) or 0)
        if not (0 <= cs < ce <= n) or piece[cs:ce].strip() != body.strip():
            found = piece.find(body.strip(), cursor)
            if found < 0:
                continue
            cs, ce = found, found + len(body.strip())
        spans.append(_Span(base + cs, base + ce))
        cursor = ce
    return spans


def _punctuation_free(piece: str) -> bool:
    """无任何句读/空白 → 只能硬切（§3.2 无标点长文本行）。"""
    return not any(ch in piece for ch in "。！？；，、,.!?;：:…\n\t ")


def _recursive_spans(text: str, start: int, end: int, chunk_size: int) -> list[_Span]:
    piece = text[start:end]
    if not piece.strip():
        return []
    return _shift(piece, start, _recursive_chunker(chunk_size).chunk(piece))


def _sentence_spans(text: str, start: int, end: int, chunk_size: int, overlap: int) -> list[_Span]:
    piece = text[start:end]
    if not piece.strip():
        return []
    return _shift(piece, start, _sentence_chunker(chunk_size, overlap).chunk(piece))


def _spans_for(
    text: str,
    start: int,
    end: int,
    cfg: Any,
    long_doc: bool,
) -> list[_Span]:
    """一段连续正文 → chonkie 切出的 span（已换算绝对偏移 + overflow）。"""
    target_max = int(getattr(cfg, "target_max_tokens", 500))
    hard_max = int(getattr(cfg, "max_chunk_tokens", 900))
    piece = text[start:end]
    if count_tokens(piece) <= target_max:
        return [_Span(start, end)]

    hard = _punctuation_free(piece)
    if long_doc and not hard:
        spans = _sentence_spans(text, start, end, target_max, int(getattr(cfg, "overlap_tokens", 50)))
    else:
        spans = _recursive_spans(text, start, end, target_max)
    if not spans:
        return [_Span(start, end, overflow=hard)]

    out: list[_Span] = []
    for sp in spans:
        tok = count_tokens(text[sp.start:sp.end])
        if tok > hard_max:
            sub = _recursive_spans(text, sp.start, sp.end, target_max)
            if len(sub) > 1:
                out.extend(_Span(s.start, s.end, overflow=hard) for s in sub)
                continue
            out.append(_Span(sp.start, sp.end, overflow=True))
            continue
        out.append(_Span(sp.start, sp.end, overflow=hard))
    return out



def _section_ranges(text: str, sections: list[Section]) -> list[tuple[int, int, int, str | None]]:
    """section → (start, end, ordinal, heading)，裁到正文边界内。

    区间向两侧补齐到相邻 section 的起点（末尾补到正文结束），让整篇被这些
    区间**平铺**：section 之间只剩 `\\n\\n` 分隔符，不补齐就会在每个分隔符处
    留一个洞，覆盖率（§4.1 第一指标）随小节数量线性下滑。
    """
    n = len(text)
    out: list[tuple[int, int, int, str | None]] = []
    for i, sec in enumerate(sections):
        s = max(0, min(sec.char_range[0], n))
        e = max(0, min(sec.char_range[1], n))
        if e <= s or not text[s:e].strip():
            continue
        out.append((s, e, i, sec.heading))
    if not out:
        return [(0, n, 0, sections[0].heading if sections else None)] if text.strip() else []

    tiled: list[tuple[int, int, int, str | None]] = []
    for i, (s, e, ordinal, heading) in enumerate(out):
        nxt = out[i + 1][0] if i + 1 < len(out) else n
        tiled.append((s, max(e, min(nxt, n)), ordinal, heading))
    return tiled


def _locate(ranges: list[tuple[int, int, int, str | None]], pos: int) -> tuple[int, str | None]:
    for s, e, ordinal, heading in ranges:
        if s <= pos < e:
            return ordinal, heading
    if ranges:
        _, _, ordinal, heading = ranges[-1]
        return ordinal, heading
    return -1, None



def split_body(text: str, sections: list[Section], cfg: Any) -> list[DraftChunk]:
    """正文切分：按 §2 策略选择表产出 DraftChunk（区间基于正文绝对偏移）。"""
    if not text or not text.strip():
        return []

    if count_tokens(text) <= int(getattr(cfg, "atomic_max_tokens", 400)):
        draft = DraftChunk(
            text=text,
            source_kind="body",
            section_ordinal=0 if sections else -1,
            char_range=(0, len(text)),
            heading=sections[0].heading if sections else None,
            atomic=True,
        )
        _mark_short([draft], int(getattr(cfg, "short_tokens", 20)))
        return [draft]

    ranges = _section_ranges(text, sections)
    long_doc = count_tokens(text) > int(getattr(cfg, "long_doc_tokens", 1500))
    protected = [_extend_to_heading(text, s, e) for s, e in protected_spans(text)]

    drafts: list[DraftChunk] = []
    for ps, pe in protected:
        ordinal, heading = _locate(ranges, ps)
        drafts.append(DraftChunk(
            text=text[ps:pe],
            source_kind="body",
            section_ordinal=ordinal,
            char_range=(ps, pe),
            heading=heading,
            atomic=True,
        ))

    for s, e, ordinal, heading in ranges:
        for fs, fe in _subtract((s, e), protected):
            if not text[fs:fe].strip():
                continue
            for sp in _spans_for(text, fs, fe, cfg, long_doc):
                drafts.append(DraftChunk(
                    text=text[sp.start:sp.end],
                    source_kind="body",
                    section_ordinal=ordinal,
                    char_range=(sp.start, sp.end),
                    heading=heading,
                    overflow=sp.overflow,
                ))

    drafts.sort(key=lambda d: d.char_range[0])
    _mark_short(drafts, int(getattr(cfg, "short_tokens", 20)))
    return drafts


def _mark_short(drafts: list[DraftChunk], short_tokens: int) -> None:
    """极短正文打 short 标记（§3.1：拼 title + tags 再 embed）。"""
    for d in drafts:
        if d.source_kind == "body" and count_tokens(d.text) < short_tokens:
            d.short = True


def split_long_media(draft: DraftChunk, cfg: Any) -> list[DraftChunk]:
    """视频解析全文按 S3 同规则切（§2 媒体专项「视频」行）。

    图片整块不切（一张图一个语义单元）；视频解析出来的是「几分钟的口播
    转写」，本身就是长文档，整块塞进一个 chunk 会把开头讲的主题和结尾的
    结论压进同一个向量。切分走与正文同一条 chonkie 递归链，不启用 overlap：
    media chunk 的相邻展开由 parent 侧补，不需要重复内容。

    不超过目标尺寸时原样返回（含 char_range 与 meta，不做无谓重建）。
    """
    text = draft.text or ""
    if count_tokens(text) <= int(getattr(cfg, "target_max_tokens", 500)):
        return [draft]
    out: list[DraftChunk] = []
    for sp in _spans_for(text, 0, len(text), cfg, long_doc=False):
        out.append(DraftChunk(
            text=text[sp.start:sp.end],
            source_kind="media",
            section_ordinal=draft.section_ordinal,
            char_range=(sp.start, sp.end),
            heading=draft.heading,
            overflow=sp.overflow,
            meta=dict(draft.meta),
        ))
    return out


def split_comment(seg: Segment, cfg: Any) -> list[DraftChunk]:
    """评论切分：每条评论一个 chunk；超长才按句切（无 overlap）。

    走与正文同一条 chonkie 递归链（段落→句→分句→字符），只是单条评论
    不参与 section 合并、不启用 overlap——评论之间互相独立，重叠只会
    制造重复内容。
    """
    text = (seg.text or "").strip()
    if not text:
        return []
    target_max = int(getattr(cfg, "target_max_tokens", 500))

    if count_tokens(text) <= target_max:
        return [DraftChunk(
            text=text,
            source_kind="comment",
            section_ordinal=-1,
            char_range=(0, len(text)),
            meta=dict(seg.meta),
        )]

    out: list[DraftChunk] = []
    for sp in _spans_for(text, 0, len(text), cfg, long_doc=False):
        out.append(DraftChunk(
            text=text[sp.start:sp.end],
            source_kind="comment",
            section_ordinal=-1,
            char_range=(sp.start, sp.end),
            overflow=sp.overflow,
            meta=dict(seg.meta),
        ))
    return out


def split_oversized(text: str, max_tokens: int) -> list[tuple[int, int, bool]]:
    """超过 embedding 单条上限的文本 → 递归二分（保留两份，**不平均**）。

    返回相对 text 的 (start, end, overflow) 区间列表。超过 1 个元素即需要
    拆成多个 chunk（每个 chunk 各自一个 id，格式仍是
    `{note_id}#{kind}#{ordinal:03d}`，不使用 `#p1` 之类后缀）。
    """
    if max_tokens <= 0 or count_tokens(text) <= max_tokens:
        return [(0, len(text), False)]

    spans = _recursive_spans(text, 0, len(text), max_tokens)
    if not spans:
        return [(0, len(text), False)]

    out: list[tuple[int, int, bool]] = []
    for sp in spans:
        if count_tokens(text[sp.start:sp.end]) <= max_tokens:
            out.append((sp.start, sp.end, False))
        else:
            out.extend((s, e, True) for s, e in _bisect(text, sp.start, sp.end, max_tokens))
    return out


def _bisect(text: str, start: int, end: int, max_tokens: int) -> list[tuple[int, int]]:
    """按 char 比例二分到 ≤ max_tokens（保证上界，不依赖 tokenizer 可逆）。"""
    tok = count_tokens(text[start:end])
    if tok <= max_tokens or end - start <= 1:
        return [(start, end)]
    ratio = (end - start) / tok
    mid = start + max(1, int(max_tokens * ratio))
    mid = min(mid, end - 1)
    return _bisect(text, start, mid, max_tokens) + _bisect(text, mid, end, max_tokens)
