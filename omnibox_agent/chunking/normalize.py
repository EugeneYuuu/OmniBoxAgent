"""S1 归一化（§2 S1）。

不做"拼成一坨"，按来源保留独立 Segment。这里全部是纯函数——每条清洗规则
都能单测，且不依赖 DB / 网络 / LLM。

清洗规则（对应设计 S1 四条）：
  1. 去零宽字符、统一全半角、合并 3 个以上连续换行
  2. URL 抽出单独存 meta["links"]，正文保留占位 `[链接]`
     （URL 参与 embedding 会污染语义，但检索到链接本身有价值）
  3. 纯话题标签串不单独成 chunk，只并进 title 的增强串
  4. 语言检测写进 Segment.meta["lang"]，供后续加权预估
"""

from __future__ import annotations

import re
import unicodedata
from typing import Any

from omnibox_agent.chunking.tokenizer import detect_lang
from omnibox_agent.chunking.types import Segment


_ZERO_WIDTH_RE = re.compile(r"[\u200b-\u200f\u2060\ufeff\u00ad]")
_URL_RE = re.compile(r"https?://[^\s<>\"'（）()\[\]【】，。；]+")
_MULTI_NEWLINE_RE = re.compile(r"\n{3,}")

_EMOJI_ORDINAL_RE = re.compile(r"(?m)^([0-9])\ufe0f?\u20e3[ \t]*")
_EMOJI_TEN_RE = re.compile(r"(?m)^\U0001F51F[ \t]*")
_CIRCLED_DIGITS = "①②③④⑤⑥⑦⑧⑨⑩⑪⑫⑬⑭⑮⑯⑰⑱⑲⑳"
_CIRCLED_RE = re.compile(r"(?m)^([" + re.escape(_CIRCLED_DIGITS) + r"])[ \t]*")

_TAG_TOKEN = r"(?<![A-Za-z0-9])#[^\s#]+#?"
_TAG_TOKEN_RE = re.compile(_TAG_TOKEN)
_FILLER_ONLY_RE = re.compile(r"^[\s|｜/\\·・\-—_,，.。;；:：、!！?？~～]*$")
_TOPIC_SUFFIX_RE = re.compile(r"\[话题\]#?")
_TAG_OR_MENTION_RE = re.compile(r"[#@][^\s#@]+")


def clean_text(text: str | None) -> str:
    """基础清洗：换行统一、去零宽、序号归一、全半角统一、空行压缩。"""
    if not text:
        return ""
    text = str(text).replace("\r\n", "\n").replace("\r", "\n")
    text = _ZERO_WIDTH_RE.sub("", text)
    text = _EMOJI_ORDINAL_RE.sub(lambda m: f"{m.group(1)}. ", text)
    text = _EMOJI_TEN_RE.sub("10. ", text)
    text = _CIRCLED_RE.sub(lambda m: f"{_CIRCLED_DIGITS.index(m.group(1)) + 1}. ", text)
    text = unicodedata.normalize("NFKC", text)
    text = _MULTI_NEWLINE_RE.sub("\n\n", text)
    text = "\n".join(line.rstrip() for line in text.split("\n"))
    return text.strip()


def strip_urls(text: str) -> tuple[str, list[str]]:
    """抽出 URL 存 meta["links"]，正文留 `[链接]` 占位。

    返回 (替换后的文本, 去重后的链接列表)。链接顺序按出现顺序保留。
    """
    if not text:
        return "", []
    links: list[str] = []

    def _repl(m: re.Match[str]) -> str:
        url = m.group(0).rstrip(".,;:!?)]}")
        if url not in links:
            links.append(url)
        return "[链接]"

    return _URL_RE.sub(_repl, text), links


def split_tag_lines(text: str) -> tuple[str, str]:
    """移除行内话题标签，返回 (正文, 标签串)。

    标签不单独成 chunk（§2 S1 第三条）：它语义密度极低，独立成块只会稀释
    向量；并入 title 的增强串即可被前缀带到 embedding 里。

    只剥"整行纯标签"不够，真实数据里三种残留在咬人：
      - 标签紧贴正文："都去吃!#内蒙古[话题]#"；
      - 标签夹在段落之间："正文1\\n#a #b\\n正文2"；
      - 标签行里夹分隔符："#a[话题]#  | #b[话题]#  |"（行尾不是标签，按行尾剥会漏）。
    所以按 token 移除而不是按行尾剥；移除后只剩分隔符的行整行丢弃。
    `(?<![A-Za-z0-9])` 保证 `C#` / `F#` 这类技术名词不被误伤。
    """
    if not text:
        return "", ""
    kept: list[str] = []
    tag_tokens: list[str] = []
    for line in text.split("\n"):
        line = line.rstrip()
        if not line.strip():
            kept.append(line)
            continue
        found = _TAG_TOKEN_RE.findall(line)
        if found:
            tag_tokens.extend(
                t for t in (_TOPIC_SUFFIX_RE.sub(" ", x).strip() for x in found) if t
            )
            line = _TAG_TOKEN_RE.sub(" ", line).rstrip()
        if not line.strip() or _FILLER_ONLY_RE.match(line.strip()):
            continue
        kept.append(line)
    body = "\n".join(kept).strip()
    return body, " ".join(tag_tokens)


def is_effectively_empty(text: str | None) -> bool:
    """纯 emoji / 纯标签 / 纯 URL 归一化后是否为空（§3.1 三行 → empty 终态）。"""
    if not text:
        return True
    stripped = _URL_RE.sub("", text).replace("[链接]", "")
    stripped = _TAG_OR_MENTION_RE.sub("", stripped)
    for ch in stripped:
        if ch.isspace():
            continue
        cat = unicodedata.category(ch)
        if cat.startswith("S") or cat.startswith("P"):
            continue
        return False
    return True


def _title_enhancement(title: str, tags: str) -> str:
    """标题增强串：title + tags（短正文靠它补语义，见 §3.1 极短行）。"""
    parts = [p for p in (title.strip(), (tags or "").strip()) if p]
    return " ｜ ".join(parts)


def normalize_note(note: Any, *, max_comments: int = 0) -> list[Segment]:
    """把 NoteRecord 归一化为按来源拆开的 Segment 列表。

    Args:
        note: NoteRecord（duck typing：title / content / tags / comments /
              images / videos / id）
        max_comments: >0 时按上限截断（默认 0 = 不截断——旧实现"第 51 条起
              直接丢弃且无记录"正是 §1 判定 #3 要废除的行为）。

    Returns:
        Segments，顺序：title → body → media* → comment*。
    """
    segments: list[Segment] = []

    title = clean_text(getattr(note, "title", "") or "")
    tags = str(getattr(note, "tags", "") or "")
    content = clean_text(getattr(note, "content", "") or "")
    content, links = strip_urls(content)
    content, inline_tags = split_tag_lines(content)
    all_tags = " ".join(x for x in (tags.strip(), inline_tags) if x).strip()

    if title:
        segments.append(Segment(
            kind="title",
            text=title,
            ordinal=0,
            meta={
                "tags": all_tags,
                "enhanced": _title_enhancement(title, all_tags),
                "lang": detect_lang(title),
            },
        ))
    elif all_tags:
        segments.append(Segment(
            kind="title",
            text=all_tags,
            ordinal=0,
            meta={"tags": all_tags, "enhanced": all_tags, "lang": detect_lang(all_tags)},
        ))

    if content and not is_effectively_empty(content):
        segments.append(Segment(
            kind="body",
            text=content,
            ordinal=0,
            meta={"links": links, "lang": detect_lang(content)},
        ))

    from omnibox_agent.chunking.media import media_segments

    segments.extend(media_segments(note))

    comments = list(getattr(note, "comments", []) or [])
    if max_comments and max_comments > 0:
        comments = comments[:max_comments]
    segments.extend(_comment_segments(comments))

    return segments


def _comment_segments(comments: list[Any]) -> list[Segment]:
    """评论 → Segment：**子回复并入父评论**（§3.2「评论楼中楼」）。

    为什么必须合并而不是各自成块：子回复（"同问"、"在哪家"）单看没有主语，
    独立成块既召回不准也读不懂；父评论 + 回复拼成一段才是一个完整语义单元。
    子回复前加「回复 @父作者：」，让生成侧知道这句话是在回应谁。

    父评论不在本批（被截断 / 未加载）时，子回复退化为独立 Segment ——
    宁可单独成块，也不丢内容。
    """
    by_id = {
        str(getattr(c, "comment_id", "") or ""): c
        for c in comments
        if str(getattr(c, "comment_id", "") or "")
    }
    children: dict[str, list[Any]] = {}
    roots: list[Any] = []
    for c in comments:
        parent = str(getattr(c, "reply_to", "") or "")
        if parent and parent in by_id:
            children.setdefault(parent, []).append(c)
        else:
            roots.append(c)

    out: list[Segment] = []
    for i, c in enumerate(roots):
        text = clean_text(getattr(c, "content", "") or "")
        if not text:
            continue
        author = str(getattr(c, "author_name", "") or "").strip()
        replies = children.get(str(getattr(c, "comment_id", "") or ""), [])
        lines = [text]
        for r in replies:
            reply_text = clean_text(getattr(r, "content", "") or "")
            if not reply_text:
                continue
            reply_author = str(getattr(r, "author_name", "") or "").strip()
            lead = f"回复 @{author}：" if author else "回复："
            said = f"{lead}{reply_text}"
            if reply_author:
                said = f"{said}（{reply_author}）"
            lines.append(said)
        merged = "\n".join(lines)
        out.append(Segment(
            kind="comment",
            text=merged,
            ordinal=i,
            meta={
                "author": author,
                "like_count": int(getattr(c, "like_count", 0) or 0),
                "create_time": int(getattr(c, "create_time", 0) or 0),
                "comment_id": str(getattr(c, "comment_id", "") or ""),
                "reply_to": str(getattr(c, "reply_to", "") or ""),
                "reply_count": len(replies),
                "lang": detect_lang(merged),
            },
        ))
    return out
