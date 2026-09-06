"""BM25 补召回通道（RRF_BM25_ENABLED 默认开）。

设计（对比实验结论）：
  - BM25 只作「补召回」：独立于向量召回，对用户全文做词频检索，把向量池外 /
    弱召回但关键词精确命中的条目补进候选池。
  - 语料与向量化同一份文本（标题/正文/媒体全覆盖）：按 content
    聚合 Chroma 的 main（title+正文）与 media（媒体解析）document，过滤"图片/
    视频下载失败"等占位文本；未向量化 / 仅评论向量的条目回退 MySQL title。
  - 不主导排序、不参与抬高组合分截断线（护栏在 ask_orchestrator 收口层）。
  - 分词用 jieba（项目已依赖），BM25 用标准 k1=1.5 / b=0.75。
"""

from __future__ import annotations

import logging
import math
from collections import Counter
from typing import Any

from sqlalchemy import text

from omnibox_agent.core.database import get_session
from omnibox_agent.core.config import get_config

log = logging.getLogger(__name__)

_K1 = 1.5
_B = 0.75
_PUNCT = set("，。！？、；：\"\"''…（）【】《》.,!?;:()[]-—\u3000 ")
# 解析失败/占位类 document（图片下载失败等）不进入 BM25 语料，否则会被当正文
# 索引成噪声命中。只过滤明确失败标记，不误伤正常正文。
_FAILED_MARKERS = (
    "[IMAGE_DOWNLOAD_FAILED]", "下载图片失败", "图片下载失败", "分析图片时出错",
    "解析图片时出错", "图片解析失败", "视频解析失败", "下载视频失败",
)


def _is_failed_doc(doc: str) -> bool:
    d = (doc or "").strip()
    if not d:
        return True
    return any(m in d for m in _FAILED_MARKERS)


def tokenize(text: str) -> list[str]:
    import jieba
    return [w for w in jieba.lcut(text) if w.strip() and not all(ch in _PUNCT for ch in w)]


def load_corpus(user_id: str, account_ids: list[str]) -> list[dict]:
    """构建 BM25 语料：覆盖所有向量文本（标题 / 正文 main / 媒体 media）。

    无论向量还是 BM25，检索都要覆盖同一份全部文本——
    向量侧 vec_main=embed(title+正文)、vec_media=embed(媒体解析)，两路都检索；
    BM25 语料与之对齐：
      1) Chroma 行按 content_id 聚合：title 取行 metadata；正文片段取
         vec_type ∈ {main, media} 且非失败占位（图片下载失败等）的 document，
         多条去重保序拼接（不再后写覆盖）；comments 行不进语料（评论走独立
         补充通道，未覆盖条目由第 2 步 title 兜底）；
      2) MySQL title 兜底：Chroma 未覆盖的条目（未向量化 / 仅评论向量）用 title 补。

    Returns: [{content_id, text, title, collected_at}]
    """
    corpus: dict[int, dict[str, Any]] = {}

    # 1) Chroma documents（main=title+正文 / media=媒体解析），按 content 聚合
    try:
        from omnibox_agent.services.chroma_store import get_named_collection
        coll = get_named_collection(get_config().chroma.collection_name)
        got = coll.get(where={"user_id": user_id}, include=["metadatas", "documents"])
        metas = got.get("metadatas") or []
        docs = got.get("documents") or []
        for m, doc in zip(metas, docs):
            cid = m.get("content_id")
            if cid is None:
                continue
            vt = str((m.get("vec_type") or ""))
            if vt not in ("main", "media"):
                continue
            doc_text = (doc or "").strip()
            if _is_failed_doc(doc_text):
                doc_text = ""
            cid = int(cid)
            entry = corpus.setdefault(cid, {
                "content_id": cid, "title": "", "collected_at": "", "texts": [],
            })
            title = str(m.get("title") or "").strip()
            if title and not entry["title"]:
                entry["title"] = title
            if m.get("collected_at") and not entry["collected_at"]:
                entry["collected_at"] = str(m.get("collected_at"))
            if doc_text and doc_text not in entry["texts"]:
                entry["texts"].append(doc_text)
    except Exception as e:
        log.warning("bm25 chroma corpus load failed: %r", e)

    # 2) MySQL title 兜底（Chroma 未覆盖条目：未向量化 / 仅评论向量）
    if account_ids:
        session = get_session()
        try:
            rows = session.execute(
                text("SELECT id, title, collected_at FROM content_items WHERE account_id IN :aids"),
                {"aids": tuple(account_ids)},
            ).fetchall()
            for r in rows:
                cid = int(r[0])
                if cid not in corpus:
                    corpus[cid] = {
                        "content_id": cid,
                        "title": (r[1] or "").strip(),
                        "collected_at": str(r[2] or ""),
                        "texts": [],
                    }
        finally:
            session.close()

    # 文本 = 标题 + 各 vec 片段（保序，含标题可被词频精确命中）
    out: list[dict] = []
    for cid, e in corpus.items():
        parts: list[str] = []
        if e.get("title"):
            parts.append(e["title"])
        parts.extend(e.get("texts") or [])
        out.append({
            "content_id": cid,
            "text": "\n".join(parts),
            "title": e.get("title") or "",
            "collected_at": e.get("collected_at") or "",
        })
    return out


def bm25_search(query: str, corpus: list[dict], top_n: int = 60) -> list[dict]:
    """对语料跑 BM25，返回 score>0 的 top-n 命中。

    Returns:
        [{content_id:int, title:str, score:float, collected_at:str}]
    """
    if not corpus:
        return []
    qtoks = tokenize(query)
    if not qtoks:
        return []

    docs: list[dict[str, Any]] = []
    for d in corpus:
        fq = Counter(tokenize(d["text"]))
        docs.append({
            "content_id": d["content_id"], "title": d["title"],
            "collected_at": d["collected_at"], "fq": dict(fq),
            "n": sum(fq.values()),
        })
    n_docs = len(docs)
    avgdl = sum(x["n"] for x in docs) / max(1, n_docs)
    df: Counter[str] = Counter()
    for x in docs:
        for t in x["fq"]:
            df[t] += 1

    def _idf(t: str) -> float:
        n = df.get(t, 0)
        return math.log(1 + (n_docs - n + 0.5) / (n + 0.5))

    scored: list[tuple[int, float]] = []
    for x in docs:
        s = 0.0
        for t in qtoks:
            f = x["fq"].get(t, 0)
            if not f:
                continue
            s += _idf(t) * (f * (_K1 + 1)) / (f + _K1 * (1 - _B + _B * x["n"] / avgdl))
        if s > 0:
            scored.append((x["content_id"], s))

    scored.sort(key=lambda p: -p[1])
    by_id = {x["content_id"]: x for x in docs}
    out = []
    for cid, s in scored[:top_n]:
        out.append({
            "content_id": cid, "title": by_id[cid]["title"],
            "score": s, "collected_at": by_id[cid]["collected_at"],
        })
    return out
