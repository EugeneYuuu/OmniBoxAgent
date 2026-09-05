"""BM25 补召回通道（实验性，RRF_BM25_ENABLED 默认关）。

设计（对比实验结论）：
  - BM25 只作「补召回」：独立于向量召回，对用户全文做词频检索，把向量池外 /
    弱召回但关键词精确命中的条目补进候选池。
  - 语料与向量化同一份文本：优先用 ChromaDB 的 document（title + 正文），
    未向量化条目回退 MySQL 的 title（无正文可用）。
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


def tokenize(text: str) -> list[str]:
    import jieba
    return [w for w in jieba.lcut(text) if w.strip() and not all(ch in _PUNCT for ch in w)]


def load_corpus(user_id: str, account_ids: list[str]) -> list[dict]:
    """构建 BM25 语料：和向量化同一份文本。

    1) ChromaDB document（title + 正文，向量化用的就是它）——全文；
    2) MySQL 里未向量化的条目回退 title（无正文可用）。

    Returns: [{content_id, text, title, collected_at}]
    """
    corpus: dict[int, dict[str, Any]] = {}

    # 1) Chroma documents（全文）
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
            cid = int(cid)
            corpus[cid] = {
                "content_id": cid,
                "text": (doc or "").strip(),
                "title": (m.get("title") or "").strip(),
                "collected_at": str(m.get("collected_at") or ""),
            }
    except Exception as e:
        log.warning("bm25 chroma corpus load failed: %r", e)

    # 2) MySQL title 兜底（未向量化条目）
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
                        "text": (r[1] or "").strip(),
                        "title": (r[1] or "").strip(),
                        "collected_at": str(r[2] or ""),
                    }
        finally:
            session.close()

    return list(corpus.values())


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
