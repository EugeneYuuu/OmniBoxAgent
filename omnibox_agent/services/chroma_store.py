"""ChromaDB 门面：集合句柄解析 + 读写原语。

集合只有两种概念：
  - **生效集合**（`active_collection_name()`）：读路径唯一入口，`VECTOR_COLLECTION`
    可显式覆盖（灰度/回滚/影子比对）；为空时解析为当前配置下的 chunk 索引集合
    `omnihub_items_{model}-{dim}-{chunk-algo}`。
  - **具名集合**（`resolve_collection(name)`）：长期记忆 L3 等旁路集合显式传名。

没有"默认单集合单例"：旧实现把 `cfg.chroma.collection_name` 硬编码成模块级
单例，导致同一个集合可能出现两套句柄缓存（reset 后一套失效、一套指向已删
集合），且读路径无法切库。该入口已删除。
"""

import json
import logging
import time
from typing import Any, Optional

import chromadb
from chromadb.config import Settings as ChromaSettings

from omnibox_agent.core.config import get_config

log = logging.getLogger(__name__)

USER_MEMORIES_COLLECTION = "omnihub_user_memories"

_client: Any = None
_named_collections: dict[str, Any] = {}
_distinct_cache: dict[tuple[str, str], tuple[float, int]] = {}
_DISTINCT_TTL_SEC = 60.0


def _get_client():
    global _client
    if _client is not None:
        return _client

    cfg = get_config().chroma
    if cfg.mode == "http":
        _client = chromadb.HttpClient(
            host=cfg.host,
            port=cfg.port,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        log.info("ChromaDB HTTP client connected to %s:%s", cfg.host, cfg.port)
    else:
        _client = chromadb.PersistentClient(
            path=cfg.persist_dir,
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        log.info("ChromaDB PersistentClient initialized at %s", cfg.persist_dir)

    return _client


def chunk_collection_name() -> str:
    """当前配置下 chunk 索引集合名（= 写入目标 = 默认读取目标）。"""
    from omnibox_agent.chunking.indexer import collection_name, index_version

    cfg = get_config()
    iv = index_version(
        cfg.embedding.model,
        cfg.embedding.dimension,
        cfg.chunking.algo_version,
    )
    return collection_name(iv, cfg.chunking.index_collection_prefix)


def active_collection_name() -> str:
    """读路径生效集合名。

    `VECTOR_COLLECTION` 非空 = 显式指定（影子比对读另一库、或临时指回快照）；
    为空 = 当前配置的 chunk 索引集合。写路径不读它，写入目标永远是
    `chunk_collection_name()`。
    """
    override = (getattr(get_config().chroma, "vector_collection", "") or "").strip()
    return override or chunk_collection_name()


def get_named_collection(name: str) -> Any:
    """按名字获取（或创建）集合，模块级缓存。探测失败向上抛（调用方降级）。"""
    if name in _named_collections:
        return _named_collections[name]

    client = _get_client()
    try:
        coll = client.get_collection(name)
        log.info("ChromaDB collection '%s' found, count=%s", name, coll.count())
    except Exception:
        coll = client.create_collection(
            name=name,
            metadata={"hnsw:space": "cosine"},
        )
        log.info("ChromaDB collection '%s' created", name)
    _named_collections[name] = coll
    return coll


def resolve_collection(name: str | None = None) -> Any:
    """所有读写函数的统一集合入口：显式名优先，否则走 `active_collection_name()`。"""
    return get_named_collection((name or "").strip() or active_collection_name())


def reset_collection(name: str | None = None, *, approved: bool = False) -> None:
    """删除集合并清缓存（测试 / 全量重建）。

    `name` 为空 = 删除当前生效集合。删除后下一句 `resolve_collection` 会重建
    空集合（get_or_create 语义）。

    **删非空集合需要审批**（`core/destructive.py`）：这是"一条命令清空线上
    索引"的入口，误跑的代价是不可逆的。空集合照删不误——那种情况下没有可丢
    的东西，加审批只会让测试和重建流程到处塞 `approved=True`。
    条数读不到（自定义 client / 假实现）时按"未知"处理并放行，不因为适配层
    的实现细节把正常重建卡死。
    """
    client = _get_client()
    target = (name or "").strip() or active_collection_name()
    try:
        coll = get_named_collection(target)
        size = int(coll.count())
    except Exception:
        size = 0
    if size > 0:
        from omnibox_agent.core.destructive import OP_RESET_COLLECTION, require_approval

        require_approval(
            OP_RESET_COLLECTION,
            approved=approved,
            targets=size,
            detail=f"集合 {target!r} 有 {size} 条向量将被整库删除",
        )
    try:
        client.delete_collection(target)
        log.warning("ChromaDB collection '%s' deleted", target)
    except Exception:
        pass
    _named_collections.pop(target, None)
    _distinct_cache.clear()
    if not (name or "").strip():
        try:
            from omnibox_agent.services.entity_index import get_entity_index
            from omnibox_agent.services.profile_index import profile_collection_name
            from omnibox_agent.services.sparse_index import get_sparse_index

            get_sparse_index().clear()
            get_entity_index().clear()
            reset_collection(profile_collection_name(), approved=True)
        except Exception as derived_error:
            log.warning("Derived index reset failed: %s", derived_error)
    try:
        from omnibox_agent.services.retrieval_cache import bump_vector_version
        bump_vector_version()
    except Exception:
        pass


def upsert_vectors(
    ids: list[str],
    embeddings: list[list[float]],
    metadatas: list[dict],
    documents: list[str],
    collection: str | None = None,
) -> None:
    coll = resolve_collection(collection)
    coll.upsert(ids=ids, embeddings=embeddings, metadatas=metadatas, documents=documents)
    log.debug("Upserted %d vectors into %s", len(ids), getattr(coll, "name", "?"))


def delete_vectors(ids: list[str], collection: str | None = None) -> None:
    coll = resolve_collection(collection)
    coll.delete(ids=ids)
    log.debug("Deleted %d vectors from %s", len(ids), getattr(coll, "name", "?"))


def _count_with_where(coll: Any, where: dict | None) -> int:
    """按 where 统计条数。

    **不能**用 `coll.count(where=...)`：chromadb 1.5.x 的 `Collection.count()`
    只接受 `read_level`，传 where 直接 TypeError（被上层 except 吞掉后：
    `delete_notes` 恒返回 -1、`count_vectors` 恒返回 0）。只能用 get 取 ids 计数。
    """
    if not where:
        return int(coll.count())
    got = coll.get(where=where, include=[])
    return len(got.get("ids") or [])


def delete_notes(note_ids: list[str], collection: str | None = None) -> int:
    """按 note_id 删除该笔记的全部 chunk（源被删除 / 取消收藏时的 pruning）。

    一条笔记有任意数量 chunk，枚举 id 既脆又慢；metadata 里的 `note_id` 是
    索引时写入的权威键，`where` 删除天然覆盖任意条数（含未来新增的 kind）。

    Returns:
        删除后该 where 条件命中的剩余条数（0 = 删干净；-1 = 读不到，无法确认）。
    """
    ids = [str(n) for n in note_ids if str(n or "").strip()]
    if not ids:
        return 0
    coll = resolve_collection(collection)
    where = {"note_id": {"$in": ids}}
    try:
        coll.delete(where=where)
    except Exception as e:
        log.warning("delete_notes failed for %d notes: %s", len(ids), e)
        return -1
    try:
        return _count_with_where(coll, where)
    except Exception:
        return -1


def query_vectors(
    query_embedding: list[float],
    n_results: int = 20,
    where: Optional[dict] = None,
    where_document: Optional[dict] = None,
    collection: str | None = None,
) -> dict:
    coll = resolve_collection(collection)
    kwargs: dict = {
        "query_embeddings": [query_embedding],
        "n_results": n_results,
    }
    if where:
        kwargs["where"] = where
    if where_document:
        kwargs["where_document"] = where_document
    return coll.query(**kwargs)


def count_vectors(where: Optional[dict] = None, collection: str | None = None) -> int:
    """按 where 过滤统计向量（chunk）条数。失败返回 0。"""
    coll = resolve_collection(collection)
    try:
        return _count_with_where(coll, where)
    except Exception:
        return 0


def count_distinct_notes(where: Optional[dict] = None, collection: str | None = None) -> int:
    """按 where 过滤统计不重复的 note 数（召回预算按笔记口径换算用）。

    ChromaDB 没有 distinct 计数，只能取 metadata 去重——单次是 O(库)。召回预算
    在每次会话检索前会问一次，所以这里带 60s 进程内缓存：库有写入时
    `bump_vector_version` 已经会让检索缓存失效，本缓存只是省掉重复全表扫描，
    最多滞后一个 TTL，对"预算"这种量级不敏感的用途无影响。
    """
    key = (
        (collection or "").strip() or active_collection_name(),
        json.dumps(where, sort_keys=True, default=str) if where else "",
    )
    now = time.time()
    hit = _distinct_cache.get(key)
    if hit and (now - hit[0]) < _DISTINCT_TTL_SEC:
        return hit[1]

    coll = resolve_collection(collection)
    try:
        got = coll.get(where=where, include=["metadatas"])
    except Exception as e:
        log.debug("count_distinct_notes failed: %s", e)
        return 0
    notes = {
        str((m or {}).get("note_id") or (m or {}).get("content_id"))
        for m in (got.get("metadatas") or [])
        if (m or {}).get("note_id") or (m or {}).get("content_id")
    }
    _distinct_cache[key] = (now, len(notes))
    return len(notes)


def get_comment_docs(content_ids: list[int], collection: str | None = None) -> dict[int, str]:
    """按 content_id 取回各笔记的评论区全文（source_kind=comment 的 chunk 拼接）。

    评论区兜底检索用（正文找不到问题语义时，再去评论区找）。评论按「每条评论
    一个 chunk」索引，同一笔记可能有多块，必须**按 ordinal 排序拼接**；旧实现
    「防御性保留最长文本」基于「每内容一条评论向量」的假设，该假设已不成立。

    Returns:
        {content_id: 评论全文}，仅含有评论 chunk 的笔记。
    """
    if not content_ids:
        return {}
    coll = resolve_collection(collection)
    result: dict[int, list[tuple[int, str]]] = {}
    try:
        fetched = coll.get(
            where={"$and": [
                {"note_id": {"$in": [str(c) for c in content_ids]}},
                {"source_kind": "comment"},
            ]},
            include=["metadatas", "documents"],
        )
        metas = fetched.get("metadatas") or []
        docs = fetched.get("documents") or []
        for i in range(len(metas)):
            meta = metas[i] or {}
            cid = meta.get("note_id") or meta.get("content_id")
            text = (docs[i] if i < len(docs) else "") or ""
            if cid is None or not text.strip():
                continue
            try:
                cid_int = int(cid)
            except (TypeError, ValueError):
                continue
            result.setdefault(cid_int, []).append((int(meta.get("ordinal") or 0), text.strip()))
    except Exception as e:
        log.warning("get_comment_docs failed: %s", e)
    return {
        cid: "\n".join(t for _, t in sorted(parts, key=lambda p: p[0]))
        for cid, parts in result.items()
    }


def get_note_index_states(
    content_ids: list[int],
    collection: str | None = None,
) -> dict[int, dict[str, Any]]:
    if not content_ids:
        return {}
    coll = resolve_collection(collection)
    grouped: dict[int, list[dict]] = {}
    ids = [str(c) for c in content_ids]
    for i in range(0, len(ids), 500):
        part = ids[i:i + 500]
        try:
            fetched = coll.get(
                where={"note_id": {"$in": part}},
                include=["metadatas"],
            )
        except Exception as e:
            log.warning("get_note_index_states failed: %s", e)
            continue
        for meta in fetched.get("metadatas") or []:
            m = meta or {}
            try:
                nid = int(m.get("note_id"))
            except (TypeError, ValueError):
                continue
            grouped.setdefault(nid, []).append(m)

    states: dict[int, dict[str, Any]] = {}
    for nid, rows in grouped.items():
        totals = {
            int(row.get("total_chunks") or 0)
            for row in rows
        }
        total = max(totals, default=0)
        chunk_ids = {
            str(row.get("chunk_id") or "")
            for row in rows
            if row.get("chunk_id")
        }
        complete = (
            total > 0
            and len(chunk_ids) >= total
        )
        states[nid] = {
            "doc_hash": str(rows[0].get("doc_hash") or ""),
            "total": total,
            "indexed": len(chunk_ids),
            "complete": complete,
        }
    return states


def get_vectors_by_doc_hash(
    doc_hash: str,
    collection: str | None = None,
    *,
    exclude_note: str = "",
) -> tuple[dict[str, list[float]], str]:
    """按整篇指纹取「已索引的同内容笔记」及其向量（§3.1 重复收藏 / 跨平台同内容）。

    对应 llama_index `IngestionPipeline` 的 document_hash 跳过与
    `cocoindex memo` 的跨源复用：同一段原文不该付第二次 embedding。

    Args:
        doc_hash: `indexer.doc_hash()` 产出的整篇指纹
        exclude_note: 自己的 note_id（避免把自己当复用源）

    Returns:
        ({chunk_hash: embedding}, dup_of_note_id)；无他篇同指纹时返回 ({}, "")。
    """
    h = (doc_hash or "").strip()
    if not h:
        return {}, ""
    coll = resolve_collection(collection)
    try:
        got = coll.get(where={"doc_hash": h}, include=["embeddings", "metadatas"])
    except Exception as e:
        log.warning("get_vectors_by_doc_hash failed: %s", e)
        return {}, ""

    raw_embs = got.get("embeddings")
    embs = list(raw_embs) if raw_embs is not None else []
    metas = list(got.get("metadatas") or [])
    dup_of = ""
    out: dict[str, list[float]] = {}
    for i, meta in enumerate(metas):
        m = meta or {}
        nid = str(m.get("note_id") or "")
        if nid and nid != str(exclude_note) and not dup_of:
            dup_of = nid
        ch = str(m.get("chunk_hash") or "")
        if not ch or i >= len(embs) or embs[i] is None:
            continue
        out[ch] = [float(x) for x in embs[i]]
    if not dup_of:
        return {}, ""
    return out, dup_of


def collection_dimension(collection: str | None = None) -> int | None:
    """集合内已有向量的维度；空集合/读失败 = None（无法判定，不是错误）。"""
    coll = resolve_collection(collection)
    try:
        peek = coll.peek(limit=1)
    except Exception:
        return None
    embs = (peek or {}).get("embeddings")
    if embs is None or len(embs) == 0:
        return None
    try:
        return len(embs[0])
    except Exception:
        return None


def ensure_collection_dimension(
    collection: str | None,
    expected: int | None,
) -> int | None:
    """写入前校验维度（§3.3「维度漂移」行：不符即拒绝写入）。

    集合名已带 `{model}:{dim}:{algo}`，正常情况下换模型就换集合；但
    `VECTOR_COLLECTION` 可以手工指向任意集合（灰度/影子/回滚都会用），
    一旦指到旧维度库，Chroma 会照单收下不同维度的向量——结果是同一集合
    混维、检索时距离不可比，且**没有任何报错**。这里在首次写入时拦掉。
    """
    if not expected:
        return None
    dim = collection_dimension(collection)
    if dim is not None and int(dim) != int(expected):
        from omnibox_agent.chunking.errors import DimensionMismatchError

        raise DimensionMismatchError(
            f"collection {collection or active_collection_name()!r} 已有向量维度 "
            f"{dim}，当前配置 {expected}；拒绝写入（改 VECTOR_COLLECTION 或重灌新集合）"
        )
    return dim


def get_indexed_note_ids(
    collection: str | None = None,
    *,
    page_size: int = 5000,
) -> set[str]:
    """枚举索引里出现过的全部 `note_id`（pruning 的输入）。

    分页拉取：Chroma `get()` 一次全量在万级笔记 × 多 chunk 时会吃满内存，
    且没有 select distinct 能力。只取 metadata、不取 documents/embeddings。

    返回 `str` 的 note_id 集合（与写入侧 metadata 同类型，避免 int/str 比对失败）。
    """
    coll = resolve_collection(collection)
    seen: set[str] = set()
    offset = 0
    while True:
        try:
            fetched = coll.get(
                include=["metadatas"], limit=page_size, offset=offset
            )
        except Exception as e:
            log.warning("get_indexed_note_ids failed at offset %d: %s", offset, e)
            break
        metas = (fetched or {}).get("metadatas") or []
        if not metas:
            break
        for meta in metas:
            nid = str((meta or {}).get("note_id") or "").strip()
            if nid:
                seen.add(nid)
        if len(metas) < page_size:
            break
        offset += page_size
    return seen
