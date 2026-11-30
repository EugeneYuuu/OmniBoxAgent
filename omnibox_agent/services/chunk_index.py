"""chunk 索引写入：笔记入库的唯一向量写入口。

一件事：**一篇笔记 → 切分 → 写进 chunk 集合**。调用方只决定写哪个集合
（`collection=None` = `omnihub_items_{index_version}`），其余幂等、分批、
失败终态全在 `chunking.indexer` 里。

调用方：
  - `services/ingestion.py::store_vectors`：在线入库（图片解析完立即写）；
  - `services/ingestion.py::reindex_note`：媒体解析完成后增量补写；
  - `scripts/backfill_chunks.py`：存量回灌。

刻意不做的事：
  - 不写「整篇一个向量」——旧多向量格式（`{note_id}#main` / `#media` /
    `#comments`）已在切片化改造中废除，没有写入方，也没有读取方；
  - 不 silent 失败：`failed` 必须可见（trace + 日志），并保留细粒度原因，
    供回灌脚本识别重试范围。
"""

from __future__ import annotations

import asyncio
import logging
from typing import Any, Callable

from omnibox_agent.chunking import contextualize
from omnibox_agent.chunking import indexer as idx
from omnibox_agent.chunking.chroma_store_adapter import ChromaVectorStore
from omnibox_agent.chunking.pipeline import build_chunks
from omnibox_agent.chunking.tokenizer import count_tokens
from omnibox_agent.core.config import get_config

log = logging.getLogger(__name__)

EmbedFn = Callable[[list[str]], list[list[float]]]
LlmCall = contextualize.LlmCall


def target_collection_name(cfg: Any | None = None) -> str:
    """当前配置下 chunk 索引应写入的集合名：`{prefix}_{model}:{dim}:{algo}`。"""
    cfg = cfg or get_config()
    iv = idx.index_version(
        cfg.embedding.model,
        cfg.embedding.dimension,
        cfg.chunking.algo_version,
    )
    return idx.collection_name(iv, cfg.chunking.index_collection_prefix)


def index_version_string(cfg: Any | None = None) -> str:
    cfg = cfg or get_config()
    return idx.index_version(cfg.embedding.model, cfg.embedding.dimension, cfg.chunking.algo_version)


async def _apply_llm_prefixes(
    result: Any,
    cfg: Any,
    *,
    note: Any,
    llm_call: LlmCall | None = None,
) -> int:
    """S4 档 B：给抽样 chunk 加 LLM 语境前缀，返回实际替换的块数。

    成本闸在 `should_use_llm_prefix`（长文档 + 单块够大 + 每篇配额）：档 B
    每块一次 LLM 调用，全量不可接受。并发跑（一篇最多 20 块），失败由
    `llm_prefix` 内部回退档 A，**绝不阻断写入**。

    chunk_hash 用原档 A 前缀算（`apply_prefix(hash_prefix=...)`），否则 LLM
    措辞漂移会让每次 ingest 都判「变了」→ 幂等失效 + 每次都再调一遍 LLM。
    """
    chunking_cfg = cfg.chunking
    if str(getattr(chunking_cfg, "context_prefix_mode", "rule")).lower() != "llm":
        return 0

    doc_tokens = count_tokens(result.body_text or "")
    limit = int(getattr(chunking_cfg, "llm_prefix_max_per_note", 20))
    picked = []
    for c in result.chunks:
        if contextualize.should_use_llm_prefix(
            c, doc_tokens=doc_tokens, cfg=chunking_cfg, used=len(picked)
        ):
            picked.append(c)
            if len(picked) >= limit:
                break
    if not picked:
        return 0

    title = str(getattr(note, "title", "") or "")
    call = llm_call or contextualize.default_llm_call
    prefixes = await asyncio.gather(
        *[
            contextualize.llm_prefix(
                c, title=title, section_label=c.section_label, llm_call=call
            )
            for c in picked
        ],
        return_exceptions=True,
    )

    applied = 0
    for chunk, prefix in zip(picked, prefixes):
        if isinstance(prefix, BaseException) or not prefix:
            continue
        contextualize.apply_prefix(chunk, prefix, hash_prefix=chunk.context_prefix)
        applied += 1
    if applied:
        log.info("note %s: llm prefix applied to %d/%d chunks",
                 getattr(note, "id", "?"), applied, len(picked))
    return applied


async def index_note(
    note: Any,
    *,
    cfg: Any | None = None,
    collection: str | None = None,
    embed_fn: EmbedFn | None = None,
    store: Any | None = None,
    sparse_store: Any | None = None,
    entity_store: Any | None = None,
    llm_call: LlmCall | None = None,
    queue: Any | None = None,
) -> idx.IndexResult:
    """切分并写入一篇笔记的全部 chunk（幂等 + 批次级 all-or-nothing）。

    Args:
        note: NoteRecord（duck typing）
        cfg: 全局配置；None 时读 `get_config()`
        collection: 目标集合名；None = `target_collection_name(cfg)`
        embed_fn: 注入的 embedding 函数（测试用）；None = 现网 `embed_texts`
        store: `VectorStore` 实现（测试注入 FakeStore）；None = Chroma 适配层
        llm_call: 注入的档 B LLM 调用（测试用）；None = 现网默认调用
        queue: 失败重试队列（测试注入内存/临时库）；None = 现网 SQLite 队列
    """
    cfg = cfg or get_config()
    target = (collection or "").strip() or target_collection_name(cfg)
    using_default_store = store is None
    store = store if store is not None else ChromaVectorStore(target)
    sparse_backend = sparse_store
    entity_backend = entity_store
    if sparse_backend is None and using_default_store:
        from omnibox_agent.services.sparse_index import get_sparse_index

        sparse_backend = get_sparse_index()
    if entity_backend is None and using_default_store:
        from omnibox_agent.services.entity_index import get_entity_index

        entity_backend = get_entity_index()

    result = build_chunks(note, cfg.chunking)
    if result.status != "ok" or not result.chunks:
        res = idx.IndexResult(
            status="empty",
            reason=",".join(result.warnings) or "no_chunks",
        )
        note_id = str(getattr(note, "id", "") or "")
        existing: set[str] = set()
        lister = getattr(store, "list_ids", None)
        if note_id and callable(lister):
            try:
                existing = set(lister({"note_id": note_id}))
            except Exception as e:
                res.status = "failed"
                res.reason = "empty_cleanup_failed"
                res.detail = str(e)
        if existing and res.status == "empty":
            try:
                store.delete_ids(sorted(existing))
                remaining = set(lister({"note_id": note_id}))
                if remaining:
                    raise RuntimeError(f"{len(remaining)} chunks remain after empty cleanup")
            except Exception as e:
                res.status = "failed"
                res.reason = "empty_cleanup_failed"
                res.detail = str(e)
        if res.status == "failed":
            _emit_failure(note, target, res)
        if res.status == "empty" and sparse_backend is not None:
            from omnibox_agent.services.sparse_index import sync_sparse_note

            sync_sparse_note(note, result, store=sparse_backend)
        if res.status == "empty" and entity_backend is not None:
            from omnibox_agent.services.entity_index import sync_entity_note

            sync_entity_note(note, store=entity_backend)
        if res.status == "empty" and using_default_store:
            try:
                from omnibox_agent.services.profile_index import upsert_note_profiles

                upsert_note_profiles(note, result)
            except Exception as e:
                log.warning("profile index failed for note=%s: %s",
                            getattr(note, "id", "?"), e)
        if res.status == "empty":
            _bump_vector_version(getattr(note, "user_id", ""))
        _track_retry(note, res, queue=queue)
        return res

    await _apply_llm_prefixes(result, cfg, note=note, llm_call=llm_call)

    dh = idx.doc_hash(
        result.canonical_text,
        idx.comments_digest(getattr(note, "comments", []) or []),
        cfg.chunking.algo_version,
    )
    iv = index_version_string(cfg)

    existing_doc_hash, existing_chunk_hashes = _read_existing(store, result.chunks)

    reuse_embeddings: dict[str, list[float]] = {}
    dup_of = ""
    if existing_doc_hash != dh:
        getter = getattr(store, "get_embeddings_by_doc_hash", None)
        if callable(getter):
            try:
                reuse_embeddings, dup_of = getter(
                    dh, exclude_note=str(getattr(note, "id", "") or "")
                )
            except Exception as e:
                log.warning("doc_hash reuse lookup failed for note=%s: %s",
                            getattr(note, "id", "?"), e)

    res = await idx.index_chunks(
        result.chunks,
        note,
        embed_fn=embed_fn or _default_embed,
        store=store,
        iv=iv,
        embed_model=cfg.embedding.model,
        algo_version=cfg.chunking.algo_version,
        expected_dim=cfg.embedding.dimension or None,
        batch_size=cfg.chunking.embed_batch_size,
        batch_max_tokens=cfg.chunking.embed_batch_max_tokens,
        doc_hash_value=dh,
        existing_doc_hash=existing_doc_hash,
        existing_chunk_hashes=existing_chunk_hashes,
        reuse_embeddings=reuse_embeddings,
        dup_of=dup_of,
        retries=cfg.chunking.retry_max,
    )

    if res.status in ("indexed", "skipped"):
        stale = _stale_ids(store, note, result.chunks)
        if stale:
            try:
                store.delete_ids(stale)
                remaining = set(store.list_ids({"note_id": str(getattr(note, "id", ""))}))
                leftover = sorted(remaining & set(stale))
                if leftover:
                    raise RuntimeError(f"{len(leftover)} stale chunks remain")
                log.info("chunk index: removed %d stale chunks for note=%s",
                         len(stale), getattr(note, "id", "?"))
            except Exception as e:
                res.status = "failed"
                res.reason = "stale_delete_failed"
                res.detail = str(e)

    if res.status == "failed":
        _emit_failure(note, target, res)
    else:
        if sparse_backend is not None:
            from omnibox_agent.services.sparse_index import sync_sparse_note

            sync_sparse_note(note, result, store=sparse_backend)
        if entity_backend is not None:
            from omnibox_agent.services.entity_index import sync_entity_note

            sync_entity_note(note, store=entity_backend)
        if using_default_store:
            try:
                from omnibox_agent.services.profile_index import upsert_note_profiles

                upsert_note_profiles(note, result)
            except Exception as e:
                log.warning("profile index failed for note=%s: %s",
                            getattr(note, "id", "?"), e)
        _bump_vector_version(getattr(note, "user_id", ""))
    _track_retry(note, res, queue=queue)
    return res



def _track_retry(note: Any, res: Any, *, queue: Any | None = None) -> None:
    """把失败记进持久化队列、把成功从队列里摘掉（§3.3 / §3.5）。

    索引成功却留着旧失败行，会导致后台反复重灌已经好的笔记；索引失败却
    不入队，进程重启后这批笔记就永远没人管了（原实现只打日志）。
    """
    nid = str(getattr(note, "id", "") or "")
    if not nid:
        return
    try:
        q = queue if queue is not None else _default_queue()
        if q is None:
            return
        if res.status == "failed":
            q.record_failure(nid, getattr(res, "reason", "") or "")
        elif res.status in ("indexed", "skipped", "empty"):
            q.mark_done(nid)
    except Exception as e:
        log.warning("ingest retry queue unavailable for note=%s: %s", nid, e)


def _default_queue() -> Any | None:
    from omnibox_agent.services.ingest_queue import get_ingest_queue

    return get_ingest_queue()


def _read_existing(store: Any, chunks: list[Any]) -> tuple[str | None, dict[str, str]]:
    """读目标库已有 doc_hash / chunk_hash（幂等两层的数据来源）。"""
    getter = getattr(store, "get_metadata", None)
    if not callable(getter):
        return None, {}
    metas = getter([c.chunk_id for c in chunks]) or {}
    doc_hash_value = next(
        (str(m.get("doc_hash")) for m in metas.values() if m.get("doc_hash")), None
    )
    hashes = {
        str(cid): str(m.get("chunk_hash"))
        for cid, m in metas.items()
        if m.get("chunk_hash")
    }
    return doc_hash_value, hashes


def _stale_ids(store: Any, note: Any, chunks: list[Any]) -> list[str]:
    """目标库里属于本篇、但不在本次 chunk 集合中的 id（源更新后变短会留下残留）。"""
    lister = getattr(store, "list_ids", None)
    if not callable(lister):
        return []
    note_id = str(getattr(note, "id", "") or "")
    if not note_id:
        return []
    try:
        existing = set(lister({"note_id": note_id}))
    except Exception:
        return []
    keep = {c.chunk_id for c in chunks}
    return sorted(existing - keep)


def _bump_vector_version(user_id: str = "") -> None:
    """写入成功后递增向量版本（P2 §19：完整检索缓存失效）。"""
    try:
        from omnibox_agent.services.retrieval_cache import bump_vector_version

        bump_vector_version(user_id or None)
    except Exception:
        pass


def _emit_failure(note: Any, collection: str, res: Any) -> None:
    """失败终态落 trace（可查、可聚合），不抛、不影响调用方主流程。"""
    note_id = getattr(note, "id", "?")
    log.error(
        "chunk index FAILED: note=%s collection=%s reason=%s detail=%s",
        note_id, collection, getattr(res, "reason", ""), getattr(res, "detail", ""),
    )
    try:
        from omnibox_agent.agent.events import emit_trace

        emit_trace(
            "ingest.index.failed",
            phase="ingest",
            level="error",
            message=f"chunk 索引写入失败：{getattr(res, 'reason', '')}",
            data={
                "note_id": str(note_id),
                "collection": collection,
                "reason": str(getattr(res, "reason", "")),
                "detail": str(getattr(res, "detail", ""))[:500],
            },
        )
    except Exception:
        pass


def _default_embed(texts: list[str]) -> list[list[float]]:
    from omnibox_agent.services.embedding_service import embed_texts

    return embed_texts(texts)
