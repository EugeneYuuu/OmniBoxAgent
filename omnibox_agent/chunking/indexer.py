"""S5 向量化（§2 S5）：一条笔记 N 个向量，每个向量只对应一个 chunk。

废除的四件事（§1）：全文单向量、fallback 三段平均、评论拼块、部分失败写半篇。

本模块只做"计划 + 编排"，不直接依赖 Chroma / 网络：`embed_fn` 与 `store`
由调用方注入——这样批次 all-or-nothing、幂等跳过、失败终态都能在单测里
用假实现验证，不需要起服务（对应 airweave 的 unit/integration 分层）。

幂等三层（对应 llama_index `IngestionPipeline` 的 document_hash /
transformation cache / `DocstoreStrategy.UPSERTS`）：
  1. `doc_hash = sha256(canonical_text + comments_digest + chunk_algo_version)`
     → 正文批次整体跳过。**不含 media_digest**，否则"正文先入库、媒体后补"
     每次补写都会改写 doc_hash，把增量补放大成整篇重算。
  2. `chunk_hash = sha256(chunk.text + ctx_prefix)` → chunk 级复用。
  3. `index_version = f"{model}:{dim}:{algo}"` → 进 collection 名
     （`omnihub_items_{index_version}`），换模型即换库，不静默混维。
"""

from __future__ import annotations

import asyncio
import hashlib
import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Protocol

from omnibox_agent.chunking.errors import DimensionMismatchError, EmbedError, IndexWriteError
from omnibox_agent.chunking.tokenizer import count_tokens
from omnibox_agent.chunking.types import CHUNK_ALGO_VERSION, Chunk

log = logging.getLogger(__name__)

class VectorStore(Protocol):
    """向量库最小契约（Chroma 适配层实现，测试用内存实现）。"""

    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
        documents: list[str],
    ) -> None: ...

    def delete_ids(self, ids: list[str]) -> None: ...


EmbedFn = Callable[[list[str]], list[list[float]]]


@dataclass
class VectorRecord:
    """一条待写入向量：id + 文本 + embedding 输入 + metadata。"""

    id: str
    chunk_id: str
    text: str
    embedding_input: str
    chunk_hash: str
    metadata: dict[str, Any] = field(default_factory=dict)
    embedding: list[float] | None = None

    @property
    def token_count(self) -> int:
        return count_tokens(self.embedding_input)


@dataclass
class IndexResult:
    """一次写入的结果（失败必须可见：status + reason 落 ingest_status）。"""

    status: str = "indexed"
    indexed_chunks: int = 0
    skipped_chunks: int = 0
    reused_vectors: int = 0
    batches_total: int = 0
    failed_batches: list[int] = field(default_factory=list)
    reason: str = ""
    detail: str = ""

    @property
    def ok(self) -> bool:
        return self.status in ("indexed", "skipped", "empty")



def doc_hash(
    canonical_text: str,
    comments_digest: str = "",
    algo_version: str = CHUNK_ALGO_VERSION,
) -> str:
    """正文批次指纹：只算语义内容 + 切分算法版本（§3.3「源更新」行）。

    刻意不含 `updated_at` / `collected_at` / `all_parsed` / `media_digest`——
    前三个会让"只改时间不改内容"触发重算，最后一个会让媒体补写放大成整篇重算。
    """
    raw = f"{canonical_text}|{comments_digest}|{algo_version}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:32]


def comments_digest(comments: list[Any]) -> str:
    """评论内容摘要（作者 + 内容 + 点赞顺序稳定）。"""
    parts = []
    for c in comments or []:
        author = str(getattr(c, "author_name", "") or "")
        body = str(getattr(c, "content", "") or "")
        parts.append(f"{author}:{body}")
    return hashlib.sha256("\n".join(parts).encode("utf-8")).hexdigest()[:16]


def index_version(embed_model: str, dimension: int, algo_version: str = CHUNK_ALGO_VERSION) -> str:
    return f"{embed_model}:{dimension}:{algo_version}"


def _sanitize(name: str) -> str:
    """Chroma collection 名约束：3–512 位，字母数字与 ._- 。"""
    out = "".join(ch if (ch.isalnum() or ch in "._-") else "-" for ch in name)
    return out[:480]


def collection_name(iv: str, prefix: str = "omnihub_items") -> str:
    return _sanitize(f"{prefix}_{iv}")



def _parse_collected_ts(collected_at: str) -> int:
    """collected_at → epoch 秒；解析失败返回 0（调用方按"不参与时间过滤"处理）。

    0 是"未知"哨兵。普通查询保留；显式时间窗检索必须 fail-closed 排除，
    否则窗口外/未知时间内容会被误当作命中。
    """
    if not collected_at:
        return 0
    from datetime import datetime, timedelta, timezone

    cst = timezone(timedelta(hours=8))
    s = str(collected_at).replace("T", " ").strip()
    for fmt in ("%Y-%m-%d %H:%M:%S.%f", "%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            dt = datetime.strptime(s[:26 if ".%f" in fmt else len(s)], fmt)
            return int(dt.replace(tzinfo=cst).timestamp())
        except ValueError:
            continue
    return 0


def build_metadata(
    chunk: Chunk,
    note: Any,
    *,
    iv: str,
    embed_model: str = "",
    algo_version: str = CHUNK_ALGO_VERSION,
    doc_hash: str = "",
    dup_of: str = "",
) -> dict[str, Any]:
    """chunk 级 metadata：检索过滤键 + 溯源键 + 幂等键。

    键分三类：源级（note_id / user_id / platform / ...，过滤与租户隔离）、
    chunk 级（chunk_id / parent_id / source_kind / ordinal / char_range /
    chunk_hash，命中粒度与回取）、幂等键（doc_hash / index_version / chunk_hash）。
    """
    media_url = chunk.meta.get("img_url") or chunk.meta.get("video_url") or ""
    meta: dict[str, Any] = {
        "note_id": str(getattr(note, "id", "") or ""),
        "user_id": str(getattr(note, "user_id", "") or ""),
        "account_ids": ",".join(str(a) for a in (getattr(note, "account_ids", []) or [])),
        "platform": str(getattr(note, "platform", "") or ""),
        "platform_name": str(getattr(note, "platform_name", "") or ""),
        "title": str(getattr(note, "title", "") or "")[:200],
        "author_name": str(getattr(note, "author_name", "") or ""),
        "author_name_lower": str(getattr(note, "author_name", "") or "").lower(),
        "cover_url": str(getattr(note, "cover_url", "") or ""),
        "original_url": str(getattr(note, "original_url", "") or ""),
        "collected_at": str(getattr(note, "collected_at", "") or ""),
        "collected_ts": _parse_collected_ts(str(getattr(note, "collected_at", "") or "")),
        "tags": str(getattr(note, "tags", "") or ""),
        "has_image": (
            note.has_content_images()
            if callable(getattr(note, "has_content_images", None))
            else bool(getattr(note, "images", []) or [])
        ),
        "has_video": bool(getattr(note, "videos", []) or []),
        "chunk_id": chunk.chunk_id,
        "parent_id": chunk.parent_id,
        "source_kind": chunk.source_kind,
        "ordinal": int(chunk.ordinal),
        "total_chunks": int(chunk.meta.get("_total_chunks", 0) or 0),
        "section_ordinal": int(chunk.section_ordinal),
        "chunk_chars": len(chunk.text),
        "chunk_tokens": int(chunk.token_count),
        "char_start": int(chunk.char_range[0]),
        "char_end": int(chunk.char_range[1]),
        "chunk_hash": chunk.chunk_hash,
        "overflow": bool(chunk.overflow),
        "atomic": bool(chunk.atomic),
        "media_url": media_url,
        "doc_hash": doc_hash,
        "index_version": iv,
        "embed_model": embed_model,
        "chunk_algo_version": algo_version,
        "dup_of": dup_of,
    }
    return meta


def build_records(
    chunks: list[Chunk],
    note: Any,
    *,
    iv: str,
    embed_model: str = "",
    algo_version: str = CHUNK_ALGO_VERSION,
    doc_hash_value: str = "",
    dup_of: str = "",
) -> list[VectorRecord]:
    """chunk → VectorRecord（一 chunk 一向量，不合并、不平均）。"""
    records: list[VectorRecord] = []
    for c in chunks:
        records.append(VectorRecord(
            id=c.chunk_id,
            chunk_id=c.chunk_id,
            text=c.text,
            embedding_input=c.embedding_text,
            chunk_hash=c.chunk_hash,
            metadata=build_metadata(
                c, note, iv=iv, embed_model=embed_model, algo_version=algo_version,
                doc_hash=doc_hash_value,
                dup_of=dup_of,
            ),
        ))
    return records



def plan_batches(
    records: list[VectorRecord],
    *,
    batch_size: int = 16,
    max_tokens: int = 6000,
) -> list[list[VectorRecord]]:
    """按 token 总量分桶，每批 ≤ batch_size 条（§2 S5 批量规则）。"""
    if not records:
        return []
    size = max(1, int(batch_size))
    batches: list[list[VectorRecord]] = []
    cur: list[VectorRecord] = []
    cur_tok = 0
    for r in records:
        t = r.token_count
        if cur and (len(cur) >= size or cur_tok + t > max_tokens):
            batches.append(cur)
            cur, cur_tok = [], 0
        cur.append(r)
        cur_tok += t
    if cur:
        batches.append(cur)
    return batches



async def index_chunks(
    chunks: list[Chunk],
    note: Any,
    *,
    embed_fn: EmbedFn,
    store: VectorStore,
    iv: str,
    embed_model: str = "",
    algo_version: str = CHUNK_ALGO_VERSION,
    expected_dim: int | None = None,
    batch_size: int = 16,
    batch_max_tokens: int = 6000,
    doc_hash_value: str | None = None,
    existing_doc_hash: str | None = None,
    existing_chunk_hashes: dict[str, str] | None = None,
    reuse_embeddings: dict[str, list[float]] | None = None,
    dup_of: str = "",
    retries: int = 2,
    retry_delay_s: float = 0.5,
) -> IndexResult:
    """批次级 all-or-nothing 写入。

    一次确定的写入批次内，全部 embedding 算完（内存中）才一次性 upsert；
    任一条失败 → 整批不入索引 + 补偿删除 + 记 failed 原因（进重试队列）。

    写入按批执行，但完成判定按整篇 chunk 全集执行。任何一批成功都不代表
    document hash 可以短路；重试必须补齐缺失块后才能进入 skipped。
    """
    if not chunks:
        return IndexResult(status="empty", reason="no_chunks")

    existing_hashes = existing_chunk_hashes or {}
    doc_chunks_complete = all(
        existing_hashes.get(c.chunk_id) == c.chunk_hash
        for c in chunks
        if c.source_kind != "media"
    )

    if (
        existing_doc_hash
        and doc_hash_value
        and existing_doc_hash == doc_hash_value
        and doc_chunks_complete
    ):
        media_pending = [c for c in chunks if c.source_kind == "media"]
        if not media_pending:
            return IndexResult(status="skipped", skipped_chunks=len(chunks),
                               reason="doc_hash_unchanged")
        chunks = media_pending

    reused = 0
    if existing_chunk_hashes:
        kept: list[Chunk] = []
        for c in chunks:
            if existing_chunk_hashes.get(c.chunk_id) == c.chunk_hash:
                reused += 1
                continue
            kept.append(c)
        chunks = kept
        if not chunks:
            return IndexResult(status="skipped", skipped_chunks=reused,
                               reason="chunk_hash_unchanged")

    records = build_records(
        chunks, note, iv=iv, embed_model=embed_model, algo_version=algo_version,
        doc_hash_value=doc_hash_value or "",
        dup_of=dup_of,
    )
    reused_vectors = 0
    if reuse_embeddings:
        for rec, ch in zip(records, chunks):
            emb = reuse_embeddings.get(ch.chunk_hash)
            if emb:
                rec.embedding = list(emb)
                reused_vectors += 1
    batches = plan_batches(records, batch_size=batch_size, max_tokens=batch_max_tokens)

    result = IndexResult(status="indexed", batches_total=len(batches),
                         skipped_chunks=reused, reused_vectors=reused_vectors)
    for bi, batch in enumerate(batches):
        ok, reason, detail = await _write_batch(
            batch,
            embed_fn=embed_fn,
            store=store,
            expected_dim=expected_dim,
            retries=retries,
            retry_delay_s=retry_delay_s,
        )
        if ok:
            result.indexed_chunks += len(batch)
        else:
            result.status = "failed"
            result.failed_batches.append(bi)
            result.reason = reason or "index_write_failed"
            result.detail = detail
            log.warning("index_chunks: note=%s batch %d/%d failed (%s): %s",
                        getattr(note, "id", "?"), bi + 1, len(batches), reason, detail)

    return result


async def _write_batch(
    batch: list[VectorRecord],
    *,
    embed_fn: EmbedFn,
    store: VectorStore,
    expected_dim: int | None,
    retries: int,
    retry_delay_s: float,
) -> tuple[bool, str, str]:
    """单批：embed → 校验 → upsert；失败整批重试 N 次，仍失败则补偿删除。"""
    ids = [r.id for r in batch]
    pending = [r for r in batch if not r.embedding]
    inputs = [r.embedding_input for r in pending]
    last_reason = "unknown"
    last_detail = ""

    for attempt in range(max(0, retries) + 1):
        if attempt:
            await asyncio.sleep(retry_delay_s * (2 ** (attempt - 1)))
        try:
            if pending:
                fresh = await _embed(embed_fn, inputs)
                _validate(fresh, len(pending), expected_dim)
                by_id = {r.id: e for r, e in zip(pending, fresh)}
            else:
                by_id = {}
            embeddings = [by_id[r.id] if r.id in by_id else (r.embedding or [])
                          for r in batch]
            _validate(embeddings, len(batch), expected_dim)
        except EmbedError as e:
            last_reason, last_detail = e.reason, str(e)
            continue
        except DimensionMismatchError as e:
            return False, e.reason, str(e)

        try:
            store.upsert(
                ids=ids,
                embeddings=embeddings,
                metadatas=[r.metadata for r in batch],
                documents=[r.text for r in batch],
            )
            return True, "", ""
        except Exception as e:
            last_reason = IndexWriteError.reason
            last_detail = str(e)
            try:
                store.delete_ids(ids)
            except Exception as de:
                log.warning("compensation delete failed for %d ids: %s", len(ids), de)
            continue

    return False, last_reason, last_detail


async def _embed(embed_fn: EmbedFn, inputs: list[str]) -> list[list[float]]:
    """统一调用 embed_fn（同步/异步、单参/双参皆可）。"""
    try:
        out = embed_fn(inputs)
        if asyncio.iscoroutine(out) or isinstance(out, asyncio.Future):
            out = await out
    except Exception as e:
        raise EmbedError(str(e)) from e
    return out or []


def _validate(
    embeddings: list[list[float]] | None,
    expected_count: int,
    expected_dim: int | None,
) -> None:
    if not embeddings or len(embeddings) != expected_count:
        raise EmbedError(
            f"embedding count mismatch: got {0 if not embeddings else len(embeddings)}, "
            f"expected {expected_count}"
        )
    dims = {len(e) for e in embeddings if e}
    if any(not e for e in embeddings):
        raise EmbedError("empty embedding in batch")
    if len(dims) > 1:
        raise DimensionMismatchError(f"mixed dimensions in one batch: {sorted(dims)}")
    if expected_dim is not None:
        dim = next(iter(dims))
        if dim != expected_dim:
            raise DimensionMismatchError(
                f"embedding dim {dim} != index dim {expected_dim} (index_version 不符，拒绝写入)"
            )
