"""chroma_store ↔ indexer.VectorStore 适配层（绑定任意 collection 名）。

为什么单独一层：
  - `chunking/indexer.py` 只认 `VectorStore` 协议（`upsert` / `delete_ids`），
    单元测试用内存实现跑，不连 Chroma；
  - `services/chroma_store.py` 是 Chroma 的门面，句柄按集合名解析（迁移
    §5「collection 句柄参数化」）。

适配器只接受显式集合名或当前生效集合，不维护旧整篇向量格式。

chroma_store 采用**函数内延迟导入**：`import chromadb` 有秒级开销，
切片层单测（`tests/chunking`，零服务）不该为它付账。
"""

from __future__ import annotations

from typing import Any


class ChromaVectorStore:
    """`VectorStore` 的 Chroma 实现，可指定写入哪个集合。

    Args:
        collection: 集合名；None/空 = 当前生效集合（`active_collection_name()`）。
    """

    def __init__(self, collection: str | None = None) -> None:
        self._collection = (collection or "").strip()
        self._dim_checked = False

    @property
    def collection(self) -> str:
        """实际生效的集合名（延迟解析，便于配置热切换后立刻生效）。"""
        if self._collection:
            return self._collection
        from omnibox_agent.services.chroma_store import active_collection_name

        return active_collection_name()

    def __repr__(self) -> str:
        return f"ChromaVectorStore({self.collection!r})"


    def upsert(
        self,
        ids: list[str],
        embeddings: list[list[float]],
        metadatas: list[dict],
        documents: list[str],
    ) -> None:
        from omnibox_agent.services import chroma_store

        if not self._dim_checked and embeddings:
            chroma_store.ensure_collection_dimension(
                self._collection or None, len(embeddings[0])
            )
            self._dim_checked = True

        chroma_store.upsert_vectors(
            ids, embeddings, metadatas, documents,
            collection=self._collection or None,
        )

    def delete_ids(self, ids: list[str]) -> None:
        from omnibox_agent.services import chroma_store

        chroma_store.delete_vectors(ids, collection=self._collection or None)


    def get_metadata(self, ids: list[str]) -> dict[str, dict[str, Any]]:
        """按 id 批量取 metadata（不存在或读失败返回空 dict，不抛）。

        只用于幂等判定与影子比对：读失败等于"当成没有旧向量"，最坏结果是
        重算一次 embedding，不会写坏数据。
        """
        if not ids:
            return {}
        from omnibox_agent.services.chroma_store import resolve_collection

        try:
            coll = resolve_collection(self._collection or None)
            got = coll.get(ids=list(ids), include=["metadatas"])
        except Exception:
            return {}
        out: dict[str, dict[str, Any]] = {}
        for cid, meta in zip(got.get("ids") or [], got.get("metadatas") or []):
            if cid and meta:
                out[str(cid)] = dict(meta)
        return out

    def list_ids(self, where: dict[str, Any]) -> list[str]:
        """按 metadata 过滤列出 id（源更新后清理残留 chunk 用）。"""
        from omnibox_agent.services.chroma_store import resolve_collection

        coll = resolve_collection(self._collection or None)
        got = coll.get(where=dict(where), include=["metadatas"])
        return [str(i) for i in (got.get("ids") or []) if i]

    def get_embeddings_by_doc_hash(
        self, doc_hash: str, *, exclude_note: str = ""
    ) -> tuple[dict[str, list[float]], str]:
        """取「同内容的另一篇笔记」的向量与 note_id（§3.1 重复收藏复用）。

        跨平台同内容时标题/前缀不同 → chunk_hash 不匹配 → 复用不到向量，
        但 dup_of 仍会返回，供检索侧合并去重。
        """
        from omnibox_agent.services.chroma_store import get_vectors_by_doc_hash

        return get_vectors_by_doc_hash(
            doc_hash, self._collection or None, exclude_note=exclude_note
        )
