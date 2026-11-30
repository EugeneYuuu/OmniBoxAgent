"""Note-level multi-representation vectors.

This mirrors LangChain's MultiVectorRetriever pattern: child/profile vectors
are searched for recall, but their metadata maps back to the note id and the
authoritative body is still loaded from the main chunk collection.

The profile collection is separate from the chunk collection on purpose, so it
can be rebuilt and rolled back independently without changing chunk ids or
parent-expansion gold labels.
"""

from __future__ import annotations

import hashlib
import logging
from datetime import datetime
from typing import Any

from omnibox_agent.core.config import get_config
from omnibox_agent.chunking.indexer import collection_name as chroma_collection_name
from omnibox_agent.chunking.indexer import index_version
from omnibox_agent.services.chroma_store import (
    delete_notes,
    ensure_collection_dimension,
    get_named_collection,
    query_vectors,
    upsert_vectors,
)
from omnibox_agent.services.embedding_service import embed_texts
from omnibox_agent.services.filter_utils import to_chroma_where

log = logging.getLogger(__name__)

PROFILE_ALGO_VERSION = "profile-v1"


def _collected_ts(value: Any) -> int:
    if isinstance(value, datetime):
        return int(value.timestamp())
    text = str(value or "").strip()
    if not text:
        return 0
    try:
        return int(datetime.fromisoformat(text.replace("T", " ")).timestamp())
    except (TypeError, ValueError, OSError):
        return 0


def profile_collection_name(cfg: Any | None = None) -> str:
    cfg = cfg or get_config()
    iv = index_version(
        cfg.embedding.model,
        cfg.embedding.dimension,
        PROFILE_ALGO_VERSION,
    )
    return chroma_collection_name(
        iv, f"{cfg.chunking.index_collection_prefix}_profiles")


def _profile_texts(note: Any, result: Any | None = None) -> dict[str, str]:
    from omnibox_agent.services.entity_index import extract_note_entities

    title = str(getattr(note, "title", "") or "").strip()
    tags = str(getattr(note, "tags", "") or "").strip()
    body = str(getattr(note, "content", "") or getattr(note, "summary", "") or "").strip()
    if result is not None:
        body = str(getattr(result, "body_text", "") or body).strip()
    entities = [
        row["raw_name"] for row in extract_note_entities(note)
        if row.get("entity_type") != "tag"
    ]
    keyword_parts = [title, tags, " ".join(entities[:20])]
    return {
        "summary": "\n".join(value for value in (title, tags, body[:800]) if value),
        "keywords": " ".join(value for value in keyword_parts if value),
        "entities": " ".join(value for value in (title, *entities[:30]) if value),
    }


def delete_note_profiles(
    note_ids: list[Any],
    collection: str | None = None,
    strict: bool = False,
) -> int:
    ids = [str(value) for value in note_ids if str(value or "").strip()]
    if not ids:
        return 0
    try:
        remaining = delete_notes(ids, collection=collection or profile_collection_name())
        if remaining != 0:
            raise RuntimeError(
                f"profile vectors remain after delete: {remaining}"
            )
        return len(ids)
    except Exception as exc:  # noqa: BLE001
        log.warning("profile delete failed for %d notes: %s", len(ids), exc)
        if strict:
            raise
        return 0


def upsert_note_profiles(
    note: Any,
    result: Any | None = None,
    *,
    collection: str | None = None,
) -> int:
    texts = _profile_texts(note, result)
    texts = {kind: text for kind, text in texts.items() if text.strip()}
    if not texts:
        return 0
    kinds = list(texts)
    embeddings = embed_texts([texts[kind] for kind in kinds])
    if not embeddings or len(embeddings) != len(kinds):
        return 0
    note_id = str(getattr(note, "id", "") or "")
    user_id = str(getattr(note, "user_id", "") or "")
    if not note_id or not user_id:
        return 0
    target = collection or profile_collection_name()
    delete_note_profiles([note_id], collection=target)
    metadata_base = {
        "note_id": note_id,
        "content_id": note_id,
        "user_id": user_id,
        "platform": str(getattr(note, "platform", "") or ""),
        "platform_name": str(getattr(note, "platform_name", "") or ""),
        "author_name": str(getattr(note, "author_name", "") or ""),
        "title": str(getattr(note, "title", "") or "")[:200],
        "tags": str(getattr(note, "tags", "") or ""),
        "collected_at": str(getattr(note, "collected_at", "") or ""),
        "collected_ts": _collected_ts(getattr(note, "collected_at", "")),
        "has_image": (
            note.has_content_images()
            if callable(getattr(note, "has_content_images", None))
            else bool(getattr(note, "images", None))
        ),
        "has_video": bool(getattr(note, "videos", None)),
        "author_name_lower": str(
            getattr(note, "author_name", "") or "").lower(),
        "profile_kind": "",
        "profile_algo_version": PROFILE_ALGO_VERSION,
        "doc_hash": hashlib.sha256(
            "\x1f".join(texts.values()).encode("utf-8")
        ).hexdigest(),
    }
    ids = [f"{note_id}#profile#{kind}" for kind in kinds]
    metas = [{**metadata_base, "profile_kind": kind} for kind in kinds]
    ensure_collection_dimension(target, get_config().embedding.dimension or None)
    upsert_vectors(
        ids,
        embeddings,
        metas,
        [texts[kind] for kind in kinds],
        collection=target,
    )
    return len(ids)


def search_profiles(
    query_embedding: list[float],
    *,
    user_id: str,
    platform: str | None = None,
    time_start: Any = None,
    time_end: Any = None,
    author: str | None = None,
    content_kind: str | None = None,
    top_n: int = 30,
    collection: str | None = None,
) -> list[dict]:
    if not query_embedding or not user_id:
        return []
    where = to_chroma_where({
        "user_id": user_id,
        "platform": platform,
        "time_start": time_start,
        "time_end": time_end,
        "author": author,
        "content_kind": content_kind,
    })
    try:
        result = query_vectors(
            query_embedding,
            n_results=max(1, int(top_n)),
            where=where,
            collection=collection or profile_collection_name(),
        )
    except Exception as exc:  # noqa: BLE001
        log.warning("profile search skipped: %s", exc)
        return []
    ids = (result.get("ids") or [[]])[0]
    metas = (result.get("metadatas") or [[]])[0]
    dists = (result.get("distances") or [[]])[0]
    best: dict[str, dict] = {}
    for index, vector_id in enumerate(ids):
        meta = metas[index] if index < len(metas) else {}
        note_id = str((meta or {}).get("note_id") or "")
        if not note_id:
            continue
        score = max(0.0, 1.0 - float(dists[index] if index < len(dists) else 1.0))
        current = best.get(note_id)
        if current is None or score > current["score"]:
            best[note_id] = {
                "content_id": int(note_id) if note_id.lstrip("-").isdigit() else note_id,
                "title": str((meta or {}).get("title") or ""),
                "score": score,
                "platform": str((meta or {}).get("platform") or ""),
                "platform_name": str((meta or {}).get("platform_name") or ""),
                "collected_at": str((meta or {}).get("collected_at") or ""),
                "profile_kind": str((meta or {}).get("profile_kind") or ""),
                "channel": "profile",
                "profile_vector_id": str(vector_id),
            }
    return sorted(best.values(), key=lambda item: item["score"], reverse=True)


def ensure_profile_collection(collection: str | None = None) -> Any:
    return get_named_collection(collection or profile_collection_name())


def profile_note_ids(
    user_id: str | None = None,
    collection: str | None = None,
) -> set[str]:
    coll = get_named_collection(collection or profile_collection_name())
    where = {"user_id": user_id} if user_id else None
    rows = coll.get(where=where, include=["metadatas"]) if where else coll.get(
        include=["metadatas"])
    return {
        str((meta or {}).get("note_id"))
        for meta in (rows.get("metadatas") or [])
        if (meta or {}).get("note_id")
    }
