"""Vector sync service: keeps ChromaDB in sync with MySQL content_items.

v4.1: single-item ingest and backfill moved to /v1/ingest (multi-modal
pipeline). This module now only provides:
  - get_sync_status(): vector coverage check (/v1/embed/status)
  - delete_vectors_for_content_ids(): vector deletion (/v1/embed/delete)
  - _cleanup_deleted_for_user(): prune stale vectors during ingest-backfill
  - get_all_user_ids(): user_code enumeration for ingest-backfill
"""

import logging

from omnibox_agent.services.chroma_store import (
    delete_notes,
    get_note_index_states,
    resolve_collection,
)
from omnibox_agent.services.retrieval_store import (
    get_all_content_for_user,
    get_account_ids,
)

log = logging.getLogger(__name__)


def get_sync_status(user_id: str, collection: str | None = None) -> dict:
    """Get vector embedding coverage status for a user.

    `collection` 为空 = 当前生效集合（见 chroma_store.active_collection_name）；
    影子比对需要分别统计两个库的覆盖率。
    """
    account_ids = get_account_ids(user_id)
    all_content = get_all_content_for_user(account_ids)
    total = len(all_content)

    content_ids = [c["id"] for c in all_content]
    states = get_note_index_states(content_ids, collection=collection)
    synced = sum(1 for c in all_content if states.get(c["id"], {}).get("complete"))
    stale = sum(
        1
        for c in all_content
        if c["id"] in states and not states[c["id"]].get("complete")
    )

    return {
        "total": total,
        "synced": synced,
        "missing": total - synced - stale,
        "stale": stale,
    }


def delete_vectors_for_content_ids(
    content_ids: list[int],
    collection: str | None = None,
    user_id: str | None = None,
) -> int:
    ids = [str(c) for c in content_ids if str(c).strip()]
    remaining = delete_notes(ids, collection=collection)
    if remaining != 0:
        raise RuntimeError(
            f"删除向量后仍有 {remaining} 条残留"
            if remaining > 0 else "向量删除失败，无法确认残留状态"
        )
    from omnibox_agent.services.sparse_index import get_sparse_index
    from omnibox_agent.services.entity_index import get_entity_index
    from omnibox_agent.services.profile_index import delete_note_profiles

    get_sparse_index().delete_by_note_ids(ids)
    get_entity_index().delete_by_note_ids(ids)
    delete_note_profiles(ids, strict=True)
    _bump_vector_version(user_id or "")
    return len(ids)


def _bump_vector_version(user_id: str = "") -> None:
    """向量删除提交成功后递增向量版本（P2 §19：完整检索缓存失效）。

    带属主递增只失效该用户缓存（防雪崩）；无属主（按 content_id 删除
    拿不到属主）走全局失效。
    """
    try:
        from omnibox_agent.services.retrieval_cache import bump_vector_version
        bump_vector_version(user_id or None)
    except Exception:
        pass


def _cleanup_deleted_for_user(
    user_id: str, existing_content_ids: list[int], collection: str | None = None
) -> None:
    """Remove ChromaDB vectors for a user that no longer exist in MySQL.

    Matches Chroma entries by account_ids using $in filter, then deletes
    vectors whose content_ids are not in the existing set from MySQL.
    """
    account_ids = get_account_ids(user_id)
    if not account_ids:
        return

    try:
        coll = resolve_collection(collection)

        existing_set = {str(cid) for cid in existing_content_ids}

        where_clause: dict = {"user_id": user_id}

        fetched = coll.get(where=where_clause, include=["metadatas"])
        if not fetched or not fetched.get("ids"):
            return

        to_delete = []
        for chroma_id, meta in zip(fetched["ids"], fetched.get("metadatas", [])):
            if not meta:
                continue
            cid = meta.get("note_id") or meta.get("content_id")
            if cid is None:
                continue
            if str(cid) not in existing_set:
                to_delete.append(chroma_id)

        if to_delete:
            coll.delete(ids=to_delete)
            log.info("Cleaned up %d deleted vectors for user %s", len(to_delete), user_id)
            _bump_vector_version(user_id)

    except Exception as e:
        log.warning("Per-user vector cleanup failed for user %s: %s", user_id, e)


def get_all_user_ids() -> list[str]:
    """Get all user_codes from MySQL (for backfill/scheduler).

    Returns public user_codes (not internal ids) so that downstream backfill
    stores ChromaDB user_id = user_code, matching what vector_search filters on.
    """
    from omnibox_agent.core.database import get_session
    from sqlalchemy import text

    session = get_session()
    try:
        result = session.execute(text("SELECT user_code FROM users"))
        return [row[0] for row in result.fetchall()]
    finally:
        session.close()
