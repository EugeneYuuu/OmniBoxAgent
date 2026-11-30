"""索引维护：源删除后的向量残留清理（文档 §3.3「源被删除/取消收藏」行）。

增量删除走 `vector_sync.delete_vectors_for_content_ids`（谁删谁知道）；本模块
负责**对账式**清扫——索引里出现、但 MySQL 已经没有的笔记，按日跑一次，
补上"删除事件丢了 / 服务离线期间被删"的漏网。

安全前提：`valid_note_ids` 为空时**拒绝执行**。空集多半是 DB 连不上或查错
库，按空集 pruning 会把整个索引删光。
"""

from __future__ import annotations

import logging
from typing import Any, Iterable

from sqlalchemy import text

log = logging.getLogger(__name__)


def fetch_valid_note_ids(account_ids: Iterable[str] | None = None) -> set[str]:
    """MySQL `content_items` 里当前存在的 note_id 集合（pruning 的"有效集"）。"""
    from omnibox_agent.core.database import get_session

    session = get_session()
    try:
        if account_ids:
            rows = session.execute(
                text("SELECT id FROM content_items WHERE account_id IN :aids"),
                {"aids": tuple(int(a) for a in account_ids)},
            ).fetchall()
        else:
            rows = session.execute(text("SELECT id FROM content_items")).fetchall()
        return {str(r[0]) for r in rows}
    finally:
        session.close()


def prune_orphan_notes(
    *,
    valid_note_ids: set[str] | None = None,
    collection: str | None = None,
    apply: bool = False,
    keep: Iterable[str] | None = None,
) -> dict[str, Any]:
    """删除索引中已无源的笔记全部 chunk。

    Args:
        valid_note_ids: 有效 note_id 集合；None = 从 MySQL 现查
        collection: 目标集合；None = 当前生效集合
        apply: False（默认）= 只报告；True = 真删
        keep: 额外保留的 note_id（如灰度期要留的样本）

    Returns:
        统计 dict（indexed / valid / orphans / deleted / sample）
    """
    from omnibox_agent.services.chroma_store import delete_notes, get_indexed_note_ids

    valid = valid_note_ids if valid_note_ids is not None else fetch_valid_note_ids()
    if not valid:
        raise RuntimeError(
            "valid_note_ids 为空，拒绝 pruning（疑似 DB 不可用/连错库；"
            "空集会把整个索引删光）"
        )

    indexed = get_indexed_note_ids(collection)
    orphans = indexed - set(valid) - {str(k) for k in (keep or [])}
    stats: dict[str, Any] = {
        "indexed_notes": len(indexed),
        "valid_notes": len(valid),
        "orphans": len(orphans),
        "sample": sorted(orphans)[:20],
        "applied": bool(apply),
        "deleted": 0,
    }
    if not apply or not orphans:
        return stats

    targets = sorted(orphans)
    failed_batches = 0
    deleted = 0
    deleted_ids: list[str] = []
    for i in range(0, len(targets), 500):
        batch = targets[i : i + 500]
        remaining = delete_notes(batch, collection=collection)
        if remaining == 0:
            deleted += len(batch)
            deleted_ids.extend(batch)
        else:
            failed_batches += 1
            log.warning(
                "prune batch残留 %s 条（%d..%d），本批计失败",
                remaining, i, i + len(batch),
            )
    stats["deleted"] = deleted
    stats["failed_batches"] = failed_batches
    from omnibox_agent.services.sparse_index import delete_sparse_by_note_ids
    from omnibox_agent.services.entity_index import delete_entity_by_note_ids
    from omnibox_agent.services.profile_index import delete_note_profiles

    stats["sparse_deleted"] = delete_sparse_by_note_ids(deleted_ids)
    stats["entities_deleted"] = delete_entity_by_note_ids(deleted_ids)
    stats["profiles_deleted"] = delete_note_profiles(deleted_ids)
    log.warning(
        "pruned %d/%d orphan notes from index (failed batches=%d)",
        deleted, len(targets), failed_batches,
    )

    try:
        from omnibox_agent.services.retrieval_cache import bump_vector_version

        bump_vector_version(None)
    except Exception:
        pass
    return stats


async def backfill_missing_notes(
    *,
    limit: int = 0,
    sleep_s: float = 0.2,
    collection: str | None = None,
) -> dict[str, Any]:
    """把"库里有、索引里没有"的笔记补灌进索引（§3.5「集合缺失即重建+重灌」）。

    与 `scripts/backfill_chunks.py` 的区别只有筛选条件：这里**只补缺**，
    适合启动期或定期巡检；全量重灌（换模型/换 algo）仍用脚本，那里有
    dry-run 与按用户过滤。

    `sleep_s` 默认留 0.2s：启动期并发去抢 embedding 配额会把在线检索的
    请求挤到 429，宁可慢一点把队列排开（顺带受全局并发闸约束）。
    """
    import asyncio

    from omnibox_agent.services.chroma_store import get_note_index_states
    from omnibox_agent.services.chunk_index import index_note
    from omnibox_agent.services.note_loader import load_note_by_id

    valid = fetch_valid_note_ids()
    numeric_ids = []
    for nid in valid:
        try:
            numeric_ids.append(int(nid))
        except (TypeError, ValueError):
            continue
    states = get_note_index_states(numeric_ids, collection=collection)
    complete = {
        str(nid)
        for nid, state in states.items()
        if state.get("complete")
    }
    missing = sorted(valid - complete)
    if limit and limit > 0:
        missing = missing[:limit]

    stats: dict[str, Any] = {"missing": len(missing), "indexed": 0, "empty": 0, "failed": 0}
    for nid in missing:
        note = await asyncio.to_thread(load_note_by_id, nid)
        if note is None:
            continue
        res = await index_note(note, collection=collection)
        stats[res.status if res.status in ("indexed", "empty", "failed") else "failed"] += 1
        if sleep_s:
            await asyncio.sleep(sleep_s)
    log.warning("backfill missing notes done: %s", stats)
    return stats


async def reconcile_derived_indexes(
    *,
    limit: int = 0,
    sleep_s: float = 0.0,
) -> dict[str, Any]:
    """Repair sparse/entity/profile indexes from authoritative MySQL rows.

    The vector collection remains the source of truth for chunk coverage; this
    reconciliation only repairs the newer derived indexes and removes entries
    whose source note no longer exists.
    """
    import asyncio

    from omnibox_agent.chunking import build_chunks
    from omnibox_agent.core.config import get_config
    from omnibox_agent.services.entity_index import get_entity_index
    from omnibox_agent.services.note_loader import load_notes_for_user
    from omnibox_agent.services.profile_index import (
        delete_note_profiles,
        profile_note_ids,
        upsert_note_profiles,
    )
    from omnibox_agent.services.retrieval_store import get_account_ids
    from omnibox_agent.services.sparse_index import get_sparse_index
    from omnibox_agent.services.vector_sync import get_all_user_ids

    cfg = get_config()
    sparse = get_sparse_index()
    entities = get_entity_index()
    notes = []
    for user_id in get_all_user_ids():
        notes.extend(load_notes_for_user(user_id, get_account_ids(user_id)))
    valid = {str(note.id) for note in notes}
    if limit and limit > 0:
        notes = notes[:limit]

    sparse_existing = sparse.note_ids()
    entity_existing = entities.note_ids()
    profile_existing = profile_note_ids()
    sparse_orphans = sparse_existing - valid
    entity_orphans = entity_existing - valid
    profile_orphans = profile_existing - valid
    if sparse_orphans:
        from omnibox_agent.services.sparse_index import delete_sparse_by_note_ids

        delete_sparse_by_note_ids(sparse_orphans)
    if entity_orphans:
        from omnibox_agent.services.entity_index import delete_entity_by_note_ids

        delete_entity_by_note_ids(entity_orphans)
    if profile_orphans:
        delete_note_profiles(sorted(profile_orphans))

    repaired = 0
    profile_failed = 0
    for note in notes:
        note_id = str(note.id)
        if (note_id in sparse_existing
                and note_id in entity_existing
                and note_id in profile_existing):
            continue
        result = build_chunks(note, cfg.chunking)
        sparse.upsert_note(note, result)
        entities.upsert_note(note)
        try:
            upsert_note_profiles(note, result)
        except Exception as exc:  # noqa: BLE001 - isolate one bad note
            profile_failed += 1
            log.warning("profile reconcile failed for note=%s: %s", note_id, exc)
        repaired += 1
        if sleep_s:
            await asyncio.sleep(sleep_s)

    from omnibox_agent.services.retrieval_cache import bump_vector_version

    bump_vector_version()
    return {
        "valid_notes": len(valid),
        "sparse_orphans": len(sparse_orphans),
        "entity_orphans": len(entity_orphans),
        "profile_orphans": len(profile_orphans),
        "profile_failed": profile_failed,
        "repaired": repaired,
    }
