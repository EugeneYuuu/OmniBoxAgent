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
    for i in range(0, len(targets), 500):
        batch = targets[i : i + 500]
        remaining = delete_notes(batch, collection=collection)
        if remaining == 0:
            deleted += len(batch)
        else:
            failed_batches += 1
            log.warning(
                "prune batch残留 %s 条（%d..%d），本批计失败",
                remaining, i, i + len(batch),
            )
    stats["deleted"] = deleted
    stats["failed_batches"] = failed_batches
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
