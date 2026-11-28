"""Persistent ingest retry consumer."""

from __future__ import annotations

import asyncio
import logging
from typing import Any

log = logging.getLogger(__name__)


class IngestRetryWorker:
    def __init__(self, *, poll_seconds: int = 30, batch_size: int = 20) -> None:
        self.poll_seconds = max(1, int(poll_seconds))
        self.batch_size = max(1, int(batch_size))
        self._task: asyncio.Task | None = None
        self._running = False

    async def start(self) -> None:
        if self._running:
            return
        self._running = True
        self._task = asyncio.create_task(self._loop())
        log.info("IngestRetryWorker started (poll=%ss, batch=%d)",
                 self.poll_seconds, self.batch_size)

    async def stop(self) -> None:
        self._running = False
        if self._task is None:
            return
        self._task.cancel()
        try:
            await self._task
        except asyncio.CancelledError:
            pass
        self._task = None
        log.info("IngestRetryWorker stopped")

    async def _loop(self) -> None:
        while self._running:
            try:
                await self.run_once()
            except Exception as e:
                log.warning("IngestRetryWorker cycle failed: %s", e)
            await asyncio.sleep(self.poll_seconds)

    async def run_once(self, limit: int | None = None) -> dict[str, int]:
        from omnibox_agent.services.chunk_index import index_note
        from omnibox_agent.services.ingest_queue import get_ingest_queue
        from omnibox_agent.services.note_loader import load_note_by_id

        queue = get_ingest_queue()
        rows = queue.due(limit=limit or self.batch_size)
        stats = {"claimed": len(rows), "indexed": 0, "failed": 0, "missing": 0}
        for row in rows:
            note_id = str(row.get("note_id") or "")
            if not note_id:
                continue
            note = await asyncio.to_thread(load_note_by_id, note_id)
            if note is None:
                queue.mark_done(note_id)
                stats["missing"] += 1
                continue
            result = await index_note(note, queue=queue)
            if result.status == "failed":
                stats["failed"] += 1
            else:
                stats["indexed"] += 1
        if rows:
            log.info("IngestRetryWorker cycle: %s", stats)
        return stats


_worker: IngestRetryWorker | None = None


def get_ingest_retry_worker(config: Any = None) -> IngestRetryWorker:
    global _worker
    if _worker is None:
        poll_seconds = int(getattr(config, "retry_poll_seconds", 30) or 30)
        batch_size = int(getattr(config, "retry_batch_size", 20) or 20)
        _worker = IngestRetryWorker(
            poll_seconds=poll_seconds,
            batch_size=batch_size,
        )
    return _worker
