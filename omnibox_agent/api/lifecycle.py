"""Harness lifecycle management and shared utilities (issue #7, #8).

Extracted from routes.py: startup/shutdown, harness singleton, and helpers.
"""

import asyncio
import logging
from typing import Any

log = logging.getLogger(__name__)


_harness: Any = None


_trace_flush_task: asyncio.Task | None = None


async def _trace_flush_worker() -> None:
    """后台线程跑 trace_store.flush_loop_async（每 2s 批量写事件）。"""
    from omnibox_agent.core.trace_store import flush_loop_async

    await asyncio.to_thread(flush_loop_async)


def start_trace_flush() -> None:
    """启动事件批量 flush 任务（幂等）。"""
    global _trace_flush_task
    if _trace_flush_task is None or _trace_flush_task.done():
        _trace_flush_task = asyncio.create_task(_trace_flush_worker())
        log.info("Ask trace flush task started")


def stop_trace_flush() -> None:
    """停止 flush 任务（取消前排空队列）。"""
    global _trace_flush_task
    if _trace_flush_task is not None:
        from omnibox_agent.core.trace_store import flush_now
        try:
            flush_now()
        except Exception as e:
            log.warning("trace flush on stop failed: %s", e)
        _trace_flush_task.cancel()
        _trace_flush_task = None



_trace_cleanup_task: asyncio.Task | None = None


async def _trace_cleanup_worker() -> None:
    """后台线程跑 trace_store.cleanup_loop_async（启动清一次，之后每 N 小时）。"""
    from omnibox_agent.core.trace_store import cleanup_loop_async

    await asyncio.to_thread(cleanup_loop_async)


def start_trace_cleanup() -> None:
    """启动 trace 保留期清理任务（幂等）。"""
    global _trace_cleanup_task
    if _trace_cleanup_task is None or _trace_cleanup_task.done():
        _trace_cleanup_task = asyncio.create_task(_trace_cleanup_worker())
        log.info("Ask trace cleanup task started (retention=3d)")


def stop_trace_cleanup() -> None:
    """停止清理任务。"""
    global _trace_cleanup_task
    if _trace_cleanup_task is not None:
        _trace_cleanup_task.cancel()
        _trace_cleanup_task = None


def get_harness():
    """Get or create the harness singleton. Idempotent — only creates once."""
    global _harness
    if _harness is None:
        from omnibox_agent.agent.harness import AgentHarness
        from omnibox_agent.app.qa.steps import create_ask_agent
        from omnibox_agent.agent.mcp_client import McpManager
        from omnibox_agent.core.config import get_config

        cfg = get_config()
        _harness = AgentHarness(cfg)

        mcp_manager = None
        if cfg.mcp.enabled:
            mcp_manager = McpManager()

        skill_manager = None
        if cfg.skills.enabled:
            from omnibox_agent.skills.manager import SkillManager
            skill_manager = SkillManager(cfg.skills)

        memory_manager = None
        if cfg.memory.enabled or cfg.memory.long_term_enabled:
            from omnibox_agent.services.memory_manager import MemoryManager
            memory_manager = MemoryManager(cfg.memory)

        ask_agent = create_ask_agent(cfg, mcp_registry=mcp_manager)
        _harness.register(ask_agent)
        _harness.mcp_manager = mcp_manager
        _harness.skill_manager = skill_manager
        _harness.memory_manager = memory_manager

    return _harness


def get_mcp_manager():
    """Get the McpManager from harness, or None."""
    h = get_harness()
    return h.mcp_manager


def get_skill_manager():
    """Get the SkillManager from harness, or None."""
    h = get_harness()
    return h.skill_manager


def get_memory_manager():
    """Get the MemoryManager from harness, or None（§4.4）."""
    return get_harness().memory_manager


async def start_harness() -> dict[str, Any]:
    """Start the harness. Returns health status dict.

    Issue #7: Fails fast if MySQL or ChromaDB is unavailable.
    """
    cfg = None
    from omnibox_agent.core.config import get_config
    cfg = get_config()

    errors = []

    try:
        from omnibox_agent.core.database import get_engine
        engine = get_engine()
        from sqlalchemy import text
        with engine.connect() as conn:
            conn.execute(text("SELECT 1"))
        log.info("MySQL connection verified")
    except Exception as e:
        msg = f"MySQL connection failed: {e}"
        log.error(msg)
        errors.append(msg)

    try:
        from omnibox_agent.services.chroma_store import (
            active_collection_name,
            ensure_collection_dimension,
            resolve_collection,
        )
        coll = resolve_collection()
        ensure_collection_dimension(None, cfg.embedding.dimension or None)
        count = coll.count()
        log.info(
            "ChromaDB collection '%s' ready, count=%s (VECTOR_COLLECTION=%s)",
            coll.name, count, active_collection_name(),
        )
        if count == 0:
            log.warning(
                "ChromaDB collection '%s' is EMPTY — 向量召回将全部为空。"
                "先跑 scripts/backfill_chunks.py 回灌，或确认上游入库是否真的收到了正文"
                "（只写标题的笔记按规范不产 chunk）。",
                coll.name,
            )
            if getattr(cfg.chunking, "auto_backfill_on_empty", False):
                import asyncio as _asyncio

                from omnibox_agent.services.index_maintenance import (
                    backfill_missing_notes,
                )

                _asyncio.create_task(
                    backfill_missing_notes(
                        limit=int(getattr(cfg.chunking, "auto_backfill_limit", 200) or 0)
                    )
                )
                log.warning("empty collection → auto backfill scheduled (CHUNKING_AUTO_BACKFILL=on)")
    except Exception as e:
        msg = f"ChromaDB init failed: {e}"
        log.error(msg)
        errors.append(msg)

    if errors:
        return {"ok": False, "errors": errors}

    harness = get_harness()
    try:
        await harness.start()
        log.info("AgentHarness started with %d agents", len(harness.agents))
        start_trace_flush()
        start_trace_cleanup()
        return {"ok": True, "agents": len(harness.agents)}
    except Exception as e:
        log.exception("AgentHarness start failed")
        return {"ok": False, "errors": [str(e)]}


async def stop_harness() -> None:
    """Stop harness gracefully."""
    global _harness
    stop_trace_cleanup()
    stop_trace_flush()
    if _harness is None:
        return
    try:
        await _harness.stop()
        log.info("AgentHarness stopped")
    except Exception as e:
        log.warning("Harness stop error: %s", e)
    _harness = None
