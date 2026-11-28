"""AgentHarness: lifecycle management, registry.

Manages agent start/stop and provides
a single entry point for routes to access agent instances.
"""

from __future__ import annotations

import asyncio
import logging
from typing import TYPE_CHECKING

from omnibox_agent.agent.loop import shutdown_ask_executor, _get_ask_executor

if TYPE_CHECKING:
    from omnibox_agent.agent.base import Agent, AgentMeta
    from omnibox_agent.core.config import Config

log = logging.getLogger(__name__)


class AgentHarness:
    """Central harness: agent registry, lifecycle, scheduler.

    Usage:
        harness = AgentHarness(config)
        harness.register(ask_agent)
        await harness.start()
        # ... serve requests ...
        await harness.stop()
    """

    def __init__(self, config: Config):
        self.config = config
        self.agents: dict[str, Agent] = {}
        self.mcp_manager: Any = None
        self.skill_manager: Any = None
        self.memory_manager: Any = None
        self._running = False

    @property
    def mcp_registry(self) -> Any:
        """Backward-compatible alias for mcp_manager."""
        return self.mcp_manager

    @mcp_registry.setter
    def mcp_registry(self, value: Any) -> None:
        self.mcp_manager = value

    def register(self, agent: Agent) -> None:
        """Register an agent. Deduplicates by name."""
        name = agent.meta.name
        if name in self.agents:
            log.warning("Agent '%s' already registered, replacing", name)
        self.agents[name] = agent

    def get(self, name: str) -> Agent | None:
        """Get a registered agent by name."""
        return self.agents.get(name)

    async def start(self) -> None:
        """Start all agents.

        Idempotent: if already running, returns immediately.
        On failure, rolls back (shuts down executor).
        """
        if self._running:
            return

        try:
            for name, agent in self.agents.items():
                try:
                    await agent.start()
                except Exception as e:
                    log.exception("Agent '%s' start failed", name)
                    raise

            self._running = True

            if self.mcp_manager and self.config.mcp.enabled:
                try:
                    await self.mcp_manager.startup(self.config.mcp.servers)
                    log.info("MCP manager started with %d servers", len(self.mcp_manager.clients))

                    from omnibox_agent.services.mcp_wrapper import init_mcp_wrapper
                    init_mcp_wrapper(self.mcp_manager)
                except Exception as e:
                    log.warning("MCP manager start failed (non-fatal): %s", e)

            try:
                from omnibox_agent.services.video_worker import get_video_worker
                from omnibox_agent.services.note_loader import load_note_by_id
                worker = get_video_worker()
                worker.set_note_loader(load_note_by_id)
                await worker.start()
            except Exception as e:
                log.warning("Video enrichment worker start failed (non-fatal): %s", e)

            if self.config.chunking.retry_worker_enabled:
                try:
                    from omnibox_agent.services.ingest_retry_worker import (
                        get_ingest_retry_worker,
                    )

                    worker = get_ingest_retry_worker(self.config.chunking)
                    await worker.start()
                except Exception as e:
                    log.warning("Ingest retry worker start failed (non-fatal): %s", e)

            if self.skill_manager and self.config.skills.enabled:
                try:
                    await self.skill_manager.startup()
                    log.info("Skill manager started with %d skills",
                             len(self.skill_manager.list_skills()))
                except Exception as e:
                    log.warning("Skill manager start failed (non-fatal): %s", e)

            if self.memory_manager and (self.config.memory.enabled or self.config.memory.long_term_enabled):
                try:
                    await self.memory_manager.startup()
                    log.info("Memory manager started (cleanup_interval=%sh)",
                             self.config.memory.cleanup_interval_hours)
                except Exception as e:
                    log.warning("Memory manager start failed (non-fatal): %s", e)

            log.info("AgentHarness started with %d agents", len(self.agents))

        except Exception:
            log.exception("Harness start failed, rolling back")
            shutdown_ask_executor()
            raise

    async def stop(self) -> None:
        """Stop agents and executors gracefully."""
        try:
            from omnibox_agent.services.ingest_retry_worker import (
                get_ingest_retry_worker,
            )

            await get_ingest_retry_worker().stop()
        except Exception as e:
            log.warning("Ingest retry worker stop error: %s", e)

        try:
            from omnibox_agent.services.video_worker import get_video_worker
            worker = get_video_worker()
            await worker.stop()
        except Exception as e:
            log.warning("Video enrichment worker stop error: %s", e)

        for name, agent in self.agents.items():
            try:
                await agent.stop()
            except Exception as e:
                log.warning("Agent '%s' stop error: %s", name, e)

        if self.memory_manager:
            try:
                await self.memory_manager.shutdown()
            except Exception as e:
                log.warning("Memory manager stop error: %s", e)

        shutdown_ask_executor()

        self._running = False

        if self.mcp_manager:
            try:
                await self.mcp_manager.shutdown()
            except Exception as e:
                log.warning("MCP manager stop error: %s", e)

        if self.skill_manager:
            try:
                await self.skill_manager.shutdown()
            except Exception as e:
                log.warning("Skill manager stop error: %s", e)

        log.info("AgentHarness stopped")

    async def health_check(self) -> dict:
        """Aggregate health of all agents."""
        agents_status = {}
        all_healthy = True
        for name, agent in self.agents.items():
            try:
                healthy = await agent.health_check()
                agents_status[name] = healthy
                if not healthy:
                    all_healthy = False
            except Exception as e:
                agents_status[name] = False
                all_healthy = False
                log.warning("Health check for '%s' failed: %s", name, e)

        result: dict = {
            "status": "ok",
            "agents": agents_status,
        }

        try:
            from omnibox_agent.core.database import get_engine
            from sqlalchemy import text
            engine = get_engine()
            with engine.connect() as conn:
                conn.execute(text("SELECT 1"))
            result["mysql"] = "connected"
        except Exception as e:
            result["mysql"] = "error"
            log.warning("MySQL health check failed: %s", e)

        try:
            from omnibox_agent.services.chroma_store import (
                active_collection_name,
                resolve_collection,
            )
            result["chroma_collection"] = active_collection_name()
            result["chroma_count"] = resolve_collection().count()
        except Exception as e:
            result["chroma_count"] = "error"
            log.warning("Chroma health check failed: %s", e)

        if self.mcp_manager:
            try:
                result["mcp"] = await self.mcp_manager.health_check()
            except Exception as e:
                result["mcp"] = {"status": "error", "detail": str(e)}
                log.warning("MCP health check failed: %s", e)

        if self.memory_manager and (self.config.memory.enabled or self.config.memory.long_term_enabled):
            try:
                result["memory"] = await self.memory_manager.health_check()
            except Exception as e:
                result["memory"] = {"status": "error", "detail": str(e)}

        return result



_harness: AgentHarness | None = None


def get_harness(config: Config | None = None) -> AgentHarness:
    """Get or create the harness singleton."""
    global _harness
    if _harness is None:
        if config is None:
            from omnibox_agent.core.config import get_config
            config = get_config()
        _harness = AgentHarness(config)
    return _harness
