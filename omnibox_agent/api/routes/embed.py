"""/v1/embed/* endpoints — vector management.

v4.1: only /status (coverage check) and /delete are kept. Single-item ingest and
backfill now live under /v1/ingest (multi-modal pipeline: image parse + async
video enrichment).
"""

import logging

from fastapi import APIRouter
from fastapi.responses import JSONResponse

from omnibox_agent.models.ask import (
    EmbedStatusResponse,
    EmbedDeleteRequest,
)
from omnibox_agent.services.vector_sync import (
    get_sync_status,
    delete_vectors_for_content_ids,
)

log = logging.getLogger(__name__)

router = APIRouter(prefix="/v1/embed", tags=["embed"])


@router.get("/status", response_model=EmbedStatusResponse)
async def embed_status(user_id: str):
    """Get vector embedding coverage status for a user."""
    try:
        stats = get_sync_status(user_id)
        return EmbedStatusResponse(
            ok=True,
            total_collections=stats["total"],
            synced_count=stats["synced"],
            missing_count=stats["missing"],
            stale_count=stats["stale"],
        )
    except Exception as e:
        log.exception("Embed status failed for user %s", user_id)
        return EmbedStatusResponse(ok=False)


@router.post("/delete", response_model=dict)
async def embed_delete(request: EmbedDeleteRequest):
    try:
        deleted = delete_vectors_for_content_ids(
            request.content_ids,
            user_id=request.user_id,
        )
        return {"ok": True, "deleted": deleted}
    except Exception as e:
        log.exception("Embed delete failed")
        return JSONResponse(
            status_code=503,
            content={"ok": False, "reason": str(e)},
        )
