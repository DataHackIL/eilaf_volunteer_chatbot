"""Operator endpoints, off unless ``EILAF_ADMIN_TOKEN`` is set.

``POST /admin/reload-corpus`` re-reads the corpus without a restart, so a corpus
update (``python -m data.corpus_sync``) goes live in seconds and without dropping
the conversations in flight. Behind Cloudflare Access like every other path.
"""

from __future__ import annotations

import hmac
import logging
import time

from fastapi import APIRouter, Header, HTTPException
from fastapi.concurrency import run_in_threadpool

from app.whatsapp import build, config, pipeline_singleton

logger = logging.getLogger(__name__)
router = APIRouter()


@router.post("/admin/reload-corpus")
async def reload_corpus(x_admin_token: str = Header(default="")) -> dict:
    if not config.ADMIN_TOKEN:
        raise HTTPException(404)  # not advertised when off
    if not hmac.compare_digest(x_admin_token.encode(), config.ADMIN_TOKEN.encode()):
        raise HTTPException(403, "bad token")
    started = time.monotonic()
    before = len(getattr(pipeline_singleton.get_pipeline(), "documents", []) or [])
    try:
        fresh = await run_in_threadpool(pipeline_singleton.reload_pipeline)
    except Exception as exc:  # the old corpus keeps serving
        logger.exception("corpus reload failed")
        raise HTTPException(500, f"reload failed, old corpus kept: {exc}") from exc
    build.register(fresh)
    after = len(fresh.documents)
    logger.info(
        "corpus reloaded: %d -> %d passages in %.1fs",
        before,
        after,
        time.monotonic() - started,
    )
    return {
        "ok": True,
        "passages_before": before,
        "passages_after": after,
        "build": build.label(),
    }
