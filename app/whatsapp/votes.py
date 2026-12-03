"""The user's own verdict on an answer: one tap, "helped me" or "didn't".

The cheapest quality signal there is, from the people the bot is for. A vote stores
no text of what the person wrote or was told: which passages the answer rested on,
how close the best one was, how many invented figures were removed, the build and the
language. Only under ``EILAF_ENV=dev`` (where conversations are kept for practice
anyway) is the question stored too, which is what lets a helped answer join the
evaluation set (``scripts/eval_retrieval.py --from-votes``). Like every file under
``feedback/``, the retention window applies.
"""

from __future__ import annotations

import json
import logging
from datetime import UTC, datetime
from pathlib import Path

from app.whatsapp import build, config, retention

logger = logging.getLogger("whatsapp.votes")


def path() -> Path:
    return Path(config.REPORT_DIR) / "feedback" / "votes.jsonl"


def record(helpful: bool, meta: dict) -> None:
    """Append one vote; a failure is logged, never raised (a vote is not worth an error)."""
    row = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "helpful": helpful,
        "build": build.label(),
        "lang": meta.get("lang"),
        "sources": meta.get("sources", []),
        "best_similarity": meta.get("best_similarity"),
        "ungrounded": meta.get("ungrounded", 0),
    }
    if config.IS_DEV and meta.get("question"):
        row["question"] = meta["question"]
    try:
        target = path()
        target.parent.mkdir(parents=True, exist_ok=True)
        with retention.JSONL_LOCK, target.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
    except OSError:
        logger.warning("could not store a vote", exc_info=True)
