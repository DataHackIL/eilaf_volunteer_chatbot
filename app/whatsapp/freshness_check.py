"""The weekly look at how current the corpus is, from inside the running server.

Logs what needs a review and posts a short summary to ``EILAF_ALERT_WEBHOOK`` (the same
channel as the failure alert), so a stale or expiring file is noticed without anyone
having to run a script. Nothing here changes what the bot answers: that is decided per
passage, per answer (conversation.py).
"""

from __future__ import annotations

import logging
import threading
from datetime import date

from app.whatsapp import config, stats
from chatbot.rag.documents import freshness
from chatbot.rag.pipeline.pipeline import DEFAULT_STATIC_DIR

logger = logging.getLogger("whatsapp.freshness")


def summarize(a: freshness.Audit) -> str | None:
    """A short alert text, or None when everything is current."""
    if not a.needs_attention:
        return None
    parts = []
    for kind, label in (
        ("expired", "expired"),
        ("stale", f"not confirmed for {a.stale_days}+ days"),
        ("undated", "undated"),
    ):
        rows = a.by(kind)
        if rows:
            parts.append(
                f"{len(rows)} {label}: "
                + ", ".join(f.name for f in rows[:5])
                + (" ..." if len(rows) > 5 else "")
            )
    soon = a.expiring()
    if soon:
        parts.append(
            f"{len(soon)} expiring within 30 days: "
            + ", ".join(f"{f.name} ({f.valid_until})" for f in soon[:5])
        )
    return "Eilaf corpus review needed - " + "; ".join(parts)


def run_once(static_dir=None, today: date | None = None) -> str | None:
    result = freshness.audit(static_dir or DEFAULT_STATIC_DIR, today, config.STALE_DAYS)
    text = summarize(result)
    if text:
        logger.warning(text)
        stats._send_alert(text)
    else:
        logger.info("corpus freshness: %d files, all current", len(result.files))
    return text


def start_background() -> threading.Event | None:
    """Check at boot and then every ``EILAF_FRESHNESS_CHECK_DAYS`` days."""
    if config.FRESHNESS_CHECK_DAYS <= 0:
        return None
    stop = threading.Event()

    def loop() -> None:
        while not stop.is_set():
            try:
                run_once()
            except Exception:  # noqa: BLE001 - a failed check is retried next time
                logger.warning("freshness check failed", exc_info=True)
            stop.wait(config.FRESHNESS_CHECK_DAYS * 24 * 3600)

    threading.Thread(target=loop, name="freshness", daemon=True).start()
    return stop
