"""Requests for a person to get back to someone: the "Help from a person" handoff.

A request is written only after the person approves sharing it, and holds what
they chose to give: what they need (optional), how to reach them (required: a
request nobody can answer is a promise we cannot keep), and the conversation so
far, scrubbed as it was recorded. Never the channel's own identifier: on
WhatsApp that is the phone number, and the consent text promises it is not kept
unless typed in.

Two append-only files under ``REPORT_DIR/help/``: the requests, one per line and
never rewritten, and the staff's handling events beside them (status, owner,
note), the latest value per field winning. Both are dated per record, so the
retention purge trims them like the other ``.jsonl`` files.
"""

from __future__ import annotations

import json
import logging
import re
import uuid
from datetime import UTC, datetime
from pathlib import Path

from app.whatsapp import config, retention

logger = logging.getLogger(__name__)

STATUSES = ("new", "contacted", "closed")

_EMAIL = re.compile(r"[^@\s]+@[^@\s]+\.[A-Za-z]{2,}")
_MIN_PHONE_DIGITS = 7
_MAX_CONTACT_CHARS = 200
_MAX_NEED_CHARS = 1000


def looks_like_contact(text: str | None) -> bool:
    """A phone number (7+ digits) or an email address somewhere in ``text``."""
    if not text or len(text) > _MAX_CONTACT_CHARS:
        return False
    return (
        bool(_EMAIL.search(text))
        or sum(ch.isdigit() for ch in text) >= _MIN_PHONE_DIGITS
    )


def _dir() -> Path:
    return Path(config.REPORT_DIR) / "help"


def _requests_file() -> Path:
    return _dir() / "requests.jsonl"


def _events_file() -> Path:
    return _dir() / "events.jsonl"


def _append(path: Path, record: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with retention.JSONL_LOCK, path.open("a", encoding="utf-8") as fh:
        fh.write(json.dumps(record, ensure_ascii=False) + "\n")


def channel_of(wa_id: str) -> str:
    """``web`` / ``twilio`` / … from the conversation key; a bare number is Meta WhatsApp."""
    prefix, sep, _ = wa_id.partition(":")
    return prefix if sep and prefix.isalpha() else "whatsapp"


def save_request(
    *,
    channel: str,
    language: str,
    contact: str,
    need: str | None,
    question: str | None,
    turns: list[dict],
) -> dict:
    """Write one approved request and return it. Raises on a storage failure."""
    record = {
        "id": uuid.uuid4().hex[:10],
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "env": config.ENV,
        "channel": channel,
        "language": language,
        "contact": contact.strip()[:_MAX_CONTACT_CHARS],
        "need": (need or "").strip()[:_MAX_NEED_CHARS] or None,
        "question": question or None,
        "turns": turns,
    }
    _append(_requests_file(), record)
    # The id only: the contact stays out of the service log.
    logger.warning(
        "help request %s waiting for a person (%s, %s)", record["id"], channel, language
    )
    return record


def add_event(record: dict) -> None:
    _append(
        _events_file(),
        {"at": datetime.now(UTC).isoformat(timespec="seconds"), **record},
    )


def _read_lines(path: Path) -> list[dict]:
    out = []
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            try:
                item = json.loads(line)
            except ValueError:
                continue  # a torn line must not take the list down
            if isinstance(item, dict) and item.get("id"):
                out.append(item)
    return out


def read_requests(limit: int = 500) -> list[dict]:
    """Newest first, each with its handling folded in (``status`` defaults to new)."""
    state: dict[str, dict] = {}
    for ev in _read_lines(_events_file()):
        cur = state.setdefault(ev["id"], {})
        cur.update(
            {
                k: v
                for k, v in ev.items()
                if k in ("status", "owner", "note") and v is not None
            }
        )
        cur["updated_at"] = ev.get("at")
        if ev.get("by"):
            cur["updated_by"] = ev["by"]
    requests = _read_lines(_requests_file())
    for req in requests:
        req.update({"status": "new", **state.get(req["id"], {})})
    return requests[::-1][:limit]


def open_count() -> int:
    return sum(1 for r in read_requests(10_000) if r.get("status") != "closed")
