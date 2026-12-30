"""What each answer cost and whether it worked, kept without any text of the exchange.

One line per answer in ``<REPORT_DIR>/feedback/usage.jsonl``: when, language, how long
retrieval and generation took, tokens, and whether it failed or found nothing. No
question, no answer, no id. It is the data for the tester stats page, a daily spend
cap, and the alert that fires when answers keep failing; it is trimmed by the same
retention window as everything else (each line has an ``at``).
"""

from __future__ import annotations

import json
import logging
import threading
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

from app.whatsapp import config, retention

logger = logging.getLogger("stats")

_lock = retention.JSONL_LOCK  # the retention trim rewrites this file too
_FAILURES_BEFORE_ALERT = 5
_ALERT_EVERY_SECONDS = 3600.0
_state = {"consecutive": 0, "alerted_at": None, "day": "", "tokens": None}


def _file() -> Path:
    return Path(config.REPORT_DIR) / "feedback" / "usage.jsonl"


def _today() -> str:
    return datetime.now(UTC).date().isoformat()


def _read(since: datetime | None = None) -> list[dict]:
    path = _file()
    if not path.is_file():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
            at = datetime.fromisoformat(row["at"])
            if at.tzinfo is None:
                at = at.replace(tzinfo=UTC)
        except (
            ValueError,
            KeyError,
            TypeError,
        ):  # a torn or foreign line is skipped, never fatal:
            continue  # this runs on every answer (the daily spend check)
        if since is None or at >= since:
            rows.append(row)
    return rows


def tokens_today() -> int:
    """Tokens spent today (UTC), counted once from the file and then kept in memory."""
    with _lock:
        if _state["day"] != _today() or _state["tokens"] is None:
            start = datetime.now(UTC).replace(hour=0, minute=0, second=0, microsecond=0)
            _state["day"] = _today()
            _state["tokens"] = sum(
                (r.get("in") or 0) + (r.get("out") or 0) for r in _read(start)
            )
        return _state["tokens"]


def over_daily_limit() -> bool:
    return config.DAILY_TOKEN_LIMIT > 0 and tokens_today() >= config.DAILY_TOKEN_LIMIT


def record(
    *,
    language: str,
    retrieve_ms: int,
    generate_ms: int,
    error: str | None,
    empty: bool,
    usage: dict | None,
    limited: bool = False,
    unverified: bool = False,
) -> None:
    """Append one answer's numbers; never raises."""
    tokens_in = (usage or {}).get("input_tokens")
    tokens_out = (usage or {}).get("output_tokens")
    row = {
        "at": datetime.now(UTC).isoformat(timespec="seconds"),
        "lang": language,
        "retrieve_ms": retrieve_ms,
        "generate_ms": generate_ms,
        "in": tokens_in,
        "out": tokens_out,
        "error": (error or "").split(":")[0] or None,
        "empty": empty,
        "limited": limited,
        "unverified": unverified,
    }
    try:
        path = _file()
        path.parent.mkdir(parents=True, exist_ok=True)
        with _lock, path.open("a", encoding="utf-8") as fh:
            fh.write(json.dumps(row, ensure_ascii=False) + "\n")
            if _state["tokens"] is not None and _state["day"] == _today():
                _state["tokens"] += (tokens_in or 0) + (tokens_out or 0)
    except OSError:
        logger.warning("could not write usage record", exc_info=True)
    _watch_failures(bool(error))


def _watch_failures(failed: bool) -> None:
    """After several failed answers in a row, tell the owner (at most once an hour)."""
    with _lock:
        _state["consecutive"] = _state["consecutive"] + 1 if failed else 0
        due = _state["consecutive"] >= _FAILURES_BEFORE_ALERT and (
            _state["alerted_at"] is None
            or time.monotonic() - _state["alerted_at"] >= _ALERT_EVERY_SECONDS
        )
        if due:
            _state["alerted_at"] = time.monotonic()
            count = _state["consecutive"]
    if due:
        logger.error(
            "%d answers in a row failed — the model or its key may be down", count
        )
        _send_alert(f"Eilaf chatbot: {count} answers in a row failed to generate.")


def _send_alert(text: str) -> None:
    """POST ``{"text": …}`` (the shape Slack and Teams incoming webhooks accept)."""
    if not config.ALERT_WEBHOOK:
        return

    def post() -> None:
        try:
            import httpx

            httpx.post(config.ALERT_WEBHOOK, json={"text": text}, timeout=10.0)
        except Exception:  # noqa: BLE001 — an alert that fails must not become a second failure
            logger.warning("alert webhook failed", exc_info=True)

    threading.Thread(target=post, daemon=True).start()


def summary(days: int = 7) -> dict:
    """Numbers for the stats page: per-day answers, failures, tokens and latency."""
    since = datetime.now(UTC).replace(
        hour=0, minute=0, second=0, microsecond=0
    ) - timedelta(days=days - 1)
    per_day: dict[str, dict] = {}
    for row in _read(since):
        d = per_day.setdefault(
            row["at"][:10],
            {
                "answers": 0,
                "errors": 0,
                "empty": 0,
                "unverified": 0,
                "limited": 0,
                "tokens_in": 0,
                "tokens_out": 0,
                "ms": [],
            },
        )
        d["answers"] += 1
        d["errors"] += bool(row.get("error"))
        d["empty"] += bool(row.get("empty"))
        d["unverified"] += bool(row.get("unverified"))
        d["limited"] += bool(row.get("limited"))
        d["tokens_in"] += row.get("in") or 0
        d["tokens_out"] += row.get("out") or 0
        d["ms"].append((row.get("retrieve_ms") or 0) + (row.get("generate_ms") or 0))
    out = []
    for day in sorted(per_day):
        d = per_day[day]
        ms = sorted(d.pop("ms"))
        d["day"] = day
        d["median_ms"] = ms[len(ms) // 2] if ms else None
        d["p95_ms"] = ms[min(len(ms) - 1, int(len(ms) * 0.95))] if ms else None
        cost = (
            d["tokens_in"] * config.PRICE_IN_PER_MTOK
            + d["tokens_out"] * config.PRICE_OUT_PER_MTOK
        ) / 1_000_000
        d["cost"] = (
            round(cost, 4)
            if (config.PRICE_IN_PER_MTOK or config.PRICE_OUT_PER_MTOK)
            else None
        )
        out.append(d)
    return {
        "days": out,
        "daily_token_limit": config.DAILY_TOKEN_LIMIT or None,
        "tokens_today": tokens_today(),
    }
