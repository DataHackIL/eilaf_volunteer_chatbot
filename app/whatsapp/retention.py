"""Deleting what the server keeps, once it is older than ``EILAF_RETENTION_DAYS``.

What is kept, and for what: conversations (``chats/``, saved for practice under
``EILAF_ENV=dev``), reports users asked to keep (``reports/``), the service's own
log (``logs/``), and what testers save from the browser chat (``feedback/``:
ratings and, unless exempted, test cases). Everything is deleted at most
``RETENTION_DAYS`` days after it was created, counted from the day in its path
(``<kind>/YYYY/MM/DD/…``) or, for a file without one, its last modification.

Append-only files (``feedback.jsonl``, ``cases.jsonl``) hold one record per line,
so they are trimmed record by record on each record's own ``at`` timestamp rather
than deleted whole. A line that cannot be read as a dated record is kept: this
deletes on evidence of age, never on a guess.

This covers the local directory. An S3 store is pruned by a bucket lifecycle rule
(``scripts/s3_retention.sh``): the instance role can write to the bucket but, by
design, cannot delete from it, so the server could not do this there if it tried.
"""

from __future__ import annotations

import json
import logging
import os
import re
import tempfile
import threading
from dataclasses import dataclass, field
from datetime import UTC, datetime, timedelta
from pathlib import Path

logger = logging.getLogger("retention")

_DATED_PATH = re.compile(r"(?:^|/)(\d{4})/(\d{2})/(\d{2})/")
# Held by every writer of the feedback .jsonl files (the web channel appends under it)
# and by the trim below. Without it a record appended between the trim's read and its
# replace is silently lost.
JSONL_LOCK = threading.Lock()
_JSONL_DIR = "feedback"
_CASES_FILE = "cases.jsonl"


@dataclass
class PurgeResult:
    files: list[str] = field(default_factory=list)
    records: int = 0  # lines trimmed out of .jsonl files

    def __bool__(self) -> bool:
        return bool(self.files or self.records)


def _created(path: Path, rel: str) -> datetime:
    """The day this file was created: from its dated path, else its mtime."""
    match = _DATED_PATH.search(rel)
    if match:
        try:
            return datetime(*(int(g) for g in match.groups()), tzinfo=UTC)
        except ValueError:
            pass
    return datetime.fromtimestamp(path.stat().st_mtime, tz=UTC)


def _trim_jsonl(path: Path, cutoff: datetime) -> int:
    """Drop the records older than ``cutoff``; returns how many went."""
    with JSONL_LOCK:
        return _trim_jsonl_locked(path, cutoff)


def _trim_jsonl_locked(path: Path, cutoff: datetime) -> int:
    kept, dropped = [], 0
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        try:
            at = datetime.fromisoformat(json.loads(line)["at"])
            if at.tzinfo is None:
                at = at.replace(tzinfo=UTC)
        except (ValueError, KeyError, TypeError):
            kept.append(line)  # not a dated record: not ours to judge
            continue
        if at < cutoff:
            dropped += 1
        else:
            kept.append(line)
    if not dropped:
        return 0
    if kept:
        fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".trim-")
        try:
            with os.fdopen(fd, "w", encoding="utf-8") as fh:
                fh.write("\n".join(kept) + "\n")
            os.replace(tmp, path)
        except BaseException:
            Path(tmp).unlink(missing_ok=True)
            raise
    else:
        path.unlink()
    return dropped


def purge_directory(
    root: Path | str,
    days: int,
    now: datetime | None = None,
    keep_cases: bool = False,
) -> PurgeResult:
    """Delete everything under ``root`` older than ``days`` days. Safe on a missing dir."""
    result = PurgeResult()
    root = Path(root)
    if days <= 0 or not root.is_dir():
        return result
    now = now or datetime.now(UTC)
    cutoff = now - timedelta(days=days)
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.name.startswith(".trim-"):
            continue
        rel = path.relative_to(root).as_posix()
        try:
            if path.suffix == ".jsonl":
                # One record per line, each dated: trimmed record by record wherever the file
                # is (feedback/, and grounding.jsonl at the top), since a file that is still
                # being appended to never gets old enough to delete whole.
                if (
                    keep_cases
                    and rel.startswith(_JSONL_DIR + "/")
                    and path.name in (_CASES_FILE, "case_events.jsonl")
                ):
                    continue
                result.records += _trim_jsonl(path, cutoff)
            elif _created(path, rel) < cutoff:
                path.unlink()
                result.files.append(rel)
        except OSError:
            logger.warning("retention: could not process %s", rel, exc_info=True)
    # Date folders left empty by the deletions.
    for directory in sorted((p for p in root.rglob("*") if p.is_dir()), reverse=True):
        try:
            directory.rmdir()
        except OSError:
            pass  # not empty
    return result


def run_once() -> PurgeResult:
    """One purge of every place the server keeps data, per the current config."""
    from app.whatsapp import config
    from app.whatsapp.sessions import get_session_store
    from app.whatsapp.users import get_user_store

    days = config.RETENTION_DAYS
    result = purge_directory(
        config.REPORT_DIR, days, keep_cases=config.RETENTION_KEEP_CASES
    )
    for store in (get_user_store(), get_session_store()):
        if store is not None and days > 0 and hasattr(store, "purge_older_than"):
            try:
                store.purge_older_than(days)
            except Exception:  # noqa: BLE001
                logger.warning("retention: store purge failed", exc_info=True)
    if result:
        logger.info(
            "retention (%d days): deleted %d files, trimmed %d records",
            days,
            len(result.files),
            result.records,
        )
    return result


def start_background(interval_seconds: float = 24 * 3600) -> threading.Event | None:
    """Purge now and then once a day, on a daemon thread. Returns its stop event."""
    from app.whatsapp import config

    if config.RETENTION_DAYS <= 0:
        return None
    stop = threading.Event()

    def loop() -> None:
        while not stop.is_set():
            try:
                run_once()
            except Exception:  # noqa: BLE001 — a failed purge is retried tomorrow
                logger.warning("retention: purge failed", exc_info=True)
            stop.wait(interval_seconds)

    threading.Thread(target=loop, name="retention", daemon=True).start()
    return stop
