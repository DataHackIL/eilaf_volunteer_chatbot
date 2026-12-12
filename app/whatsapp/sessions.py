"""Optional on-disk copy of a conversation's working state, so a restart keeps it.

Off by default (``EILAF_PERSIST_SESSIONS=1`` turns it on, and it also needs
``EILAF_USER_SALT``). Sessions otherwise live in process memory and a deploy
empties them, which for a user mid-conversation looks like the bot forgetting
what they just said.

What is stored is the minimum that continues a conversation: the language, the
question being worked on, the last few question/answer pairs, and the sources
behind each answer's button. **Not** the transcript, a report in progress, or the
phone number: the key is the salted hash the returning-user record already uses.
Everything is deleted once it has been idle past ``EILAF_SESSION_TTL``, which is
the same moment the in-memory session would have expired, so persisting adds a
restart's worth of memory and no extra retention.
"""

from __future__ import annotations

import json
import sqlite3
import time
from contextlib import closing
from functools import lru_cache
from pathlib import Path

from app.whatsapp import config

_SCHEMA = """
CREATE TABLE IF NOT EXISTS sessions (
    key      TEXT PRIMARY KEY,
    saved_at REAL NOT NULL,
    payload  TEXT NOT NULL
)
"""


class SessionStore:
    def __init__(self, path: Path | str, ttl: float):
        self.path = Path(path)
        self.ttl = ttl
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with closing(self._connect()) as conn, conn:
            conn.execute(_SCHEMA)

    def _connect(self) -> sqlite3.Connection:
        return sqlite3.connect(self.path, timeout=5.0)

    def save(self, key: str, payload: dict, now: float | None = None) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute(
                "INSERT OR REPLACE INTO sessions (key, saved_at, payload) VALUES (?, ?, ?)",
                (
                    key,
                    time.time() if now is None else now,
                    json.dumps(payload, ensure_ascii=False),
                ),
            )

    def load(self, key: str, now: float | None = None) -> tuple[dict, float] | None:
        """``(payload, seconds idle)`` for a live record; a stale one is deleted."""
        now = time.time() if now is None else now
        with closing(self._connect()) as conn:
            row = conn.execute(
                "SELECT saved_at, payload FROM sessions WHERE key = ?", (key,)
            ).fetchone()
        if row is None:
            return None
        idle = now - row[0]
        if idle >= self.ttl:
            self.delete(key)
            return None
        try:
            return json.loads(row[1]), idle
        except ValueError:
            self.delete(key)
            return None

    def delete(self, key: str) -> None:
        with closing(self._connect()) as conn, conn:
            conn.execute("DELETE FROM sessions WHERE key = ?", (key,))

    def purge(self, now: float | None = None) -> int:
        """Delete every record idle past the TTL; returns how many went."""
        now = time.time() if now is None else now
        with closing(self._connect()) as conn, conn:
            return conn.execute(
                "DELETE FROM sessions WHERE saved_at <= ?", (now - self.ttl,)
            ).rowcount

    def purge_older_than(self, days: int) -> int:
        """Delete records older than ``days`` days (the TTL already bounds them to hours)."""
        return self.purge(time.time() - max(0, days * 86400 - self.ttl))


@lru_cache(maxsize=1)
def get_session_store() -> SessionStore | None:
    """The process-wide store, or None when persistence is off."""
    if not (config.PERSIST_SESSIONS and config.USER_SALT):
        return None
    return SessionStore(config.SESSION_DB, config.SESSION_TTL_SECONDS)
