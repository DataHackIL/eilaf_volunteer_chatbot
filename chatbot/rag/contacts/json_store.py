"""``contacts.json`` as a :class:`ContactStore`, re-read whenever the file changes.

Reviewers fix names in the dataset; the fix has to reach the next answer without a
restart. So every lookup stats the file (cheap) and reloads it when its mtime
changed. A reload that fails to parse keeps the previous dataset serving and logs a
warning: a half-saved edit must never take the contacts away.
"""

from __future__ import annotations

import json
import logging
import os
import threading
from collections.abc import Iterable
from pathlib import Path

from chatbot.rag.contacts import phone
from chatbot.rag.contacts.base import ContactChannel, ContactEntity, ContactStore

log = logging.getLogger(__name__)


class JsonContactStore(ContactStore):
    def __init__(self, path: str | Path):
        self.path = Path(path)
        self._lock = threading.Lock()
        self._mtime: float | None = None
        self._entities: list[ContactEntity] = []
        self._by_canonical: dict[str, list[tuple[ContactEntity, ContactChannel]]] = {}
        self._short: dict[str, ContactEntity] = {}
        self._refresh()

    # -- loading ---------------------------------------------------------------
    def _refresh(self) -> None:
        try:
            mtime = os.stat(self.path).st_mtime
        except OSError:
            return  # file gone: keep what we have
        if mtime == self._mtime:
            return
        with self._lock:
            if mtime == self._mtime:
                return
            try:
                raw = json.loads(self.path.read_text(encoding="utf-8"))
                rows = raw["entities"] if isinstance(raw, dict) else raw
                entities = [ContactEntity.from_dict(r) for r in rows]
            except (OSError, ValueError, KeyError, TypeError) as exc:
                log.warning("contacts: could not reload %s (%s); keeping the previous version", self.path, exc)
                self._mtime = mtime  # don't retry a broken file on every lookup
                return
            by_canonical: dict[str, list[tuple[ContactEntity, ContactChannel]]] = {}
            short: dict[str, ContactEntity] = {}
            for entity in entities:
                for channel in entity.channels:
                    # A switchboard number can belong to several entities (by extension).
                    by_canonical.setdefault(channel.canonical, []).append((entity, channel))
                    if channel.kind != "email" and phone.is_short_code(channel.canonical):
                        short.setdefault(channel.canonical, entity)
            self._entities, self._by_canonical, self._short = entities, by_canonical, short
            self._mtime = mtime
            log.info("contacts: loaded %d entities from %s", len(entities), self.path)

    # -- ContactStore ----------------------------------------------------------
    def entities(self) -> list[ContactEntity]:
        self._refresh()
        return list(self._entities)

    def by_canonical(self, canonical: str) -> ContactChannel | None:
        self._refresh()
        hits = self._by_canonical.get(canonical)
        return hits[0][1] if hits else None

    def lookup(self, texts: Iterable[str], limit: int | None = None) -> list[ContactEntity]:
        self._refresh()
        found: list[ContactEntity] = []
        seen: set[str] = set()
        for text in texts:
            hits: list[tuple[int, ContactEntity]] = []
            for _, start, _, channel in phone.find_channels(text):
                for entity, _ in self._by_canonical.get(channel.canonical, []):
                    hits.append((start, entity))
            for code, entity in self._short.items():
                if phone.mentions_short_code(text, code):
                    hits.append((phone.digits(text).find(code), entity))
            for _, entity in sorted(hits, key=lambda h: h[0]):
                if entity.id not in seen:
                    seen.add(entity.id)
                    found.append(entity)
        return found[:limit] if limit else found
