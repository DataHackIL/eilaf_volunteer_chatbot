"""From raw model output to dataset entities: ground, normalise, merge, id.

* **Grounding.** A channel survives only if its normalised value is written in the
  node it came from; hours survive only if their times are. The model can drop a
  contact, never invent one.
* **Merging.** Mentions that share a phone number or email are the same entity
  (union-find), which joins a Hebrew page and its Arabic twin: their numbers match.
  Exact same name + kind also merges, for an entity whose lines differ by page.
* **Ids.** ``c-<canonical>`` of the main channel, reusing an existing entity's id
  whenever they share a channel, so reviewed rows keep their id across runs.
"""

from __future__ import annotations

import re
from collections import Counter
from dataclasses import dataclass, field

from chatbot.rag.contacts import phone
from data.contacts.base import CandidateNode, ExtractedEntity

_TIME = re.compile(r"^(\d{1,2}):(\d{2})$")
_KIND_ORDER = {"phone": 0, "whatsapp": 1, "sms": 2, "email": 3, "url": 4, "fax": 5}


@dataclass
class Mention:
    node: CandidateNode
    entity: ExtractedEntity
    channels: list[dict]  # normalised, grounded


@dataclass
class MergeReport:
    dropped_channels: list[tuple[str, str, str]] = field(default_factory=list)  # (key, kind, value)
    dropped_entities: int = 0
    dropped_hours: int = 0


def _norm_time(t: str) -> str | None:
    m = _TIME.match((t or "").strip())
    if not m or int(m.group(1)) > 24 or int(m.group(2)) > 59:
        return None
    return f"{int(m.group(1)):02d}:{m.group(2)}"


def _time_in_text(t: str, text: str) -> bool:
    h, m = t.split(":")
    return bool(re.search(rf"(?<!\d)0?{int(h)}:{m}(?!\d)", phone.digits(text)))


def _grounded_hours(hours, text: str) -> dict | None:
    if hours is None:
        return None
    if hours.always:
        if re.search(r"24\s*/\s*7|24 שעות|24 ساعة|على مدار الساعة|מסביב לשעון|around the clock|24 hours", text):
            return {"always": True, "ranges": []}
        return None
    ranges = []
    for r in hours.ranges:
        o, c = _norm_time(r.open), _norm_time(r.close)
        if not o or not c or not _time_in_text(o, text) or not _time_in_text(c, text):
            return None  # one invented time and the whole schedule is suspect
        ranges.append({"days": list(r.days), "open": o, "close": c})
    return {"always": False, "ranges": ranges} if ranges else None


def ground(node: CandidateNode, entities: list[ExtractedEntity], report: MergeReport) -> list[Mention]:
    # The headings belong to the passage: the bot retrieves them with its text.
    evidence = f"{node.breadcrumb}\n{node.text}"
    mentions = []
    for entity in entities:
        channels: dict[tuple[str, str, str], dict] = {}
        for ch in entity.channels:
            found = [phone.normalise(ch.value, ch.kind, allow_short=True)]
            if found[0] is None:
                # "04-853-3044 / 04-851-4038": several numbers in one value.
                found = [phone.normalise(raw, ch.kind) for raw, *_ in phone.find_channels(ch.value)] or [None]
            for channel in found:
                if channel is None or not phone.appears_in(channel, evidence):
                    report.dropped_channels.append((node.key, ch.kind, ch.value))
                    continue
                _add(channels, channel, ch, evidence, report)
        if not channels or not entity.name.strip():
            report.dropped_entities += 1
            continue
        mentions.append(Mention(node, entity, list(channels.values())))
    return mentions


def _add(channels: dict, channel, ch, evidence: str, report: MergeReport) -> None:
    hours = _grounded_hours(ch.hours, evidence)
    if ch.hours and (ch.hours.always or ch.hours.ranges) and hours is None:
        report.dropped_hours += 1
    channels.setdefault(
        (channel.kind, channel.canonical, channel.extension),
        {
            "kind": channel.kind,
            "canonical": channel.canonical,
            "display": channel.display,
            "extension": channel.extension,
            "link": channel.link,
            "hours": hours,
            "languages": sorted(set(ch.languages)),
        },
    )


def _norm_name(name: str) -> str:
    return re.sub(r"[\s\"'״׳\-–—,.()]+", " ", name).strip().lower()


class _UF:
    def __init__(self, n: int):
        self.p = list(range(n))

    def find(self, i: int) -> int:
        while self.p[i] != i:
            self.p[i] = self.p[self.p[i]]
            i = self.p[i]
        return i

    def union(self, a: int, b: int) -> None:
        self.p[self.find(a)] = self.find(b)


def _pick(values: list[str]) -> str:
    """Most frequent form (counted with quotes and spacing normalised, so ער"ן and
    ער״ן are one); among its spellings, the longer (more complete) one."""
    values = [v.strip() for v in values if v and v.strip()]
    if not values:
        return ""
    groups: dict[str, list[str]] = {}
    for v in values:
        groups.setdefault(_norm_name(v), []).append(v)
    best = max(groups.values(), key=lambda g: (len(g), max(len(v) for v in g)))
    return max(best, key=len)


def _channel_sort(c: dict) -> tuple:
    # Short codes and star codes first: they are what an entity is known by ("118").
    rank = 0 if phone.is_short_code(c["canonical"]) else 1 if c["canonical"].startswith("*") else 2
    return (_KIND_ORDER.get(c["kind"], 9), rank, c["canonical"], c.get("extension", ""))


def entity_id(channels: list[dict]) -> str:
    main = min(channels, key=_channel_sort)
    value = re.sub(r"^https?://(www\.)?", "", main["canonical"]).rstrip("/")
    eid = "c-" + re.sub(r"[^\w.-]+", "-", value.replace("*", "star").replace("@", "-at-")).strip("-")
    return eid + (f"-x{main['extension'].replace(', ', '-')}" if main.get("extension") else "")


def merge(mentions: list[Mention], existing_ids: dict[str, str] | None = None) -> list[dict]:
    """Dataset entities (dicts, see ``chatbot.rag.contacts.base``), names unresolved.

    ``existing_ids`` maps a channel canonical to the id an earlier run gave its entity.
    """
    existing_ids = existing_ids or {}
    uf = _UF(len(mentions))
    by_value: dict[str, list[int]] = {}
    by_name: dict[tuple[str, str], int] = {}
    first: dict[int, str] = {}
    for i, m in enumerate(mentions):
        for n, c in enumerate(m.channels):
            if c["kind"] in ("url",):
                continue  # a shared site doesn't make two offices one
            # One switchboard with extensions serves several offices: the extension
            # is part of the identity.
            value = c["canonical"] + (f"#{c['extension']}" if c.get("extension") else "")
            first.setdefault(i, value)
            by_value.setdefault(value, []).append(i)
        key = (_norm_name(m.entity.name), m.entity.kind)
        if key in by_name:
            uf.union(i, by_name[key])
        else:
            by_name[key] = i
    # A shared number joins two mentions only when it is the main (first-listed)
    # number of both. A directory entry that lists a sister line as its second
    # number (ER"N listing *3201, which is another hotline's own number) must not
    # swallow that hotline. Same-name mentions are already joined above.
    for value, idx in by_value.items():
        mains = [i for i in idx if first.get(i) == value]
        for i in mains[1:]:
            uf.union(i, mains[0])

    groups: dict[int, list[Mention]] = {}
    for i, m in enumerate(mentions):
        groups.setdefault(uf.find(i), []).append(m)

    entities = []
    used_ids: set[str] = set()
    for group in groups.values():
        channels: dict[tuple[str, str], dict] = {}
        for m in group:
            for c in m.channels:
                kept = channels.setdefault((c["kind"], c["canonical"], c.get("extension", "")), dict(c))
                if not kept.get("hours") and c.get("hours"):
                    kept["hours"] = c["hours"]
                kept["languages"] = sorted(set(kept.get("languages") or []) | set(c.get("languages") or []))
        chans = sorted(channels.values(), key=_channel_sort)
        by_lang: dict[str, list[Mention]] = {}
        for m in group:
            by_lang.setdefault(m.node.language, []).append(m)
        names = {lang: _pick([m.entity.name for m in ms]) for lang, ms in by_lang.items()}
        notes = {lang: _pick([m.entity.notes for m in ms]) for lang, ms in by_lang.items()}
        eid = next((existing_ids[c["canonical"]] for c in chans if c["canonical"] in existing_ids), None)
        if eid is None or eid in used_ids:
            eid = entity_id(chans)
        base, n = eid, 2
        while eid in used_ids:
            eid, n = f"{base}-{n}", n + 1
        used_ids.add(eid)
        sources, seen = [], set()
        for m in group:
            if m.node.key not in seen:
                seen.add(m.node.key)
                sources.append({"file": m.node.file, "node": m.node.path, "url": m.node.url, "language": m.node.language})
        entities.append(
            {
                "id": eid,
                "kind": Counter(m.entity.kind for m in group).most_common(1)[0][0],
                "names": {k: v for k, v in names.items() if v},
                "name_src": {k: "corpus" for k, v in names.items() if v},
                "confidence": {k: 1.0 for k, v in names.items() if v},
                "notes": {k: v for k, v in notes.items() if v},
                "aliases": {},
                "parent_org": _pick([m.entity.parent_org for m in group]),
                "region": _pick([m.entity.region for m in group]),
                "channels": chans,
                "sources": sources,
                "reviewed": False,
                "review_comments": "",
            }
        )
    entities.sort(key=lambda e: e["id"])
    return entities


def preserve(fresh: list[dict], existing: list[dict]) -> tuple[list[dict], list[str]]:
    """Carry reviewers' work over a re-run. Returns ``(entities, notices)``.

    A reviewed entity is kept as reviewed, gaining only new sources (new channels
    are reported, not merged). For an unreviewed one, manual names, aliases and
    comments are kept. Reviewed entities the new run no longer finds stay.
    """
    old = {e["id"]: e for e in existing}
    out, notices, seen = [], [], set()
    for e in fresh:
        prev = old.get(e["id"])
        seen.add(e["id"])
        if prev is None:
            out.append(e)
            continue
        if prev.get("reviewed"):
            kept = dict(prev)
            have = {(s.get("file"), s.get("node")) for s in prev.get("sources", [])}
            kept["sources"] = prev.get("sources", []) + [
                s for s in e["sources"] if (s["file"], s["node"]) not in have
            ]
            known = {c["canonical"] for c in prev.get("channels", [])}
            new = [c["display"] for c in e["channels"] if c["canonical"] not in known]
            if new:
                notices.append(f"{e['id']} (reviewed): new channels found, not merged: {', '.join(new)}")
            out.append(kept)
            continue
        for lang, src in (prev.get("name_src") or {}).items():
            if src == "manual" and prev["names"].get(lang):
                e["names"][lang] = prev["names"][lang]
                e["name_src"][lang] = "manual"
                e.setdefault("confidence", {})[lang] = 1.0
        e["aliases"] = prev.get("aliases") or {}
        e["review_comments"] = prev.get("review_comments") or ""
        out.append(e)
    for eid, prev in old.items():
        if eid not in seen and prev.get("reviewed"):
            notices.append(f"{eid} (reviewed): no longer found in the corpus; kept")
            out.append(prev)
    out.sort(key=lambda e: e["id"])
    return out, notices
