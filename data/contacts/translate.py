"""One standard name per entity in he/ar/en, with where each came from.

For each language, the first that applies wins (``name_src``):

1. ``corpus``: the corpus itself names it in that language (an Arabic gov.il page
   listing the same numbers as the Hebrew one).
2. ``glossary``: the Arabic dialect glossary maps an Arabic term to exactly this
   Hebrew name.
3. ``llm``: the model's official or descriptive translation, confident enough.
   (``pending`` until the model has answered: retried on the next run.)
4. ``hebrew_kept``: no direct translation (an acronym or brand such as ער"ן), a
   mere transliteration, or low confidence: the Hebrew name is used as is. A
   half-translated or sound-spelled name is the failure this dataset exists to
   stop, and the Hebrew one is at least what the user will see on signs and sites.

``manual`` (a reviewer's edit) is never overwritten; see ``merge.preserve``.
"""

from __future__ import annotations

import csv
import hashlib
import json
import re
from collections.abc import Callable
from pathlib import Path

from data.contacts.base import NameTranslator, TranslatedEntity

MIN_CONFIDENCE = 0.6
# A Hebrew acronym: letters with a gershayim (or a typed quote) before the last one.
_ACRONYM = re.compile(r"[\u05d0-\u05ea]+[\"״][\u05d0-\u05ea]")
_HEBREW = re.compile(r"[\u0590-\u05ff]")


def transliterates_acronym(he: str, ar: str) -> bool:
    """The Hebrew name has an acronym (ער"ן, אל"י) and the Arabic one has no Hebrew
    left in it: the acronym was spelled out in Arabic letters, which the user can't
    match to anything. Such a name is kept in Hebrew instead."""
    return bool(_ACRONYM.search(he)) and not _HEBREW.search(ar)
_ACCEPT = ("official", "descriptive")
_BATCH = 25


def reverse_glossary(path: Path) -> dict[str, str]:
    """``{hebrew term: arabic}`` from rows whose replacement is Hebrew."""
    out: dict[str, str] = {}
    if not path.is_file():
        return out
    with path.open(encoding="utf-8-sig", newline="") as f:
        for row in csv.DictReader(f):
            ar, he = (row.get("arabic") or "").strip(), (row.get("replacement") or "").strip()
            if ar and he and any("֐" <= ch <= "׿" for ch in he):
                out.setdefault(he, ar)
    return out


def _payload(e: dict) -> dict:
    return {
        "id": e["id"],
        "kind": e["kind"],
        "known_names": {k: v for k, v in e["names"].items() if e["name_src"].get(k) in ("corpus", "manual")},
        "parent_org": e.get("parent_org") or "",
        "notes": e.get("notes") or {},
    }


def _hash(item: dict) -> str:
    return hashlib.sha256(json.dumps(item, ensure_ascii=False, sort_keys=True).encode()).hexdigest()[:16]


def _fixed(e: dict, lang: str) -> bool:
    return e["name_src"].get(lang) in ("corpus", "manual") and bool(e["names"].get(lang))


def resolve(
    entities: list[dict],
    translator: NameTranslator | None,
    glossary: dict[str, str],
    cache: dict,
    save: Callable[[], None] = lambda: None,
) -> dict[str, int]:
    """Fill names/notes for every entity in place. Returns counts of name sources.

    ``cache`` maps a hash of what was asked to the model's answer, so a re-run only
    asks about entities whose known names or notes changed.
    """
    todo, results = [], {}
    for e in entities:
        item = _payload(e)
        h = _hash(item)
        if h in cache:
            results[e["id"]] = TranslatedEntity.model_validate(cache[h])
        elif translator is not None:
            todo.append((h, item))
    for i in range(0, len(todo), _BATCH):
        batch = todo[i : i + _BATCH]
        got = translator.translate([item for _, item in batch])
        for h, item in batch:
            if item["id"] in got:
                cache[h] = got[item["id"]].model_dump()
                results[item["id"]] = got[item["id"]]
        save()
        print(f"  translate: {min(i + _BATCH, len(todo))}/{len(todo)} names asked", flush=True)

    for e in entities:
        t = results.get(e["id"])
        e.setdefault("confidence", {})
        for lang in ("he", "ar", "en"):
            if _fixed(e, lang):
                continue
            he = e["names"].get("he", "")
            if lang == "ar" and he in glossary:
                e["names"]["ar"], e["name_src"]["ar"], e["confidence"]["ar"] = glossary[he], "glossary", 1.0
                continue
            if t is None:
                # Never asked, or the reply was lost: not a verdict. Left for the next
                # run; meanwhile the bot falls back to the Hebrew name.
                e["name_src"][lang], e["confidence"][lang] = "pending", 0.0
                if lang == "he":
                    e["names"].setdefault("he", next(iter(e["names"].values()), ""))
                else:
                    e["names"].pop(lang, None)
                continue
            out = getattr(t, lang)
            usable = out and out.status in _ACCEPT and out.name.strip() and out.confidence >= MIN_CONFIDENCE
            if usable and lang == "ar" and (transliterates_acronym(he, out.name) or _HEBREW.search(out.name)):
                # A transliterated acronym, or a name left half in Hebrew: both are
                # the partial translations this dataset exists to stop.
                usable = False
            if usable:
                e["names"][lang], e["name_src"][lang], e["confidence"][lang] = out.name.strip(), "llm", out.confidence
            elif lang == "he":
                # No Hebrew mention and no usable Hebrew name: keep the model's best
                # guess (flagged), or the source-language name.
                guess = out.name.strip() if out and out.name.strip() else next(iter(e["names"].values()), "")
                e["names"]["he"], e["name_src"]["he"] = guess, "llm"
                e["confidence"]["he"] = out.confidence if out else 0.0
            elif he:
                e["names"][lang], e["name_src"][lang] = he, "hebrew_kept"
                e["confidence"][lang] = out.confidence if out else 0.0
        if t:
            for lang in ("he", "ar", "en"):
                note = getattr(t, f"notes_{lang}").strip()
                if note and not (lang in e.get("notes", {}) and e["name_src"].get(lang) == "corpus"):
                    e.setdefault("notes", {})[lang] = note

    counts: dict[str, int] = {}
    for e in entities:
        for lang in ("he", "ar", "en"):
            key = f"{lang}:{e['name_src'].get(lang, 'missing')}"
            counts[key] = counts.get(key, 0) + 1
    return counts
