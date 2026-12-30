"""The review sheet: a CSV that Arabic-speaking reviewers edit in a spreadsheet.

Each header starts with a machine key, then the Arabic and Hebrew label
(``name_ar / الاسم بالعربية / שם בערבית``), so the sheet reads well to a reviewer
and still imports by key, whatever the spreadsheet did to the label text. UTF-8
with a BOM, so Excel shows Hebrew and Arabic correctly.

Importing writes the edited names as ``name_src = manual``. Re-extraction never
overwrites those (``merge.preserve``), and the bot picks the file up without a
restart, so a reviewer's fix reaches the next answer.
"""

from __future__ import annotations

import csv
from pathlib import Path

from chatbot.rag.contacts.render import hours_text
from chatbot.rag.contacts.render import Labels

COLUMNS = [
    ("id", "المعرّف", "מזהה"),
    ("priority", "الأولوية", "עדיפות"),
    ("name_he", "الاسم بالعبرية", "שם בעברית"),
    ("name_ar", "الاسم بالعربية", "שם בערבית"),
    ("name_ar_source", "مصدر الاسم بالعربية", "מקור השם בערבית"),
    ("name_ar_confidence", "درجة الثقة", "ודאות"),
    ("aliases_ar", "تسميات خاطئة رأيتموها (افصلوا بـ ;)", "כינויים שגויים (מופרדים ב-;)"),
    ("notes_ar", "ملاحظات بالعربية", "הערות בערבית"),
    ("name_en", "الاسم بالإنجليزية", "שם באנגלית"),
    ("name_en_source", "مصدر الاسم بالإنجليزية", "מקור השם באנגלית"),
    ("aliases_en", "تسميات خاطئة بالإنجليزية", "כינויים שגויים באנגלית"),
    ("kind", "النوع", "סוג"),
    ("contacts", "تفاصيل الاتصال", "פרטי קשר"),
    ("source_url", "رابط المصدر", "קישור למקור"),
    ("reviewed", "تمت المراجعة (نعم/لا)", "נבדק (כן/לא)"),
    ("comments", "تعليقات المراجِع", "הערות המבקר"),
]
SOURCE_LABELS = {
    "corpus": "corpus / من الموقع الرسمي",
    "glossary": "glossary / من المسرد",
    "llm": "llm / ترجمة آلية - تحتاج مراجعة",
    "hebrew_kept": "hebrew_kept / بقي بالعبرية - لا توجد ترجمة مباشرة",
    "manual": "manual / تمت مراجعته",
    "pending": "pending / لم تتم الترجمة بعد",
}
_YES = {"1", "yes", "y", "true", "x", "כן", "نعم", "v", "✓"}
_HOURS = Labels(kinds={}, days=("Sun", "Mon", "Tue", "Wed", "Thu", "Fri", "Sat"), always="24/7")


def _header(key: str, ar: str, he: str) -> str:
    return f"{key} / {ar} / {he}"


def _priority(e: dict) -> int:
    """Lower = review first: guessed Arabic names, then kept-Hebrew, then the rest."""
    src = e.get("name_src", {}).get("ar")
    conf = e.get("confidence", {}).get("ar", 0.0)
    if e.get("reviewed"):
        return 5
    if src == "llm" and conf < 0.85:
        return 1
    if src == "pending":
        return 3
    if src == "hebrew_kept":
        return 2
    if src == "llm":
        return 3
    return 4


def _contacts_cell(e: dict) -> str:
    parts = []
    for c in e.get("channels", []):
        h = hours_text(c.get("hours"), _HOURS)
        ext = f", ext. {c['extension']}" if c.get("extension") else ""
        parts.append(f"{c['kind']}: {c['display']}{ext}" + (f" ({h})" if h else ""))
    return "\n".join(parts)


def export(entities: list[dict], path: Path) -> int:
    rows = sorted(entities, key=lambda e: (_priority(e), e["id"]))
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8-sig", newline="") as f:
        w = csv.writer(f)
        w.writerow([_header(*c) for c in COLUMNS])
        for e in rows:
            names, src, conf = e.get("names", {}), e.get("name_src", {}), e.get("confidence", {})
            al = e.get("aliases", {})
            w.writerow(
                [
                    e["id"],
                    _priority(e),
                    names.get("he", ""),
                    names.get("ar", ""),
                    SOURCE_LABELS.get(src.get("ar", ""), src.get("ar", "")),
                    f"{conf.get('ar', 0):.2f}" if "ar" in conf else "",
                    "; ".join(al.get("ar", [])),
                    e.get("notes", {}).get("ar", ""),
                    names.get("en", ""),
                    SOURCE_LABELS.get(src.get("en", ""), src.get("en", "")),
                    "; ".join(al.get("en", [])),
                    e.get("kind", ""),
                    _contacts_cell(e),
                    (e.get("sources") or [{}])[0].get("url", ""),
                    "نعم" if e.get("reviewed") else "",
                    e.get("review_comments", ""),
                ]
            )
    return len(rows)


def _split(cell: str) -> list[str]:
    return [a.strip() for a in (cell or "").replace("؛", ";").split(";") if a.strip()]


def apply(entities: list[dict], path: Path) -> list[str]:
    """Write a reviewed sheet back into ``entities`` (in place). Returns what changed."""
    by_id = {e["id"]: e for e in entities}
    changes = []
    with path.open(encoding="utf-8-sig", newline="") as f:
        reader = csv.reader(f)
        header = [h.split(" / ")[0].strip() for h in next(reader)]
        for raw in reader:
            row = dict(zip(header, raw))
            e = by_id.get((row.get("id") or "").strip())
            if e is None:
                continue
            for lang in ("he", "ar", "en"):
                value = (row.get(f"name_{lang}") or "").strip()
                if value and value != e["names"].get(lang):
                    changes.append(f"{e['id']} name_{lang}: {e['names'].get(lang, '')!r} -> {value!r}")
                    e["names"][lang] = value
                    e["name_src"][lang] = "manual"
                    e.setdefault("confidence", {})[lang] = 1.0
            note = (row.get("notes_ar") or "").strip()
            if note and note != e.get("notes", {}).get("ar"):
                e.setdefault("notes", {})["ar"] = note
                changes.append(f"{e['id']} notes_ar updated")
            for lang in ("ar", "en"):
                if f"aliases_{lang}" in row:
                    aliases = _split(row[f"aliases_{lang}"])
                    if aliases != e.get("aliases", {}).get(lang, []):
                        e.setdefault("aliases", {})[lang] = aliases
                        changes.append(f"{e['id']} aliases_{lang}: {aliases}")
            reviewed = (row.get("reviewed") or "").strip().lower() in _YES
            if reviewed != bool(e.get("reviewed")):
                e["reviewed"] = reviewed
                changes.append(f"{e['id']} reviewed={reviewed}")
                if reviewed:
                    # Signing off a row confirms every name in it.
                    for lang in ("he", "ar", "en"):
                        if e["names"].get(lang):
                            e["name_src"][lang] = "manual"
            comment = (row.get("comments") or "").strip()
            if comment != (e.get("review_comments") or ""):
                e["review_comments"] = comment
    return changes
