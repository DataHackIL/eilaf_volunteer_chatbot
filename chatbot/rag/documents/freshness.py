"""How current the corpus is: a date or an expiry for every passage.

Rights change: an amount is raised, a deadline moves, a scheme closes. An answer that
was right a year ago can be wrong today, and nothing in a passage's text says so. This
records, per source file, when a person last confirmed the content and until when it is
valid, so the bot can drop what has expired, tell the reader when what it relied on is
old, and a weekly check can list what needs a review.

Where the dates live, in order of precedence:

* ``freshness.json`` beside the corpus files (one place for every format, docx and pdf
  included)::

      {"default": {"reviewed_at": "2026-10-01"},
       "files": {"benefits.json": {"reviewed_at": "2026-10-20", "source_updated": "2026-01-01",
                                   "valid_until": "2027-01-01", "note": "amounts per 2026"}}}

* the same keys at the root of a ``.json`` section-tree (the scrapers stamp
  ``retrieved_at``).

``reviewed_at`` is when someone checked the content against the live source;
``retrieved_at`` when it was scraped; ``source_updated`` when the source itself last
changed (informational: a source untouched since 2019 and reviewed last week is current);
``valid_until`` a hard expiry. A passage is as current as its ``reviewed_at``; ``retrieved_at`` counts only when
there is no review.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from datetime import date, datetime
from pathlib import Path

MANIFEST = "freshness.json"
KEYS = ("reviewed_at", "retrieved_at", "source_updated", "valid_until")


def parse_date(value) -> date | None:
    """A date from ``YYYY-MM-DD`` (or a full ISO timestamp); None for anything else."""
    if not isinstance(value, str) or not value.strip():
        return None
    try:
        return datetime.fromisoformat(value.strip().replace("Z", "+00:00")).date()
    except ValueError:
        return None


def load_manifest(static_dir: str | Path) -> dict:
    """``{filename: {key: date string}}``, the default folded into each entry. Empty if
    the manifest is missing or unreadable: a broken manifest must not take the corpus down."""
    path = Path(static_dir) / MANIFEST
    try:
        raw = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    if not isinstance(raw, dict):
        return {}
    default = raw.get("default") if isinstance(raw.get("default"), dict) else {}
    files = raw.get("files") if isinstance(raw.get("files"), dict) else {}
    out = {
        name: {**default, **entry}
        for name, entry in files.items()
        if isinstance(entry, dict)
    }
    out["*"] = dict(default)
    return out


def as_of(meta: dict) -> date | None:
    """The date the content was last known current: the review, when there is one.
    A re-scrape (``retrieved_at``) is only the fallback for a file nobody has reviewed:
    fetching a page again does not confirm that what it says is still right."""
    return parse_date(meta.get("reviewed_at")) or parse_date(meta.get("retrieved_at"))


def status(meta: dict, today: date | None = None, stale_days: int = 365) -> str:
    """``expired`` (past ``valid_until``), ``stale`` (not confirmed for ``stale_days``),
    ``undated`` (no date at all) or ``fresh``."""
    today = today or date.today()
    until = parse_date(meta.get("valid_until"))
    if until and until < today:
        return "expired"
    known = as_of(meta)
    if known is None:
        return "undated"
    return "stale" if (today - known).days > stale_days else "fresh"


def apply_manifest(documents: list, static_dir: str | Path) -> None:
    """Stamp each document's ``meta`` from the manifest (which wins over the tree's root)."""
    manifest = load_manifest(static_dir)
    if not manifest:
        return
    default = manifest.get("*", {})
    for doc in documents:
        entry = manifest.get(doc.source, default)
        for key in KEYS:
            if entry.get(key):
                doc.meta[key] = entry[key]


@dataclass
class FileFreshness:
    name: str
    status: str
    as_of: date | None = None
    valid_until: date | None = None
    source_updated: date | None = None
    age_days: int | None = None
    note: str = ""


@dataclass
class Audit:
    files: list[FileFreshness] = field(default_factory=list)
    today: date = field(default_factory=date.today)
    stale_days: int = 365

    def by(self, kind: str) -> list[FileFreshness]:
        return [f for f in self.files if f.status == kind]

    def expiring(self, within_days: int = 30) -> list[FileFreshness]:
        return [
            f
            for f in self.files
            if f.valid_until and 0 <= (f.valid_until - self.today).days <= within_days
        ]

    @property
    def needs_attention(self) -> bool:
        return bool(
            self.by("expired")
            or self.by("stale")
            or self.by("undated")
            or self.expiring()
        )


def audit(
    static_dir: str | Path, today: date | None = None, stale_days: int = 365
) -> Audit:
    """Every corpus file with its freshness. A file with no recorded date is reported as
    undated (with its modification time as a hint, which a copy or a sync resets)."""
    today = today or date.today()
    static_dir = Path(static_dir)
    manifest = load_manifest(static_dir)
    default = manifest.get("*", {})
    result = Audit(today=today, stale_days=stale_days)
    for path in (
        sorted(p for p in static_dir.iterdir() if p.is_file())
        if static_dir.is_dir()
        else []
    ):
        if (
            path.suffix.lower() not in (".json", ".docx", ".pdf", ".txt")
            or path.name == MANIFEST
        ):
            continue
        meta = {}
        if path.suffix.lower() == ".json":
            try:
                root = json.loads(path.read_text(encoding="utf-8"))
            except (OSError, ValueError):
                root = {}
            if isinstance(root, dict):
                meta = {k: root[k] for k in KEYS if root.get(k)}
        meta.update(
            {
                k: v
                for k, v in manifest.get(path.name, default).items()
                if k in KEYS and v
            }
        )
        known = as_of(meta)
        item = FileFreshness(
            name=path.name,
            status=status(meta, today, stale_days),
            as_of=known,
            valid_until=parse_date(meta.get("valid_until")),
            source_updated=parse_date(meta.get("source_updated")),
            age_days=(today - known).days if known else None,
            note=(manifest.get(path.name, {}).get("note") or "")
            if isinstance(manifest.get(path.name, {}).get("note", ""), str)
            else "",
        )
        if item.status == "undated":
            item.note = (
                (item.note + " " if item.note else "")
                + f"(file modified {datetime.fromtimestamp(path.stat().st_mtime):%Y-%m-%d})"
            )
        result.files.append(item)
    return result


def report(a: Audit) -> str:
    """The audit as Markdown: what to review first."""
    lines = [f"## Corpus freshness (as of {a.today}, stale after {a.stale_days} days)"]
    counts = {k: len(a.by(k)) for k in ("expired", "stale", "undated", "fresh")}
    lines.append(
        f"- {len(a.files)} files: " + ", ".join(f"{n} {k}" for k, n in counts.items())
    )
    for kind, title in (
        ("expired", "Expired (no longer answered from)"),
        ("stale", "Not confirmed recently"),
        ("undated", "No date recorded"),
    ):
        rows = a.by(kind)
        if rows:
            lines += ["", f"### {title}"]
            lines += [
                f"- {f.name}"
                + (f": last confirmed {f.as_of} ({f.age_days} days)" if f.as_of else "")
                + (f", valid until {f.valid_until}" if f.valid_until else "")
                + (f" {f.note}" if f.note else "")
                for f in sorted(rows, key=lambda f: -(f.age_days or 10**6))
            ]
    soon = a.expiring()
    if soon:
        lines += ["", "### Expiring within 30 days"] + [
            f"- {f.name}: {f.valid_until}" for f in soon
        ]
    return "\n".join(lines) + "\n"
