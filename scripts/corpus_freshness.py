#!/usr/bin/env python3
"""Which corpus files need a review, and the way to record that one was reviewed.

    python scripts/corpus_freshness.py                       # report on the live corpus
    python scripts/corpus_freshness.py --fail                # exit 1 if anything needs attention
    python scripts/corpus_freshness.py --stamp benefits.json laws.docx    # reviewed today
    python scripts/corpus_freshness.py --stamp benefits.json --date 2026-10-20 --valid-until 2027-01-01

The dates live in ``freshness.json`` beside the corpus files (see
chatbot/rag/documents/freshness.py). A reviewer who has checked a file against the live
source stamps it; the server then stops warning readers about it, and drops it from
answers after its ``valid_until``. The server runs this check every week by itself and
posts a summary to EILAF_ALERT_WEBHOOK; this is for reading the whole list and stamping.
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from chatbot.rag.documents import freshness  # noqa: E402


def stamp(
    static_dir: Path,
    names: list[str],
    reviewed: date,
    valid_until: date | None = None,
    source_updated: date | None = None,
    note: str | None = None,
) -> list[str]:
    """Record a review in the manifest; return the files stamped. Unknown names are refused."""
    path = static_dir / freshness.MANIFEST
    try:
        manifest = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        manifest = {}
    if not isinstance(manifest, dict):
        manifest = {}
    files = manifest.setdefault("files", {})
    missing = [n for n in names if not (static_dir / n).is_file()]
    if missing:
        raise SystemExit(f"not in {static_dir}: {', '.join(missing)}")
    for name in names:
        entry = files.setdefault(name, {})
        entry["reviewed_at"] = reviewed.isoformat()
        if valid_until:
            entry["valid_until"] = valid_until.isoformat()
        if source_updated:
            entry["source_updated"] = source_updated.isoformat()
        if note is not None:
            entry["note"] = note
    tmp = path.with_suffix(".tmp")
    tmp.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    tmp.replace(path)
    return names


def main(argv: list[str] | None = None) -> int:
    from chatbot.rag.pipeline.pipeline import DEFAULT_STATIC_DIR

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--dir", type=Path, default=DEFAULT_STATIC_DIR)
    parser.add_argument("--stale-days", type=int, default=365)
    parser.add_argument(
        "--fail", action="store_true", help="exit 1 if anything needs attention"
    )
    parser.add_argument(
        "--stamp", nargs="+", metavar="FILE", help="record a review of these files"
    )
    parser.add_argument(
        "--date",
        type=date.fromisoformat,
        default=None,
        help="review date (default: today)",
    )
    parser.add_argument("--valid-until", type=date.fromisoformat)
    parser.add_argument("--source-updated", type=date.fromisoformat)
    parser.add_argument("--note")
    args = parser.parse_args(argv)

    if args.stamp:
        done = stamp(
            args.dir,
            args.stamp,
            args.date or date.today(),
            args.valid_until,
            args.source_updated,
            args.note,
        )
        print(
            f"reviewed {args.date or date.today()}: {', '.join(done)}", file=sys.stderr
        )
    result = freshness.audit(args.dir, stale_days=args.stale_days)
    sys.stdout.write(freshness.report(result))
    return 1 if (args.fail and result.needs_attention) else 0


if __name__ == "__main__":
    raise SystemExit(main())
