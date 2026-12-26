"""Build the unified contacts dataset from the corpus: ``python -m data.contacts``.

Reads ``data/static/enriched/*.json``, asks Gemini (free tier) which contact
details each contact-bearing passage gives, keeps only the values written in
the passage, merges the mentions across pages and languages, and gives every
entity one standard name in Hebrew, Arabic and English. Writes
``data/static/contacts.json`` (read by the bot) and ``contacts_review.csv``
(for reviewers).

Re-runs are cheap: model answers are cached by passage text
(``data/static/.contacts_cache.json``), and reviewers' edits are never
overwritten.

  --dry-run             count the candidate passages; call nothing.
  --limit N             send at most N passages this run (the rest wait).
  --batch-size N        passages per request (default 10).
  --no-translate        skip name standardisation (names stay as the corpus has them).
  --apply-review CSV    import a reviewed sheet into contacts.json, then exit.
  --export-review       rewrite the review sheet from contacts.json, then exit.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import UTC, datetime
from pathlib import Path

from chatbot.rag.pipeline.pipeline import (
    CONTACTS_PATH,
    CONTACTS_REVIEW_PATH,
    DEFAULT_STATIC_DIR,
    GLOSSARY_PATH,
)
from data.contacts import detect, merge, review, translate
from data.contacts.base import ExtractedEntity


def _load(path: Path) -> list[dict]:
    if not path.is_file():
        return []
    raw = json.loads(path.read_text(encoding="utf-8"))
    return raw["entities"] if isinstance(raw, dict) else raw


def _write(path: Path, entities: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    doc = {"version": 1, "generated_at": datetime.now(UTC).isoformat(timespec="seconds"), "entities": entities}
    tmp = path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, ensure_ascii=False, indent=2), encoding="utf-8")
    tmp.replace(path)  # atomic: the bot never reads a half-written file


def _text_hash(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()[:20]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--static-dir", type=Path, default=DEFAULT_STATIC_DIR)
    parser.add_argument("-o", "--output", type=Path, default=CONTACTS_PATH)
    parser.add_argument("--review-csv", type=Path, default=CONTACTS_REVIEW_PATH)
    parser.add_argument("--cache", type=Path, default=None)
    parser.add_argument("--glossary", type=Path, default=GLOSSARY_PATH)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--limit", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=10)
    parser.add_argument("--no-translate", action="store_true")
    parser.add_argument("--apply-review", type=Path, default=None)
    parser.add_argument("--export-review", action="store_true")
    args = parser.parse_args(argv)
    log = lambda *a: print(*a, file=sys.stderr, flush=True)  # noqa: E731

    if args.apply_review or args.export_review:
        entities = _load(args.output)
        if not entities:
            log(f"no dataset at {args.output}; run the extraction first")
            return 1
        if args.apply_review:
            changes = review.apply(entities, args.apply_review)
            for c in changes:
                log(f"  {c}")
            _write(args.output, entities)
            log(f"applied {len(changes)} change(s) to {args.output}")
        n = review.export(entities, args.review_csv)
        log(f"review sheet: {n} rows -> {args.review_csv}")
        return 0

    nodes = detect.candidates(args.static_dir)
    by_lang: dict[str, int] = {}
    for n in nodes:
        by_lang[n.language] = by_lang.get(n.language, 0) + 1
    log(f"{len(nodes)} candidate passages in {args.static_dir} ({by_lang})")
    cache_path = args.cache or args.output.parent / ".contacts_cache.json"
    cache = json.loads(cache_path.read_text(encoding="utf-8")) if cache_path.is_file() else {}
    cache.setdefault("extract", {})
    cache.setdefault("translate", {})

    def save_cache() -> None:
        cache_path.write_text(json.dumps(cache, ensure_ascii=False), encoding="utf-8")

    pending = [n for n in nodes if _text_hash(n.text) not in cache["extract"]]
    log(f"{len(nodes) - len(pending)} cached, {len(pending)} to send")
    if args.dry_run:
        return 0
    if args.limit is not None:
        pending = pending[: args.limit]

    extractor = None
    if pending or not args.no_translate:
        from data.contacts.gemini_extractor import GeminiContactExtractor

        try:
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        extractor = GeminiContactExtractor()
    deferred = 0
    for i in range(0, len(pending), args.batch_size):
        batch = pending[i : i + args.batch_size]
        got = extractor.extract(batch)
        for n in batch:
            if n.key in got:
                cache["extract"][_text_hash(n.text)] = [e.model_dump() for e in got[n.key]]
            else:
                deferred += 1
        save_cache()
        log(f"  extract: {min(i + args.batch_size, len(pending))}/{len(pending)} passages sent")

    report = merge.MergeReport()
    mentions = []
    for n in nodes:
        raw = cache["extract"].get(_text_hash(n.text))
        if raw is None:
            continue
        mentions += merge.ground(n, [ExtractedEntity.model_validate(e) for e in raw], report)
    existing = _load(args.output)
    existing_ids = {c["canonical"]: e["id"] for e in existing for c in e.get("channels", [])}
    entities = merge.merge(mentions, existing_ids)
    log(f"{len(mentions)} mentions -> {len(entities)} entities; "
        f"{len(report.dropped_channels)} channel(s) dropped as not in the text, "
        f"{report.dropped_entities} entit(ies) with no grounded channel, {report.dropped_hours} unverifiable hours")
    for key, kind, value in report.dropped_channels[:30]:
        log(f"    dropped {kind} {value!r} from {key}")

    counts: dict[str, int] = {}
    if not args.no_translate:
        counts = translate.resolve(
            entities,
            _translator(extractor),
            translate.reverse_glossary(args.glossary),
            cache["translate"],
            save_cache,
        )
    entities, notices = merge.preserve(entities, existing)
    for notice in notices:
        log(f"  {notice}")
    _write(args.output, entities)
    rows = review.export(entities, args.review_csv)
    log(f"name sources: {dict(sorted(counts.items()))}")
    if extractor is not None:
        log(f"gemini: {extractor.calls} request(s), {extractor.tokens[0]} in / {extractor.tokens[1]} out tokens")
    log(f"wrote {len(entities)} entities -> {args.output}; review sheet ({rows} rows) -> {args.review_csv}")
    if deferred:
        log(f"{deferred} passage(s) deferred (quota or a bad reply); run again to finish them")
    return 0


def _translator(extractor):
    from data.contacts.gemini_extractor import GeminiNameTranslator

    return GeminiNameTranslator(extractor)


if __name__ == "__main__":
    sys.exit(main())
