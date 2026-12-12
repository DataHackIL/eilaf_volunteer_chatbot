#!/usr/bin/env python3
"""Measure whether retrieval finds the right passages, on questions with known answers.

    python scripts/eval_retrieval.py gold.jsonl                  # score the gold set
    python scripts/eval_retrieval.py --from-cases cases.jsonl -o gold.jsonl
    python scripts/eval_retrieval.py gold.jsonl --k 5 --min-hit 0.8   # exit 1 below 80%

A gold file has one JSON object per line:

    {"question": "...", "expect": ["benefits.json#12", "benefits.json#13"]}

A question the corpus should NOT answer (weather, a legal field it does not cover) is
``{"question": "...", "out_of_scope": true}``: it is left out of the hit rate, and its
best-match score shows where ``EILAF_MIN_SIMILARITY`` can separate it from real ones.

``expect`` lists passage ids (a prefix such as ``benefits.json`` counts) or, in
``expect_text``, phrases that must appear in a retrieved passage; the question is a
hit when ANY of them is among the top ``k``. Reported: hit rate @k, MRR (how high the
first right passage ranks), and the misses to read first.

The gold set is built from the browser chat: every case a tester marked "ok" has the
sources of the answer they approved. ``--from-cases`` turns those into a gold file,
so the set grows as people test and a retrieval change can be judged on all of it.
This needs no LLM key: it runs retrieval only.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def load_gold(path: Path) -> list[dict]:
    gold = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            item = json.loads(line)
        except ValueError:
            print(f"skipping line {number}: not JSON", file=sys.stderr)
            continue
        if item.get("question") and (
            item.get("expect") or item.get("expect_text") or item.get("out_of_scope")
        ):
            gold.append(item)
    return gold


def gold_from_cases(cases_path: Path) -> list[dict]:
    """One gold item per case a tester approved and that has sources to expect."""
    gold, seen = [], set()
    for line in cases_path.read_text(encoding="utf-8").splitlines():
        try:
            case = json.loads(line)
        except ValueError:
            continue
        question = (case.get("question") or "").strip()
        if case.get("verdict") == "ok" and case.get("sources") and question not in seen:
            seen.add(question)
            gold.append({"question": question, "expect": list(case["sources"])})
    return gold


def gold_from_votes(votes_path: Path) -> list[dict]:
    """One gold item per question users marked "helped" (only recorded under dev mode,
    where the question is kept) that has the passages it rested on."""
    gold, seen = [], set()
    for line in votes_path.read_text(encoding="utf-8").splitlines():
        try:
            vote = json.loads(line)
        except ValueError:
            continue
        question = (vote.get("question") or "").strip()
        if (
            vote.get("helpful")
            and question
            and vote.get("sources")
            and question not in seen
        ):
            seen.add(question)
            gold.append(
                {"question": question, "expect": [s for s in vote["sources"] if s]}
            )
    return gold


def _is_right(doc, item: dict) -> bool:
    ident = getattr(doc, "id", "") or ""
    source = getattr(doc, "source", "") or ""
    text = getattr(doc, "text", "") or ""
    if any(ident.startswith(e) or source == e for e in item.get("expect", [])):
        return True
    return any(phrase in text for phrase in item.get("expect_text", []))


def evaluate(gold: list[dict], pipeline, k: int, translate: bool = False) -> dict:
    """Score retrieval. With ``translate``, a non-Hebrew question is retrieved the way
    the bot does with EILAF_TRANSLATE_QUERIES=1 (needs a Claude/Bedrock engine)."""
    rows = []
    for item in gold:
        score = None
        try:
            query = item["question"]
            if translate:
                from app.whatsapp import config
                from app.whatsapp.conversation import _translate_for_retrieval

                config.TRANSLATE_QUERIES = True
                query = _translate_for_retrieval(pipeline, query, query)
            scored = getattr(pipeline, "retrieve_scored", None)
            if scored is not None:
                found, score = scored(query)
            else:
                found = pipeline.retrieve(query)
            # Scored on the ranked matches only: the list the bot answers from also holds
            # siblings and parents, which would make a miss look like a hit.
            matches = getattr(pipeline, "matches", None)
            if matches is not None:
                found = matches(query)
            docs = list(found)[:k]
        except Exception as exc:  # noqa: BLE001 — one bad question must not stop the run
            docs, error = [], f"{type(exc).__name__}: {exc}"
        else:
            error = ""
        rank = next((i for i, d in enumerate(docs, 1) if _is_right(d, item)), None)
        rows.append(
            {
                "question": item["question"],
                "rank": rank,
                "got": [getattr(d, "id", "") for d in docs],
                "expected": item.get("expect") or item.get("expect_text"),
                "error": error,
                "score": score,
            }
        )
    out = [r for r in rows if r["expected"] is None]
    rows = [r for r in rows if r["expected"] is not None]
    n = len(rows) or 1
    return {
        "k": k,
        "n": len(rows),
        "hit_rate": sum(r["rank"] is not None for r in rows) / n,
        "mrr": sum(1 / r["rank"] for r in rows if r["rank"]) / n,
        # The best-match similarity of questions the corpus answers vs. ones it missed:
        # where a threshold (EILAF_MIN_SIMILARITY) would sit. The lowest "hit" score is
        # the ceiling for it: above that, questions that are answerable get refused.
        "score_hits": sorted(
            r["score"] for r in rows if r["rank"] and r["score"] is not None
        ),
        "score_misses": sorted(
            r["score"] for r in rows if not r["rank"] and r["score"] is not None
        ),
        "score_out_of_scope": sorted(r["score"] for r in out if r["score"] is not None),
        "rows": rows,
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("gold", nargs="?", type=Path, help="gold.jsonl to score")
    parser.add_argument(
        "--from-cases", type=Path, help="build a gold file from saved cases"
    )
    parser.add_argument(
        "--from-votes",
        type=Path,
        help="build a gold file from users' 'helped' votes (votes.jsonl)",
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="with --from-cases: where to write it"
    )
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument(
        "--translate",
        action="store_true",
        help="retrieve non-Hebrew questions via a Hebrew translation",
    )
    parser.add_argument(
        "--min-hit", type=float, default=0.0, help="exit 1 if hit rate is lower"
    )
    args = parser.parse_args(argv)

    if args.from_cases or args.from_votes:
        source = args.from_cases or args.from_votes
        gold = gold_from_cases(source) if args.from_cases else gold_from_votes(source)
        if not gold:
            print(
                "no approved cases / helped votes with a question and sources found",
                file=sys.stderr,
            )
            return 1
        out = args.output or source.with_name("gold.jsonl")
        out.write_text(
            "".join(json.dumps(g, ensure_ascii=False) + "\n" for g in gold),
            encoding="utf-8",
        )
        print(f"{len(gold)} gold questions -> {out}", file=sys.stderr)
        return 0
    if not args.gold:
        parser.error("give a gold file, or --from-cases")

    gold = load_gold(args.gold)
    if not gold:
        print("no usable gold items", file=sys.stderr)
        return 1
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.whatsapp.pipeline_singleton import get_pipeline

    result = evaluate(gold, get_pipeline(), args.k, translate=args.translate)
    for row in sorted(
        result["rows"], key=lambda r: (r["rank"] is not None, r["rank"] or 0)
    ):
        status = f"rank {row['rank']}" if row["rank"] else "MISS"
        print(f"{status:8} {row['question']}")
        if not row["rank"]:
            print(
                f"         expected {row['expected']}  got {row['got']} {row['error']}"
            )
    print(
        f"\n{result['n']} questions  hit@{result['k']} {result['hit_rate']:.0%}  MRR {result['mrr']:.3f}"
    )
    hits, out = result["score_hits"], result["score_out_of_scope"]
    if hits:
        print(
            f"best-match score, answerable questions that hit: min {hits[0]:.3f}  median {hits[len(hits) // 2]:.3f}"
        )
    if out:
        print(
            f"best-match score, out-of-scope questions:        max {out[-1]:.3f}  median {out[len(out) // 2]:.3f}"
        )
        if hits and out[-1] < hits[0]:
            print(
                f"-> a threshold between {out[-1]:.3f} and {hits[0]:.3f} separates them: EILAF_MIN_SIMILARITY"
            )
        elif hits:
            print(
                "-> the ranges overlap: a threshold would also refuse real questions; improve retrieval or the corpus first"
            )
    return 0 if result["hit_rate"] >= args.min_hit else 1


if __name__ == "__main__":
    raise SystemExit(main())
