#!/usr/bin/env python3
"""Run the saved test cases again and show what changed.

    python scripts/rerun_cases.py data/reports/feedback/cases.jsonl -o rerun.csv
    python scripts/rerun_cases.py cases.jsonl --engine echo     # no LLM key needed

Testers save a case from the browser chat (a question, the answer they saw, their
verdict, and the sources the answer drew on). After the corpus is updated, or the
prompt or model changes, this asks every question again through the real pipeline
and reports, per case: whether the retrieved sources are the same, how similar the
new answer is to the old one, and the verdict the tester gave, so the cases a tester
marked wrong or missing can be re-read first. It judges nothing itself: whether an
answer is *better* is for a person.
"""

from __future__ import annotations

import argparse
import csv
import difflib
import json
import sys
from collections.abc import Iterable
from pathlib import Path

COLUMNS = (
    "verdict",
    "question",
    "sources_same",
    "sources_added",
    "sources_dropped",
    "answer_similarity",
    "old_answer",
    "new_answer",
    "note",
)


def load_cases(path: Path) -> list[dict]:
    cases = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            case = json.loads(line)
        except ValueError:
            print(f"skipping line {number}: not JSON", file=sys.stderr)
            continue
        if case.get("question"):
            cases.append(case)
    return cases


def source_keys(documents: Iterable) -> list[str]:
    """Each passage's id (it already names its source file: ``benefits.json#3``)."""
    return [getattr(d, "id", "") or getattr(d, "source", "") for d in documents]


def plain(text: str) -> str:
    """The answer without the layer tags the generator writes (see app/whatsapp/answer.py)."""
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.whatsapp.answer import plain as _plain

    return _plain(text)


def rerun(cases: list[dict], pipeline, language: str = "Hebrew") -> list[dict]:
    """Ask each case's question again; one result row per case."""
    rows = []
    for case in cases:
        question = case["question"]
        try:
            documents = pipeline.retrieve(question)
            new_answer = plain(
                pipeline.generator.generate(question, documents, language)
            )
            error = ""
        except Exception as exc:  # noqa: BLE001 — one bad case must not stop the run
            documents, new_answer, error = [], "", f"{type(exc).__name__}: {exc}"
        new_sources = source_keys(documents)
        old_sources = case.get("sources") or []
        added = [s for s in new_sources if s not in old_sources]
        dropped = [o for o in old_sources if o not in new_sources]
        rows.append(
            {
                "verdict": case.get("verdict", ""),
                "question": question,
                "sources_same": not added
                and not dropped
                and bool(new_sources or not old_sources),
                "sources_added": " | ".join(added),
                "sources_dropped": " | ".join(dropped),
                "answer_similarity": round(
                    difflib.SequenceMatcher(
                        None, case.get("answer", ""), new_answer
                    ).ratio(),
                    2,
                ),
                "old_answer": case.get("answer", ""),
                "new_answer": new_answer or (f"[error] {error}" if error else ""),
                "note": case.get("note", ""),
            }
        )
    # What a person should read first: cases a tester marked bad, then the ones whose
    # sources moved, then by how much the answer changed.
    rows.sort(
        key=lambda r: (r["verdict"] == "ok", r["sources_same"], r["answer_similarity"])
    )
    return rows


def _cell(value) -> str:
    text = "" if value is None else str(value)
    return "'" + text if text[:1] in ("=", "+", "-", "@", "\t", "\r") else text


def write_csv(rows: list[dict], out) -> None:
    writer = csv.writer(out)
    writer.writerow(COLUMNS)
    for row in rows:
        writer.writerow([_cell(row[c]) for c in COLUMNS])


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "cases", type=Path, help="cases.jsonl saved by the browser chat"
    )
    parser.add_argument(
        "-o", "--output", type=Path, help="write CSV here (default: stdout)"
    )
    parser.add_argument("--engine", help="answer engine (default: EILAF_GENERATOR)")
    parser.add_argument("--language", default="Hebrew")
    args = parser.parse_args(argv)

    cases = load_cases(args.cases)
    if not cases:
        print("no cases found", file=sys.stderr)
        return 1

    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    from app.whatsapp import config
    from app.whatsapp.pipeline_singleton import ENGINES, get_pipeline

    if args.engine:
        config.GENERATOR = args.engine
    if config.GENERATOR not in ENGINES:
        print(
            f"unknown engine {config.GENERATOR!r}; use one of {', '.join(ENGINES)}",
            file=sys.stderr,
        )
        return 2
    rows = rerun(cases, get_pipeline(), args.language)

    if args.output:
        with args.output.open("w", encoding="utf-8-sig", newline="") as fh:
            write_csv(rows, fh)
        print(f"{len(rows)} cases -> {args.output}", file=sys.stderr)
    else:
        write_csv(rows, sys.stdout)
    changed = sum(not r["sources_same"] for r in rows)
    print(
        f"{changed} of {len(rows)} cases retrieved different sources", file=sys.stderr
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
