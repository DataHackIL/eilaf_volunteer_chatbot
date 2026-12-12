"""A weekly summary of how the test deployment is doing, as Markdown.

    python scripts/weekly_report.py                       # last 7 days, to stdout
    python scripts/weekly_report.py --days 14 -o week.md
    python scripts/weekly_report.py --rerun               # also re-ask every saved case

It reads what the server already keeps: tester feedback and cases
(``<report dir>/feedback/*.jsonl``) and the usage log (numbers only). With
``--rerun`` it asks every saved case again against the current corpus and prompt
(the same as ``rerun_cases.py``) and reports the cases whose sources moved, which
is the regression check after a corpus or prompt change. Schedule it weekly, e.g.
from cron on the host, and post the file where the team will read it.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from datetime import UTC, datetime, timedelta
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def read_jsonl(path: Path, since: datetime | None = None) -> list[dict]:
    rows: list[dict] = []
    if not path.exists():
        return rows
    for line in path.read_text(encoding="utf-8").splitlines():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if not isinstance(row, dict):
            continue
        if since is not None:
            try:
                if datetime.fromisoformat(row["at"]) < since:
                    continue
            except (KeyError, ValueError, TypeError):
                continue
        rows.append(row)
    return rows


def _pct(part: int, whole: int) -> str:
    return f"{100 * part / whole:.0f}%" if whole else "-"


def build_report(
    feedback_dir: Path,
    days: int,
    usage: dict | None = None,
    rerun_rows: list[dict] | None = None,
    now: datetime | None = None,
) -> str:
    now = now or datetime.now(UTC)
    since = now - timedelta(days=days)
    cases = read_jsonl(feedback_dir / "cases.jsonl", since)
    votes = read_jsonl(feedback_dir / "feedback.jsonl", since)
    lines = [f"# Weekly report: {since:%Y-%m-%d} to {now:%Y-%m-%d}", ""]

    up = sum(v.get("rating") == "up" for v in votes)
    down = sum(v.get("rating") == "down" for v in votes)
    lines += [
        "## Tester feedback",
        f"- Votes: {len(votes)} ({up} up, {down} down, {_pct(up, up + down)} positive)",
    ]
    testers = Counter(r.get("who") or "(unknown)" for r in votes + cases)
    lines.append(
        f"- Active testers: {len(testers)}"
        + (
            f" ({', '.join(f'{w} {n}' for w, n in testers.most_common(5))})"
            if testers
            else ""
        )
    )

    user_votes = read_jsonl(feedback_dir / "votes.jsonl", since)
    if user_votes:
        helped = sum(bool(v.get("helpful")) for v in user_votes)
        lines += [
            "",
            "## Users' own votes (helped / didn't help)",
            f"- {len(user_votes)} votes, {_pct(helped, len(user_votes))} helped; "
            f"{sum(bool(v.get('ungrounded')) for v in user_votes)} of them on answers where invented figures were removed",
        ]
        bad_sources = Counter(
            s
            for v in user_votes
            if not v.get("helpful")
            for s in v.get("sources", [])[:3]
        )
        if bad_sources:
            lines.append(
                "- Passages most often behind a 'didn't help': "
                + ", ".join(f"{s} ({n})" for s, n in bad_sources.most_common(5))
            )
        low = [
            v["best_similarity"]
            for v in user_votes
            if not v.get("helpful") and v.get("best_similarity") is not None
        ]
        good = [
            v["best_similarity"]
            for v in user_votes
            if v.get("helpful") and v.get("best_similarity") is not None
        ]
        if low and good:
            lines.append(
                f"- Mean best-match similarity: helped {sum(good) / len(good):.3f}, didn't help {sum(low) / len(low):.3f}"
            )

    lines += ["", "## Cases", f"- Saved: {len(cases)}"]
    by_verdict = Counter(c.get("verdict", "?") for c in cases)
    lines += [f"  - {v}: {n}" for v, n in by_verdict.most_common()]
    dims = {}
    for c in cases:
        for k, n in (c.get("ratings") or {}).items():
            dims.setdefault(k, []).append(n)
    if dims:
        lines.append(
            "- Average rating (1-5): "
            + ", ".join(
                f"{k} {sum(v) / len(v):.1f} (n={len(v)})"
                for k, v in sorted(dims.items())
            )
        )
    builds = Counter(c.get("build", "?") for c in cases)
    if len(builds) > 1:
        lines.append(
            "- Builds seen: " + ", ".join(f"{b} ({n})" for b, n in builds.most_common())
        )
    missing = [c for c in cases if c.get("verdict") == "missing"]
    if missing:
        lines += ["", "### Not in the corpus (verdict: missing)"] + [
            f"- {c['question'][:140]}" for c in missing[:15]
        ]
    bad = [c for c in cases if c.get("verdict") in ("wrong", "overconfident")]
    if bad:
        lines += ["", "### Wrong or over-confident answers"] + [
            f"- [{c['verdict']}] {c['question'][:120]}"
            + (f": {c['note'][:120]}" if c.get("note") else "")
            for c in bad[:15]
        ]

    if usage:
        d = usage.get("days") or []
        answers = sum(x["answers"] for x in d)
        errors = sum(x["errors"] for x in d)
        empty = sum(x["empty"] for x in d)
        tokens = sum(x["tokens_in"] + x["tokens_out"] for x in d)
        cost = [x["cost"] for x in d if x.get("cost") is not None]
        p95 = [x["p95_ms"] for x in d if x.get("p95_ms")]
        lines += [
            "",
            "## Usage",
            f"- Answers: {answers}; errors: {errors} ({_pct(errors, answers)}); no-passage replies: {empty}",
            f"- Tokens: {tokens:,}"
            + (f"; estimated cost: {sum(cost):.2f}" if cost else ""),
            f"- Worst daily p95 latency: {max(p95) / 1000:.1f}s"
            if p95
            else "- Latency: no data",
        ]

    if rerun_rows is not None:
        moved = [r for r in rerun_rows if not r["sources_same"]]
        lines += [
            "",
            "## Rerun of saved cases",
            f"- {len(rerun_rows)} cases re-asked; {len(moved)} retrieved different sources",
        ]
        for r in moved[:15]:
            lines.append(
                f"  - [{r['verdict']}] {r['question'][:100]} (+{r['sources_added'] or 'none'} / -{r['sources_dropped'] or 'none'})"
            )
        errs = [r for r in rerun_rows if r["new_answer"].startswith("[error]")]
        if errs:
            lines.append(f"- {len(errs)} cases failed to answer")
    return "\n".join(lines) + "\n"


def _corpus_section(corpus: Path | None, stale_days: int) -> str:
    """How current the corpus is; empty if the corpus cannot be found."""
    try:
        from chatbot.rag.documents import freshness
        from chatbot.rag.pipeline.pipeline import DEFAULT_STATIC_DIR

        folder = corpus or DEFAULT_STATIC_DIR
        if not Path(folder).is_dir():
            return ""
        return "\n" + freshness.report(freshness.audit(folder, stale_days=stale_days))
    except Exception as exc:  # noqa: BLE001 - the weekly report must still come out
        return f"\n## Corpus freshness\n\nnot available: {exc}\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument(
        "--dir", type=Path, help="report dir (default: EILAF_REPORT_DIR)"
    )
    parser.add_argument("--days", type=int, default=7)
    parser.add_argument(
        "--rerun",
        action="store_true",
        help="re-ask every saved case (needs the model and corpus)",
    )
    parser.add_argument(
        "--engine", help="answer engine for --rerun (default: EILAF_GENERATOR)"
    )
    parser.add_argument(
        "--corpus",
        type=Path,
        help="corpus dir for the freshness section (default: the live corpus)",
    )
    parser.add_argument("-o", "--output", type=Path)
    args = parser.parse_args(argv)

    from app.whatsapp import config, stats

    base = args.dir or Path(config.REPORT_DIR)
    feedback_dir = base / "feedback"
    rows = None
    if args.rerun:
        import importlib.util

        spec = importlib.util.spec_from_file_location(
            "rerun_cases", Path(__file__).with_name("rerun_cases.py")
        )
        rerun_cases = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(rerun_cases)
        from app.whatsapp.pipeline_singleton import get_pipeline

        if args.engine:
            config.GENERATOR = args.engine
        cases = rerun_cases.load_cases(feedback_dir / "cases.jsonl")
        rows = rerun_cases.rerun(cases, get_pipeline()) if cases else []
    report = build_report(feedback_dir, args.days, stats.summary(args.days), rows)
    report += _corpus_section(args.corpus, config.STALE_DAYS)
    if args.output:
        args.output.write_text(report, encoding="utf-8")
        print(f"report -> {args.output}", file=sys.stderr)
    else:
        sys.stdout.write(report)
    return 0


if __name__ == "__main__":
    sys.exit(main())
