"""Copy the testers' feedback and cases to S3, so one dead disk does not lose them.

    python scripts/backup_feedback.py                       # to EILAF_REPORT_BUCKET
    python scripts/backup_feedback.py --bucket my-bucket --prefix feedback-backup

Uploads ``<report dir>/feedback/*.jsonl`` to ``<prefix>/<UTC date>/<file>``. It only
ever writes (the instance role has no delete), and it keeps one copy per day, so
a run is cheap and repeatable. These files hold what testers typed, so the
bucket's retention rule has to cover this prefix too:

    scripts/s3_retention.sh <bucket> 90 feedback-backup/

Run it nightly from cron on the host.
"""

from __future__ import annotations

import argparse
import sys
from datetime import UTC, datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def backup(
    client, bucket: str, prefix: str, folder: Path, now: datetime | None = None
) -> list[str]:
    """Upload each ``*.jsonl`` in ``folder``; return the keys written."""
    day = (now or datetime.now(UTC)).strftime("%Y-%m-%d")
    keys = []
    for path in sorted(folder.glob("*.jsonl")):
        if not path.stat().st_size:
            continue
        key = f"{prefix.strip('/')}/{day}/{path.name}".lstrip("/")
        client.upload_file(str(path), bucket, key)
        keys.append(key)
    return keys


def main(argv: list[str] | None = None) -> int:
    from app.whatsapp import config

    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("--bucket", default=config.REPORT_BUCKET)
    parser.add_argument("--prefix", default="feedback-backup")
    parser.add_argument(
        "--dir", type=Path, default=Path(config.REPORT_DIR) / "feedback"
    )
    args = parser.parse_args(argv)
    if not args.bucket:
        parser.error("no bucket: pass --bucket or set EILAF_REPORT_BUCKET")
    if not args.dir.is_dir():
        print(f"nothing to back up: {args.dir} does not exist", file=sys.stderr)
        return 0

    import boto3

    region = getattr(config, "REPORT_REGION", "") or None
    keys = backup(
        boto3.client("s3", region_name=region), args.bucket, args.prefix, args.dir
    )
    for key in keys:
        print(f"s3://{args.bucket}/{key}")
    print(f"{len(keys)} files backed up", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
