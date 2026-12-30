#!/usr/bin/env bash
# Expire what the server wrote to S3 after N days, with a bucket lifecycle rule.
#
#   AWS_PROFILE=eilaf scripts/s3_retention.sh <bucket> [days] [prefix]
#   AWS_PROFILE=eilaf scripts/s3_retention.sh eilaf-dev-chatbot-logs 90 conversations/
#
# Run from a machine with admin rights on the bucket, NOT from the instance: its
# role can write to the bucket and cannot delete from it, by design, so the server
# cannot enforce retention there itself (it does for local files; see
# app/whatsapp/retention.py). S3 applies the rule on its own, roughly daily.
#
# This REPLACES the bucket's lifecycle configuration. Other rules it already has
# are kept: they are read first and merged, and the rule this script owns
# ("eilaf-retention") is rewritten rather than duplicated.
set -euo pipefail

BUCKET="${1:?usage: s3_retention.sh <bucket> [days] [prefix]}"
DAYS="${2:-90}"
PREFIX="${3:-conversations/}"
REGION="${AWS_REGION:-${EILAF_REPORT_REGION:-eu-north-1}}"

existing="$(aws s3api get-bucket-lifecycle-configuration --bucket "$BUCKET" --region "$REGION" 2>/dev/null || echo '{"Rules": []}')"

merged="$(python3 - "$DAYS" "$PREFIX" "$existing" <<'PY'
import json, sys
days, prefix, existing = int(sys.argv[1]), sys.argv[2], json.loads(sys.argv[3])
rules = [r for r in existing.get("Rules", []) if r.get("ID") != "eilaf-retention"]
rules.append({
    "ID": "eilaf-retention",
    "Status": "Enabled",
    "Filter": {"Prefix": prefix},
    "Expiration": {"Days": days},
    "NoncurrentVersionExpiration": {"NoncurrentDays": 1},
    "AbortIncompleteMultipartUpload": {"DaysAfterInitiation": 7},
})
print(json.dumps({"Rules": rules}))
PY
)"

aws s3api put-bucket-lifecycle-configuration --bucket "$BUCKET" --region "$REGION" \
    --lifecycle-configuration "$merged"
echo "s3_retention: s3://$BUCKET/$PREFIX expires after $DAYS days"
