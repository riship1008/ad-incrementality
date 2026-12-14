#!/usr/bin/env bash
# Load the Criteo Uplift dataset into the BigQuery sandbox (free tier) and run the
# project SQL there.  Prereqs: Google Cloud SDK installed, `gcloud auth login`,
# and a project with BigQuery enabled (sandbox needs no billing account).
#
#   PROJECT=my-gcp-project ./scripts/load_bigquery.sh
set -euo pipefail

PROJECT="${PROJECT:?set PROJECT to your GCP project id}"
DATASET="${DATASET:-criteo}"
TABLE="${PROJECT}.${DATASET}.criteo_uplift"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
RAW="${HERE}/data/criteo-research-uplift-v2.1.csv.gz"

SCHEMA="f0:FLOAT64,f1:FLOAT64,f2:FLOAT64,f3:FLOAT64,f4:FLOAT64,f5:FLOAT64,\
f6:FLOAT64,f7:FLOAT64,f8:FLOAT64,f9:FLOAT64,f10:FLOAT64,f11:FLOAT64,\
treatment:INT64,conversion:INT64,visit:INT64,exposure:INT64"

bq --project_id="$PROJECT" mk --dataset --location=US "${PROJECT}:${DATASET}" 2>/dev/null || true

# Gzipped CSV is loaded directly (BigQuery decompresses; ~300 MB upload).
bq --project_id="$PROJECT" load --replace --source_format=CSV --skip_leading_rows=1 \
  "${DATASET}.criteo_uplift" "$RAW" "$SCHEMA"

# Run every named query in sql/*.sql, substituting the table name.
for f in "${HERE}"/sql/*.sql; do
  python3 - "$f" "$TABLE" <<'PY' | while IFS= read -r -d $'\0' q; do
import re, sys
sql = open(sys.argv[1]).read().replace("${TABLE}", f"`{sys.argv[2]}`")
parts = re.split(r"^-- name:\s*(\w+)\s*$", sql, flags=re.M)
for i in range(1, len(parts), 2):
    sys.stdout.write(f"-- {parts[i]}\n" + parts[i + 1].strip().rstrip(";") + "\0")
PY
    echo "== $(basename "$f") :: $(head -1 <<<"$q")"
    bq --project_id="$PROJECT" query --use_legacy_sql=false --format=pretty "$q"
  done
done
