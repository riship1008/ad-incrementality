#!/usr/bin/env bash
# Load the Criteo Uplift dataset into BigQuery (sandbox / free tier works) and run
# every project query there. Results are saved to reports/bigquery_outputs/ so they
# can be diffed against the local DuckDB run (reports/sql_outputs/).
# Prereqs: Google Cloud SDK, `gcloud auth login`, a project with BigQuery enabled.
#
#   PROJECT=my-gcp-project ./scripts/load_bigquery.sh            # load + query
#   SKIP_LOAD=1 PROJECT=my-gcp-project ./scripts/load_bigquery.sh  # query only
set -euo pipefail

PROJECT="${PROJECT:?set PROJECT to your GCP project id}"
DATASET="${DATASET:-criteo}"
TABLE="${PROJECT}.${DATASET}.criteo_uplift"
HERE="$(cd "$(dirname "$0")/.." && pwd)"
RAW="${HERE}/data/criteo-research-uplift-v2.1.csv.gz"
OUT="${HERE}/reports/bigquery_outputs"
mkdir -p "$OUT"

SCHEMA="f0:FLOAT64,f1:FLOAT64,f2:FLOAT64,f3:FLOAT64,f4:FLOAT64,f5:FLOAT64,\
f6:FLOAT64,f7:FLOAT64,f8:FLOAT64,f9:FLOAT64,f10:FLOAT64,f11:FLOAT64,\
treatment:INT64,conversion:INT64,visit:INT64,exposure:INT64"

if [[ -z "${SKIP_LOAD:-}" ]]; then
  bq --project_id="$PROJECT" mk --dataset --location=US "${PROJECT}:${DATASET}" 2>/dev/null || true
  # Gzipped CSV is loaded directly (BigQuery decompresses; ~300 MB upload).
  bq --project_id="$PROJECT" load --replace --source_format=CSV --skip_leading_rows=1 \
    "${DATASET}.criteo_uplift" "$RAW" "$SCHEMA"
fi

# Run every named query in sql/*.sql and sql/bigquery_only/*.sql. Queries go in on
# stdin: passed as an argument, a query starting with a "--" comment is read as a flag.
for f in "${HERE}"/sql/*.sql "${HERE}"/sql/bigquery_only/*.sql; do
  python3 - "$f" "$TABLE" <<'PY' | while IFS= read -r -d $'\0' name && IFS= read -r -d $'\0' q; do
import re, sys
sql = open(sys.argv[1]).read().replace("${TABLE}", f"`{sys.argv[2]}`")
parts = re.split(r"^-- name:\s*(\w+)\s*$", sql, flags=re.M)
for i in range(1, len(parts), 2):
    sys.stdout.write(parts[i] + "\0" + parts[i + 1].strip().rstrip(";") + "\0")
PY
    dest="${OUT}/$(basename "$f" .sql)__${name}.csv"
    echo "== $(basename "$f") :: ${name} -> ${dest#"$HERE"/}"
    bq --project_id="$PROJECT" query --use_legacy_sql=false --format=csv --max_rows=1000 <<<"$q" > "$dest"
    cat "$dest"
  done
done
