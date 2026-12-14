"""Data acquisition and storage for the Criteo Uplift Prediction Dataset v2.1.

Source: Diemert et al., "A Large Scale Benchmark for Uplift Modeling" (AdKDD 2018),
13,979,592 rows x (12 features, treatment, conversion, visit, exposure).
"""
from __future__ import annotations

import hashlib
import json
import urllib.request
from pathlib import Path

import pyarrow as pa
import pyarrow.csv as pacsv
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = ROOT / "data"
RAW_PATH = DATA_DIR / "criteo-research-uplift-v2.1.csv.gz"
PARQUET_PATH = DATA_DIR / "criteo_uplift.parquet"
REPORTS = ROOT / "reports"
METRICS_PATH = REPORTS / "metrics.json"

# Official Criteo AI Lab mirror (the go.criteo.net link redirects to Azure storage,
# which is not always reachable; the Hugging Face copy is published by Criteo).
URLS = [
    "https://huggingface.co/datasets/criteo/criteo-uplift/resolve/main/criteo-research-uplift-v2.1.csv.gz",
    "http://go.criteo.net/criteo-research-uplift-v2.1.csv.gz",
]

FEATURES = [f"f{i}" for i in range(12)]
LABELS = ["treatment", "conversion", "visit", "exposure"]
SCHEMA = {**{f: pa.float32() for f in FEATURES}, **{c: pa.int8() for c in LABELS}}
N_ROWS_EXPECTED = 13_979_592


def download(force: bool = False) -> Path:
    DATA_DIR.mkdir(exist_ok=True)
    if RAW_PATH.exists() and not force:
        return RAW_PATH
    last_err = None
    for url in URLS:
        try:
            print(f"downloading {url}")
            urllib.request.urlretrieve(url, RAW_PATH)
            return RAW_PATH
        except Exception as e:  # noqa: BLE001 - try the next mirror
            last_err = e
    raise RuntimeError(f"all mirrors failed: {last_err}")


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def to_parquet(force: bool = False) -> Path:
    """Stream the gzipped CSV into a typed Parquet file (float32 features, int8 labels)."""
    if PARQUET_PATH.exists() and not force:
        return PARQUET_PATH
    reader = pacsv.open_csv(RAW_PATH, convert_options=pacsv.ConvertOptions(column_types=SCHEMA))
    writer = None
    n = 0
    for batch in reader:
        if writer is None:
            writer = pq.ParquetWriter(PARQUET_PATH, batch.schema, compression="zstd")
        writer.write_batch(batch)
        n += batch.num_rows
    writer.close()
    print(f"wrote {n:,} rows -> {PARQUET_PATH}")
    return PARQUET_PATH


def load(columns: list[str] | None = None):
    """Load as a pandas DataFrame with compact dtypes (~0.9 GB for all columns)."""
    return pq.read_table(PARQUET_PATH, columns=columns).to_pandas()


def save_metrics(section: str, values: dict) -> None:
    """Merge ``values`` into reports/metrics.json under ``section``.

    Every number quoted in the README or resume bullets is written here by the
    notebook cell that computed it, so each claim is traceable.
    """
    REPORTS.mkdir(exist_ok=True)
    data = json.loads(METRICS_PATH.read_text()) if METRICS_PATH.exists() else {}
    data[section] = _jsonable(values)
    METRICS_PATH.write_text(json.dumps(data, indent=2, sort_keys=False))


def _jsonable(x):
    import numpy as np
    if isinstance(x, dict):
        return {k: _jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_jsonable(v) for v in x]
    if isinstance(x, (np.floating,)):
        return float(x)
    if isinstance(x, (np.integer,)):
        return int(x)
    if isinstance(x, np.bool_):
        return bool(x)
    return x


if __name__ == "__main__":
    download()
    print("sha256", sha256(RAW_PATH))
    to_parquet()
