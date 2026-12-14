"""Run the project's BigQuery-dialect SQL locally with DuckDB.

The files in sql/ are BigQuery Standard SQL. DuckDB runs them unchanged, so
every SQL number can be reproduced offline and cross-checked against BigQuery
(see scripts/load_bigquery.sh). Features load as DOUBLE (= BigQuery FLOAT64).
"""
from __future__ import annotations

import re
from pathlib import Path

import duckdb
import pandas as pd

from .data import DATA_DIR, RAW_PATH, ROOT

DB_PATH = DATA_DIR / "criteo.duckdb"
SQL_DIR = ROOT / "sql"
OUT_DIR = ROOT / "reports" / "sql_outputs"
LABELS = ["treatment", "conversion", "visit", "exposure"]


def connect() -> duckdb.DuckDBPyConnection:
    con = duckdb.connect(str(DB_PATH))
    tables = {r[0] for r in con.execute("SHOW TABLES").fetchall()}
    if "criteo_uplift" not in tables:
        cols = ", ".join([f"'f{i}': 'DOUBLE'" for i in range(12)]
                         + [f"'{c}': 'TINYINT'" for c in LABELS])
        con.execute(f"CREATE TABLE criteo_uplift AS SELECT * FROM "
                    f"read_csv('{RAW_PATH}', header = true, columns = {{{cols}}})")
    return con


def named_queries(path: Path) -> list[tuple[str, str]]:
    """Split a file on '-- name: <id>' markers -> [(id, query)]."""
    parts = re.split(r"^-- name:\s*(\w+)\s*$", path.read_text(), flags=re.M)
    return [(parts[i], parts[i + 1].strip().rstrip(";")) for i in range(1, len(parts), 2)]


def run_file(con, filename: str, table: str = "criteo_uplift", save: bool = True) -> dict[str, pd.DataFrame]:
    path = SQL_DIR / filename
    out = {}
    for name, q in named_queries(path):
        df = con.execute(q.replace("${TABLE}", table)).df()
        if save:
            OUT_DIR.mkdir(parents=True, exist_ok=True)
            df.to_csv(OUT_DIR / f"{path.stem}__{name}.csv", index=False)
        out[name] = df
    return out


def run_all(table: str = "criteo_uplift") -> dict[str, dict[str, pd.DataFrame]]:
    con = connect()
    return {p.name: run_file(con, p.name, table) for p in sorted(SQL_DIR.glob("*.sql"))}
