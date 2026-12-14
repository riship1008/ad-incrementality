"""Run every sql/*.sql file locally in DuckDB and print the results.

Usage: python scripts/run_sql.py
Outputs: reports/sql_outputs/<file>__<query>.csv
"""
from incrementality.sql import run_all

for file, results in run_all().items():
    for name, df in results.items():
        print(f"\n== {file} :: {name}")
        print(df.to_string(index=False))
