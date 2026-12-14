"""Tidy, Tableau-ready extracts (one row per mark, explicit labels, no nesting).

Notebooks 02-03 write the segment / curve / decile extracts as they compute them;
this module writes the scenario tables and a flat KPI table from metrics.json.
"""
from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from .data import METRICS_PATH, REPORTS

TABLEAU_DIR = REPORTS / "tableau"


def kpi_table() -> pd.DataFrame:
    m = json.loads(METRICS_PATH.read_text())
    rows = []
    for metric, r in m["readout"].items():
        rows += [
            {"section": "Readout", "metric": metric, "kpi": "control rate", "value": r["rate_control"], "format": "pct"},
            {"section": "Readout", "metric": metric, "kpi": "treatment rate", "value": r["rate_treatment"], "format": "pct"},
            {"section": "Readout", "metric": metric, "kpi": "relative lift", "value": r["rel_lift"], "format": "pct",
             "ci_low": r["rel_ci_low"], "ci_high": r["rel_ci_high"]},
            {"section": "Readout", "metric": metric, "kpi": "absolute lift (pp)", "value": r["abs_lift"] * 100,
             "format": "num", "ci_low": r["abs_ci_low"] * 100, "ci_high": r["abs_ci_high"] * 100},
            {"section": "Readout", "metric": metric, "kpi": "z", "value": r["z"], "format": "num"},
        ]
    ex = m["exposure"]["conversion"]
    rows += [
        {"section": "Exposure", "metric": "conversion", "kpi": "ITT (pp)", "value": ex["itt"] * 100, "format": "num"},
        {"section": "Exposure", "metric": "conversion", "kpi": "CACE (pp)", "value": ex["cace"] * 100, "format": "num",
         "ci_low": ex["cace_ci"][0] * 100, "ci_high": ex["cace_ci"][1] * 100},
        {"section": "Exposure", "metric": "conversion", "kpi": "naive exposed-unexposed (pp)",
         "value": ex["naive_diff"] * 100, "format": "num"},
        {"section": "Exposure", "metric": "conversion", "kpi": "exposure rate", "value": ex["compliance_rate"], "format": "pct"},
        {"section": "Trust", "metric": "all", "kpi": "SRM p-value", "value": m["srm"]["p_value"], "format": "num"},
        {"section": "Trust", "metric": "all", "kpi": "users", "value": m["data_quality"]["n_rows"], "format": "int"},
    ]
    for metric, c in m["cuped"].items():
        rows.append({"section": "CUPED", "metric": metric, "kpi": "CI width reduction",
                     "value": c["ci_width_reduction"], "format": "pct"})
    d = m.get("decision_SIMULATED")
    if d:
        rows += [
            {"section": "Decision (SIMULATED)", "metric": "conversion", "kpi": "recommended % targeted",
             "value": d["recommended_frac"], "format": "pct"},
            {"section": "Decision (SIMULATED)", "metric": "conversion", "kpi": "% incremental captured",
             "value": d["share_of_incremental_captured"], "format": "pct",
             "ci_low": d["share_ci"][0], "ci_high": d["share_ci"][1]},
            {"section": "Decision (SIMULATED)", "metric": "conversion", "kpi": "efficiency vs everyone (x)",
             "value": d["efficiency_multiple"], "format": "num"},
        ]
    return pd.DataFrame(rows)


def export_tableau(sim: pd.DataFrame, marginal: pd.DataFrame) -> list[Path]:
    TABLEAU_DIR.mkdir(parents=True, exist_ok=True)
    out = []
    s = sim.copy()
    s["pct_targeted_label"] = (s.frac_targeted * 100).round().astype(int).astype(str) + "%"
    s["is_simulated"] = True
    out.append(TABLEAU_DIR / "budget_scenarios_SIMULATED.csv"); s.to_csv(out[-1], index=False)
    mg = marginal.copy(); mg["is_simulated"] = True
    out.append(TABLEAU_DIR / "marginal_deciles_SIMULATED.csv"); mg.to_csv(out[-1], index=False)
    out.append(TABLEAU_DIR / "kpis.csv"); kpi_table().to_csv(out[-1], index=False)
    return out
