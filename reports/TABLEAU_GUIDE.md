# Tableau Public dashboard: build guide (~60 min)

All data comes from `reports/tableau/` (written by notebooks 02–04). Tableau Public is free: install it, sign in, build, then **File → Save to Tableau Public**. Paste the public URL into the README.

## Data sources

| File | Grain | Used for |
|---|---|---|
| `kpis.csv` | one row per KPI | headline tiles |
| `lift_by_propensity_decile.csv` | one row per baseline-propensity decile | "Lift by segment" |
| `uplift_curves.csv` | one row per (policy, % targeted) point | uplift curve |
| `decile_comparison.csv` | one row per score decile | persuadable vs. likely-to-convert |
| `budget_scenarios_SIMULATED.csv` | one row per (policy, % targeted) | budget scenarios |
| `marginal_deciles_SIMULATED.csv` | one row per uplift decile | stopping rule |

Connect each file as a separate data source (Text file). There are no joins.

## Color rules (keep these consistent across every sheet)
- uplift (T-learner) = `#257de0` (blue), response model = `#f47230` (orange), random = `#8a8a8a` (gray, dashed)
- Single-series bars use blue. Text stays dark gray, never series-colored.

## Sheets

1. **KPI tiles** (`kpis.csv`). Filter `kpi` to: relative lift (conversion), relative lift (visit), CACE (pp), SRM p-value,
   % incremental captured. Use Text marks: `value` formatted per `format`. Add a subtitle: "Randomized experiment, 13.98M users."
2. **Lift by segment** (`lift_by_propensity_decile.csv`). Columns = `segment` (D1…D10), Rows = `observed_uplift` × 100.
   Add a reference band from `ci_low` to `ci_high` per cell (or use a dual mark with error-bar shapes). Title: *Conversion lift by
   baseline-propensity decile*.
3. **Uplift curve** (`uplift_curves.csv`). Columns = `frac_targeted` × 100, Rows = `incremental_share` × 100, Color = `policy`,
   Line marks. Make the random line dashed. Add a reference line at x = recommended % (from `kpis.csv`).
   Title: *Incremental conversions captured vs. users targeted*.
4. **Persuadable vs. likely** (`decile_comparison.csv`). Pivot `uplift_model_observed_lift_pp` and
   `response_model_observed_lift_pp` (Measure Names). Columns = `decile`, side-by-side bars, colored blue/orange.
   Title: *Observed lift by score decile: uplift model vs. response model*.
5. **Budget scenarios** (`budget_scenarios_SIMULATED.csv`). Columns = `pct_targeted_label`, Rows = `incr_per_1000_targeted`,
   Color = `policy`, side-by-side bars. Tooltip: share_of_total_incremental, cost_per_incr_conversion, CI columns.
   Add a parameter **"Cost per 1,000 users ($)"** (default 10) and a calculated field
   `[Cost per 1,000 users] / [incr_per_1000_targeted]` labeled "Break-even $ per conversion". Viewers can then change the
   cost assumption live, which is the most interactive part of the dashboard.
   **Title must include "SIMULATED".**

## Dashboard layout (1200 × 900, "Automatic" for phone)
```
┌────────────────────────────────────────────────────────────┐
│ Title: Do ads cause conversions, and who should we target?  │
│ Subtitle: Criteo randomized experiment · 13.98M users       │
├──────────┬──────────┬──────────┬──────────┬────────────────┤
│ Conv lift│ Visit lift│ CACE    │ SRM p    │ Rec: top X%     │  ← KPI tiles
├──────────┴──────────┴──────────┴──────────┴────────────────┤
│ Uplift curve (left 60%)        │ Persuadable vs likely (40%) │
├────────────────────────────────┼────────────────────────────┤
│ Budget scenarios SIMULATED     │ Lift by segment             │
├────────────────────────────────────────────────────────────┤
│ Footnote: scenario figures are simulated on a held-out      │
│ test set; costs are assumptions. Source: github.com/…       │
└────────────────────────────────────────────────────────────┘
```
Add a **policy** filter (applied to sheets 3 and 5) at the top so viewers can toggle policies without the colors changing.
