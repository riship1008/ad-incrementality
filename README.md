# Ad Incrementality & Targeting Analysis

**Do ads *cause* conversions, and if we can only pay to reach some users, which ones?**
A randomized-experiment readout and targeting decision on **13,979,592 users** from Criteo's ad holdout test.

`BigQuery SQL` · `DuckDB` · `Python (pandas, SciPy, statsmodels, scikit-learn)` · `Tableau Public` · `pytest`

---

## Recommendation

> **Keep the campaign. It causes a +59% lift in conversions. But stop paying to reach everyone: target the top 40% of users ranked
> by predicted conversion propensity.** In a simulation on 4.2M held-out users, that keeps **95%** (95% CI 93–97%) of incremental
> conversions for **40%** of the targeting spend, which is **2.4×** the incremental conversions per dollar. Cost per incremental conversion falls from
> **$8.68 to $3.67** at an assumed $10 per 1,000 users. *(Scenario figures are SIMULATED; see [Limitations](#limitations).)*

| | Result | Evidence |
|---|---|---|
| Did ads work? | **Yes.** Conversion **+59.4%** (95% CI +54.4% to +64.7%), visits **+27.1%** (+26.2% to +28.0%) | two-proportion z-test, z = 28.5 / 65.2 |
| Can we trust the test? | **Yes.** Split = 85.00/15.00 as designed; holdout never exposed | SRM χ² p = 0.999 |
| Effect on users who actually saw an ad | **+3.20 pp** conversion (95% CI 3.01–3.38) | IV / Wald estimator (only 3.6% of treated users were exposed) |
| What the naive analysis would have said | +5.25 pp: **1.64× too high** | exposed vs. unexposed is confounded by auction selection |
| Who to target | Rank by **conversion propensity**. It beat 3 uplift learners on held-out data | AUUC 0.40 vs. 0.28–0.35 |
| Why not an uplift model? | The ad effect is **multiplicative** (~+45% for every segment), so the highest-propensity users are also the most persuadable | Cochran's Q p = 0.28 |

![Simulated budget scenarios](reports/figures/08_budget_scenarios.png)

**Dashboard:** **[Interactive Tableau Public dashboard](https://public.tableau.com/app/profile/rishi.patel5290/viz/AdIncrementalityandTargetingCriteoUplift13_9Musers/Doadscauseconversionsandwhoshouldwetarget)** (build steps: [`reports/TABLEAU_GUIDE.md`](reports/TABLEAU_GUIDE.md))

---

## 1 · The question
Ads cost money per user reached. Some of the users who convert after seeing an ad would have converted anyway. **Incrementality** is
the part of conversions the ad *caused*. Two decisions depend on it:
1. **Is the campaign worth running at all?** → experiment readout
2. **If budget is limited, whom should we pay to reach?** → targeting model and budget simulation

## 2 · Data
[Criteo Uplift Prediction Dataset v2.1](https://ailab.criteo.com/criteo-uplift-prediction-dataset/) (Diemert et al., AdKDD 2018):
13,979,592 users, 12 anonymized pre-treatment features, a randomized `treatment` flag (85% eligible for ads / 15% held out),
`exposure` (actually shown an ad), and `visit` / `conversion` outcomes.

**What makes it hard:** conversion is rare (0.29%), the arms are imbalanced (85/15), only 3.6% of treated users were ever exposed,
and features are anonymized. Two things I found that the documentation doesn't mention:
- **The file is ordered by arm.** The first 30% of rows are 100% treatment. `head()` sampling, positional splits, or tie-breaking by
  row order would silently remove the control group. I hit this as a real bug (a decile with zero control users), fixed it with
  random tie-breaking, and added a regression test.
- **1.26M exact-duplicate rows (9.0%)**. The raw share looks lopsided (17.9% of treatment rows vs. 4.5% of control), but that's an
  arm-size artifact: identical rows collide more often in the 5.7× larger arm. Downsampled to equal size, the shares match (4.4% vs. 4.5%),
  so duplicates reflect coarse features, not a logging fault in one arm, and were kept.

## 3 · Method

| Phase | What | Where |
|---|---|---|
| Data quality | nulls, label domains, duplicates (and their balance by arm), funnel logic, holdout integrity, row order | [`sql/01_quality_checks.sql`](sql/01_quality_checks.sql), [`01_data_quality`](notebooks/01_data_quality.ipynb) |
| Trust | sample ratio mismatch χ² test against the designed 85/15 split | [`sql/02_srm.sql`](sql/02_srm.sql) |
| Readout | lift, 95% CI (absolute: Wald; relative: delta method on log ratio), pooled two-proportion z-test. **SQL and Python results asserted equal** | [`sql/03_readout.sql`](sql/03_readout.sql), [`02_experiment_readout`](notebooks/02_experiment_readout.ipynb) |
| Power | minimum detectable effect at this sample size and at a "typical" 1M-user test | `stats.mde` |
| Variance reduction | **CUPED** with a cross-fitted model prediction as the covariate (CUPAC) | `stats.cuped` |
| Non-compliance | ITT vs. **complier average causal effect** (Wald/IV: assignment instruments exposure) vs. naive comparison | [`sql/04_exposure.sql`](sql/04_exposure.sql), `stats.wald_cace` |
| Targeting | T-learner (conversion), T-learner (visit as a denser proxy), S-learner, response model, random. 60/10/30 split; **policy chosen on validation**, reported on test; AUUC with Poisson-bootstrap CIs; decile calibration | [`03_uplift_modeling`](notebooks/03_uplift_modeling.ipynb) |
| Decision | budget scenarios at 5–100% targeted, incremental conversions per 1,000, share captured, cost per incremental conversion, bootstrap CIs, **marginal-decile stopping rule** | [`04_budget_simulation`](notebooks/04_budget_simulation.ipynb) |

All SQL is **BigQuery Standard SQL**. The full 13.98M-row table is loaded in BigQuery ([`scripts/load_bigquery.sh`](scripts/load_bigquery.sh)),
and every query was run there ([`reports/bigquery_outputs/`](reports/bigquery_outputs/)). The same files run locally in DuckDB, so the
pipeline also reproduces offline. **All 10 shared queries return identical results in both engines** (max relative difference ~1e-11, float rounding).
Running on BigQuery also caught one portability bug: a window `PARTITION BY` over FLOAT64 columns, which DuckDB allows and BigQuery rejects;
it is now a `GROUP BY` that is valid in both.

## 4 · Results

### 4.1 The campaign works
![Readout](reports/figures/01_readout.png)

| Metric | Control | Treatment | Abs. lift | Rel. lift (95% CI) | p |
|---|---|---|---|---|---|
| Visit | 3.820% | 4.854% | +1.03 pp | **+27.1%** (+26.2%, +28.0%) | < 1e-100 |
| Conversion | 0.194% | 0.309% | +0.115 pp | **+59.4%** (+54.4%, +64.7%) | < 1e-100 |

- **Power:** at full scale the test detects a 4.8% relative conversion lift (80% power). A 1M-user test could only detect 17.8%.
  Rare outcomes need large experiments.
- **CUPED** cut the visit CI width by **16.8%**, which is the same precision as ~31% more traffic. For conversion it cut only 3.7%,
  because the features predict rare conversions weakly. That's worth knowing before relying on CUPED to shorten conversion-metric tests.
- **SRM:** χ² ≈ 2×10⁻⁶, p = 0.999. That is *too* perfect for live randomization and most likely reflects Criteo subsampling the public release to an exact ratio.
  It means the check can't catch upstream assignment issues in this particular dataset.

### 4.2 Effect on exposed users, and why the naive comparison fails
![Exposure](reports/figures/02_exposure_itt_cace_naive.png)

Only **3.6%** of treated users were ever shown an ad, so the per-eligible-user effect (ITT, +0.115 pp) is diluted. Dividing by the
exposure rate (IV/Wald) gives the effect on users the campaign actually reached: **+3.20 pp**. The tempting "exposed vs. unexposed"
comparison gives +5.25 pp, overstating it by **1.64×**. The tell: treated-but-*unexposed* users convert **less** than control users (0.119% vs.
0.194%). The ad auction picks high-intent users, so exposure is self-selected and only the randomized comparison is causal.

### 4.3 Who to target: the textbook answer was wrong here
![Uplift curve](reports/figures/04_uplift_curve.png)

| Model (held-out test, 4.2M users) | AUUC conversion (95% CI) |
|---|---|
| **Response model**, P(convert \| ad) | **0.396** (0.378–0.416) |
| T-learner, trained on visit | 0.353 (0.309–0.395) |
| S-learner, conversion | 0.339 (0.309–0.364) |
| T-learner, conversion (planned primary) | 0.279 (0.237–0.317) |
| Random | −0.017 (−0.051–0.013) |

I expected the uplift learners to win, as the "likely to convert ≠ persuadable" argument predicts. **They didn't, and the analysis explains why:**

1. **Per user, the argument holds.** In the response model's top decile, **69%** of treated conversions would have happened without
   ads (control rate 1.80% vs. treated 2.62%). Most of those users are "sure things".
2. **At the ranking level, it doesn't.** Relative lift is statistically the same in every segment, about **+45%** (Cochran's Q p = 0.28,
   I² = 18%). A multiplicative effect means *absolute* uplift ∝ baseline propensity, so the likeliest converters also contribute the most
   incremental conversions. The two rankings share **90%** of their top-20% users.
3. **Uplift learners pay a variance cost.** A T-learner's score is a difference of two models, and the control model learns from only
   **2,438** training conversions. When the true uplift ranking ≈ the propensity ranking, the single lower-variance model wins.

![Multiplicative effect](reports/figures/06_multiplicative_effect.png)

**Takeaway:** choose the targeting model with an uplift curve on randomized hold-out data, not by model type. An uplift
model is the right *evaluation* framework even when it isn't the right *scoring* model.

### 4.4 The budget decision (SIMULATED)

| Policy (SIMULATED) | Top 10% | Top 20% | Top 30% | Top 40% |
|---|---|---|---|---|
| Response model: % of incremental conversions captured | 71% | 83% | 90% | **95%** |
| Best uplift learner (S-learner) | 65% | 78% | 84% | 87% |
| Random | 9% | 19% | 28% | 35% |

**Stopping rule (assumption-free):** extend targeting one decile at a time while that decile's *own* lift is significantly > 0. The
response ranking clears that bar for 4 consecutive deciles → **top 40%**. Under an assumed $10 per 1,000 users, that projects to ~15.2k of
~16.1k incremental conversions for $55.9k instead of $139.8k (all SIMULATED).

![Incremental per 1,000](reports/figures/09_incr_per_1000.png)

## 5 · Limitations
- **Simulated economics.** Scenario results replay held-out randomized data and scale linearly to the campaign. Costs are an assumption
  (break-even tables are in notebook 04), and real auctions price high-intent users higher, which would narrow the 2.4× gap.
- **One campaign, one period.** The multiplicative-effect finding is specific to this campaign. Uplift learners may win where ads
  change *who* converts, not just *how many* (e.g. awareness campaigns). The evaluation framework transfers; the model choice may not.
- **Anonymized features.** Segments are defined by model score only, with no demographic interpretation.
- **Exposure is post-assignment.** The CACE applies to "compliers" (users the auction would reach). It is not the effect on any random user.
- **Bottom-decile anomaly.** Every model's *lowest* decile shows slightly more lift than deciles 5–9: a cluster the models mis-rank.
  It's small (it doesn't change the decision) but would be the next thing to investigate.
- **Public data quirks:** a likely exact-ratio subsample (uninformative SRM) and 9% duplicate rows.

## 6 · Reproduce
```bash
make setup     # venv + dependencies
make all       # download (~300 MB) → Parquet → tests → SQL → 4 notebooks (~30 min, 8 GB RAM laptop)
# optional: run the SQL in BigQuery
PROJECT=<your-gcp-project> ./scripts/load_bigquery.sh
```
Every number above is written by the notebook cell that computes it to [`reports/metrics.json`](reports/metrics.json).

```
sql/                 BigQuery-dialect SQL (quality, SRM, readout, exposure)
src/incrementality/  stats.py · uplift.py · simulate.py · data.py · sql.py · export.py · viz.py
notebooks/           01 data quality → 02 readout → 03 targeting models → 04 budget decision
tests/               18 unit tests: stats match statsmodels, CI coverage, known-effect recovery, regression tests
reports/             figures/, tableau/ extracts, metrics.json, TABLEAU_GUIDE.md, interview_prep.md
```
