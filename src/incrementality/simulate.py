"""Budget-scenario simulation (all outputs are SIMULATED on the held-out test set).

A targeting policy = "show ads to the top x% of users ranked by some score".
For each policy we measure, on held-out randomized data, the treatment-vs-control
lift among the users it would target, then scale to a campaign population.

Cost and value assumptions are parameters, not facts about Criteo's campaign.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def _sorted(y, t, score, seed):
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(score)), -np.asarray(score)))
    return np.asarray(y, dtype=np.float64)[order], np.asarray(t).astype(bool)[order]


def _policy_stats(y, t, w, ks):
    """Weighted uplift among the top-k rows (rows pre-sorted by score)."""
    wt, wc = w * t, w * ~t
    n_t, n_c = np.cumsum(wt)[ks - 1], np.cumsum(wc)[ks - 1]
    y_t, y_c = np.cumsum(y * wt)[ks - 1], np.cumsum(y * wc)[ks - 1]
    return y_t / n_t - y_c / n_c


def simulate_policies(y, t, scores: dict[str, np.ndarray], fracs, n_population: int,
                      cost_per_1000_targeted: float, value_per_conversion: float | None = None,
                      n_boot: int = 200, seed: int = 0) -> pd.DataFrame:
    """Evaluate each (policy, fraction) pair with Poisson-bootstrap 95% CIs.

    Columns
    -------
    uplift_rate                 conversion-rate lift among targeted users
    incr_per_1000_targeted      incremental conversions per 1,000 users targeted
    incr_conversions            projected incremental conversions at ``n_population``
    share_of_total_incremental  vs. targeting everyone
    cost                        targeted users * cost_per_1000_targeted / 1000
    cost_per_incr_conversion
    net_value                   incr_conversions * value - cost (if value given)
    """
    y = np.asarray(y)
    n = len(y)
    fracs = np.asarray(fracs, dtype=float)
    ks = np.maximum(1, np.round(fracs * n).astype(int))
    rng = np.random.default_rng(seed)
    boot_w = [rng.poisson(1.0, n).astype(np.float64) for _ in range(n_boot)]

    # Overall ATE (target everyone) is the denominator for "share of incremental".
    t_bool = np.asarray(t).astype(bool)
    ate = y[t_bool].mean() - y[~t_bool].mean()
    ate_boot = np.array([
        (y * w * t_bool).sum() / (w * t_bool).sum() - (y * w * ~t_bool).sum() / (w * ~t_bool).sum()
        for w in boot_w
    ])

    rows = []
    for name, score in scores.items():
        ys, ts = _sorted(y, t, score, seed)
        point = _policy_stats(ys, ts, np.ones(n), ks)
        # Re-draw the same weights per policy, aligned to the original row order.
        order = np.lexsort((np.random.default_rng(seed).random(n), -np.asarray(score)))
        boots = np.array([_policy_stats(ys, ts, w[order], ks) for w in boot_w])
        share_boot = boots * fracs / ate_boot[:, None]
        for j, f in enumerate(fracs):
            lo, hi = np.quantile(boots[:, j], [0.025, 0.975])
            s_lo, s_hi = np.quantile(share_boot[:, j], [0.025, 0.975])
            targeted = f * n_population
            incr = point[j] * targeted
            cost = targeted * cost_per_1000_targeted / 1000
            row = {
                "policy": name, "frac_targeted": f,
                "uplift_rate": point[j], "uplift_ci_low": lo, "uplift_ci_high": hi,
                "incr_per_1000_targeted": point[j] * 1000,
                "incr_per_1000_ci_low": lo * 1000, "incr_per_1000_ci_high": hi * 1000,
                "incr_conversions": incr,
                "incr_conversions_ci_low": lo * targeted, "incr_conversions_ci_high": hi * targeted,
                "share_of_total_incremental": point[j] * f / ate,
                "share_ci_low": s_lo, "share_ci_high": s_hi,
                "cost": cost,
                "cost_per_incr_conversion": cost / incr if incr > 0 else np.nan,
            }
            if value_per_conversion is not None:
                row["net_value"] = incr * value_per_conversion - cost
            rows.append(row)
    out = pd.DataFrame(rows)
    out.attrs["ate_test"] = ate
    return out
