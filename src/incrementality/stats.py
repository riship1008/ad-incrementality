"""Experiment-readout statistics.

Every function takes plain counts or numpy arrays so the same logic can be
checked against SQL aggregates and unit-tested against statsmodels.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass

import numpy as np
from scipy import stats

Z_95 = stats.norm.ppf(0.975)


# --------------------------------------------------------------------------- #
# Two-proportion readout
# --------------------------------------------------------------------------- #
@dataclass
class LiftResult:
    metric: str
    n_treatment: int
    n_control: int
    rate_treatment: float
    rate_control: float
    abs_lift: float          # percentage points as a fraction (0.001 = 0.1pp)
    abs_ci_low: float
    abs_ci_high: float
    rel_lift: float          # 0.10 = +10%
    rel_ci_low: float
    rel_ci_high: float
    z: float
    p_value: float

    def as_dict(self) -> dict:
        return asdict(self)


def two_prop_lift(x_t: int, n_t: int, x_c: int, n_c: int, metric: str = "",
                  alpha: float = 0.05) -> LiftResult:
    """Treatment-vs-control lift for a binary metric.

    * Hypothesis test: two-sided two-proportion z-test with pooled variance
      (identical to statsmodels ``proportions_ztest``).
    * Absolute-lift CI: Wald interval with unpooled variance.
    * Relative-lift CI: delta method on log(p_t / p_c), then exponentiated,
      so the interval is asymmetric and never crosses -100%.
    """
    z_crit = stats.norm.ppf(1 - alpha / 2)
    p_t, p_c = x_t / n_t, x_c / n_c
    diff = p_t - p_c

    p_pool = (x_t + x_c) / (n_t + n_c)
    se_pool = np.sqrt(p_pool * (1 - p_pool) * (1 / n_t + 1 / n_c))
    z = diff / se_pool
    p_value = 2 * stats.norm.sf(abs(z))

    se_diff = np.sqrt(p_t * (1 - p_t) / n_t + p_c * (1 - p_c) / n_c)
    se_log_ratio = np.sqrt((1 - p_t) / x_t + (1 - p_c) / x_c)
    log_ratio = np.log(p_t / p_c)

    return LiftResult(
        metric=metric, n_treatment=int(n_t), n_control=int(n_c),
        rate_treatment=p_t, rate_control=p_c,
        abs_lift=diff,
        abs_ci_low=diff - z_crit * se_diff, abs_ci_high=diff + z_crit * se_diff,
        rel_lift=p_t / p_c - 1,
        rel_ci_low=np.exp(log_ratio - z_crit * se_log_ratio) - 1,
        rel_ci_high=np.exp(log_ratio + z_crit * se_log_ratio) - 1,
        z=float(z), p_value=float(p_value),
    )


def lift_from_arrays(y: np.ndarray, t: np.ndarray, metric: str = "") -> LiftResult:
    t = t.astype(bool)
    return two_prop_lift(int(y[t].sum()), int(t.sum()), int(y[~t].sum()), int((~t).sum()), metric)


# --------------------------------------------------------------------------- #
# Sample ratio mismatch
# --------------------------------------------------------------------------- #
def srm_check(n_t: int, n_c: int, expected_treatment_share: float) -> dict:
    """Chi-square goodness-of-fit of the observed split vs the intended split.

    Industry convention: flag SRM when p < 0.001 (the test is run on every
    experiment, so a strict threshold keeps false alarms rare).
    """
    n = n_t + n_c
    expected = np.array([n * expected_treatment_share, n * (1 - expected_treatment_share)])
    chi2, p = stats.chisquare([n_t, n_c], expected)
    return {
        "n_treatment": int(n_t), "n_control": int(n_c),
        "observed_treatment_share": n_t / n,
        "expected_treatment_share": expected_treatment_share,
        "chi2": float(chi2), "p_value": float(p), "srm_detected": bool(p < 0.001),
    }


# --------------------------------------------------------------------------- #
# Power / minimum detectable effect
# --------------------------------------------------------------------------- #
def mde(p_c: float, n_t: int, n_c: int, alpha: float = 0.05, power: float = 0.80) -> dict:
    """Smallest absolute/relative lift detectable with the given sample sizes."""
    z = stats.norm.ppf(1 - alpha / 2) + stats.norm.ppf(power)
    se = np.sqrt(p_c * (1 - p_c) * (1 / n_t + 1 / n_c))
    return {"baseline_rate": p_c, "mde_abs": z * se, "mde_rel": z * se / p_c,
            "alpha": alpha, "power": power}


def required_n_per_arm(p_c: float, rel_lift: float, alpha: float = 0.05, power: float = 0.80) -> int:
    """Balanced-design sample size per arm to detect ``rel_lift`` on baseline ``p_c``."""
    p_t = p_c * (1 + rel_lift)
    z_a, z_b = stats.norm.ppf(1 - alpha / 2), stats.norm.ppf(power)
    p_bar = (p_c + p_t) / 2
    num = (z_a * np.sqrt(2 * p_bar * (1 - p_bar)) + z_b * np.sqrt(p_c * (1 - p_c) + p_t * (1 - p_t))) ** 2
    return int(np.ceil(num / (p_t - p_c) ** 2))


# --------------------------------------------------------------------------- #
# Variance reduction (CUPED with a model-based covariate)
# --------------------------------------------------------------------------- #
def _diff_in_means(y: np.ndarray, t: np.ndarray) -> tuple[float, float]:
    y1, y0 = y[t], y[~t]
    est = y1.mean() - y0.mean()
    se = np.sqrt(y1.var(ddof=1) / len(y1) + y0.var(ddof=1) / len(y0))
    return float(est), float(se)


def cuped(y: np.ndarray, t: np.ndarray, covariate: np.ndarray) -> dict:
    """CUPED adjustment (Deng et al., 2013).

    ``covariate`` must be unaffected by treatment. Here it is an out-of-fold
    prediction of the outcome from the 12 pre-treatment features, so it is a
    fixed function of X and treatment cannot move it (a.k.a. CUPAC).
    The estimator stays unbiased; only the variance shrinks by ~(1 - rho^2).
    """
    t = t.astype(bool)
    y = y.astype(np.float64)
    x = covariate.astype(np.float64)
    theta = np.cov(y, x, ddof=1)[0, 1] / x.var(ddof=1)
    y_adj = y - theta * (x - x.mean())

    raw_est, raw_se = _diff_in_means(y, t)
    adj_est, adj_se = _diff_in_means(y_adj, t)
    return {
        "theta": float(theta), "corr_y_covariate": float(np.corrcoef(y, x)[0, 1]),
        "raw_ate": raw_est, "raw_se": raw_se,
        "raw_ci": (raw_est - Z_95 * raw_se, raw_est + Z_95 * raw_se),
        "cuped_ate": adj_est, "cuped_se": adj_se,
        "cuped_ci": (adj_est - Z_95 * adj_se, adj_est + Z_95 * adj_se),
        "variance_reduction": 1 - (adj_se / raw_se) ** 2,
        "ci_width_reduction": 1 - adj_se / raw_se,
    }


# --------------------------------------------------------------------------- #
# Non-compliance: intent-to-treat vs effect on the exposed
# --------------------------------------------------------------------------- #
def wald_cace(y: np.ndarray, t: np.ndarray, d: np.ndarray) -> dict:
    """Complier average causal effect via the Wald / instrumental-variable estimator.

    Random assignment ``t`` is the instrument for actual exposure ``d``.
    CACE = ITT_y / ITT_d. With one-sided non-compliance (control can never be
    exposed) this equals the effect of treatment on the treated-and-exposed.
    SE uses the standard IV influence function: Var(y - CACE * d) / ITT_d^2.
    """
    t = t.astype(bool)
    y = y.astype(np.float64)
    d = d.astype(np.float64)
    itt_y, itt_y_se = _diff_in_means(y, t)
    itt_d, _ = _diff_in_means(d, t)
    cace = itt_y / itt_d
    resid = y - cace * d
    _, resid_se = _diff_in_means(resid, t)
    se = resid_se / itt_d
    return {
        "itt": itt_y, "itt_se": itt_y_se,
        "itt_ci": (itt_y - Z_95 * itt_y_se, itt_y + Z_95 * itt_y_se),
        "compliance_rate": itt_d,
        "exposure_rate_treatment": float(d[t].mean()), "exposure_rate_control": float(d[~t].mean()),
        "cace": cace, "cace_se": se, "cace_ci": (cace - Z_95 * se, cace + Z_95 * se),
    }


def naive_exposed_vs_unexposed(y: np.ndarray, d: np.ndarray) -> dict:
    """The *wrong* comparison: exposed users vs everyone else. Shown for contrast."""
    d = d.astype(bool)
    r1, r0 = float(y[d].mean()), float(y[~d].mean())
    return {"rate_exposed": r1, "rate_unexposed": r0, "naive_diff": r1 - r0,
            "naive_rel": r1 / r0 - 1}


# --------------------------------------------------------------------------- #
# Poisson bootstrap
# --------------------------------------------------------------------------- #
def poisson_bootstrap(stat_fn, n: int, n_boot: int = 200, seed: int = 0, alpha: float = 0.05):
    """Poisson bootstrap: each row gets an independent Poisson(1) weight.

    This is the bootstrap variant used for very large experiment logs
    (it parallelises and streams, unlike multinomial resampling).
    ``stat_fn(weights) -> float | np.ndarray``.
    Returns (low, high, draws).
    """
    rng = np.random.default_rng(seed)
    draws = np.array([stat_fn(rng.poisson(1.0, n).astype(np.float32)) for _ in range(n_boot)])
    lo, hi = np.quantile(draws, [alpha / 2, 1 - alpha / 2], axis=0)
    return lo, hi, draws


# --------------------------------------------------------------------------- #
# Is the *relative* lift the same across segments?
# --------------------------------------------------------------------------- #
def relative_lift_heterogeneity(x_t, n_t, x_c, n_c) -> dict:
    """Cochran's Q test that log(relative lift) is equal across segments.

    If relative lift is constant (a multiplicative ad effect), absolute uplift is
    proportional to baseline conversion propensity, so ranking users by propensity
    is already the optimal uplift ranking. Segments with zero conversions in an
    arm are dropped (log ratio undefined).
    """
    x_t, n_t, x_c, n_c = map(lambda a: np.asarray(a, dtype=float), (x_t, n_t, x_c, n_c))
    ok = (x_t > 0) & (x_c > 0)
    x_t, n_t, x_c, n_c = x_t[ok], n_t[ok], x_c[ok], n_c[ok]
    log_rr = np.log((x_t / n_t) / (x_c / n_c))
    var = (1 - x_t / n_t) / x_t + (1 - x_c / n_c) / x_c
    w = 1 / var
    pooled = np.sum(w * log_rr) / np.sum(w)
    q = float(np.sum(w * (log_rr - pooled) ** 2))
    df = int(ok.sum() - 1)
    i2 = max(0.0, (q - df) / q) if q > 0 else 0.0
    return {"pooled_rel_lift": float(np.exp(pooled) - 1), "cochran_q": q, "df": df,
            "p_value": float(stats.chi2.sf(q, df)), "i_squared": i2, "segments_used": int(ok.sum())}
