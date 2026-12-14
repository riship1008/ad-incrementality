"""Uplift modeling: who is *persuadable* by an ad, not just who will convert.

Learners
--------
* ``TLearner``   two classifiers, one trained on treated users and one on control;
                 predicted uplift = P(y | X, ad) - P(y | X, no ad).
* ``SLearner``   one classifier with the treatment flag as a feature; uplift is the
                 difference between predictions with the flag set to 1 and 0.
* ``XLearner``   Kuenzel et al. (2019): T-learner outcome models, then regress the
                 imputed individual effects in each arm and blend them by the
                 assignment propensity (known here: 85% treated).
* ``ClassTransformation`` regress the transformed outcome
                 Z = y*t/p - y*(1-t)/(1-p), whose expectation given X is the uplift
                 (Athey & Imbens 2016; corrected for the unequal 85/15 split).
* ``ResponseModel`` the common-but-wrong baseline: rank users by P(y | X, ad),
                 i.e. "most likely to convert", which ignores what happens without ads.

Evaluation
----------
Uplift cannot be observed per user (nobody is both shown and not shown an ad), so
models are scored on groups: rank users by score, then at each cutoff compare the
treated and control users above it. That gives the uplift and Qini curves.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, HistGradientBoostingRegressor

from .stats import two_prop_lift

DEFAULT_PARAMS = dict(
    learning_rate=0.1, max_iter=300, max_leaf_nodes=31, min_samples_leaf=200,
    l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
    n_iter_no_change=20, random_state=42,
)


def _clf(**overrides) -> HistGradientBoostingClassifier:
    return HistGradientBoostingClassifier(**{**DEFAULT_PARAMS, **overrides})


class TLearner:
    def __init__(self, **params):
        self.model_t = _clf(**params)
        self.model_c = _clf(**params)

    def fit(self, X, y, t):
        t = np.asarray(t).astype(bool)
        self.model_t.fit(X[t], y[t])
        self.model_c.fit(X[~t], y[~t])
        return self

    def predict_outcomes(self, X) -> tuple[np.ndarray, np.ndarray]:
        return self.model_t.predict_proba(X)[:, 1], self.model_c.predict_proba(X)[:, 1]

    def predict(self, X) -> np.ndarray:
        p1, p0 = self.predict_outcomes(X)
        return p1 - p0


class SLearner:
    def __init__(self, **params):
        self.model = _clf(**params)

    @staticmethod
    def _with_t(X, value):
        X = np.asarray(X)
        return np.column_stack([X, np.full(len(X), value, dtype=X.dtype)])

    def fit(self, X, y, t):
        self.model.fit(np.column_stack([np.asarray(X), np.asarray(t)]), y)
        return self

    def predict(self, X) -> np.ndarray:
        return (self.model.predict_proba(self._with_t(X, 1))[:, 1]
                - self.model.predict_proba(self._with_t(X, 0))[:, 1])


def _reg(**overrides) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(**{**DEFAULT_PARAMS, **overrides})


class XLearner:
    """X-learner with a constant (randomized) propensity."""

    def __init__(self, propensity: float | None = None, **params):
        self.propensity = propensity
        self.outcome = TLearner(**params)
        self.tau_t = _reg(**params)   # fit on treated users:  y - mu0(x)
        self.tau_c = _reg(**params)   # fit on control users:  mu1(x) - y

    def fit(self, X, y, t):
        t = np.asarray(t).astype(bool)
        y = np.asarray(y, dtype=np.float64)
        if self.propensity is None:
            self.propensity = float(t.mean())
        self.outcome.fit(X, y, t)
        mu1, mu0 = self.outcome.predict_outcomes(X)
        self.tau_t.fit(X[t], y[t] - mu0[t])
        self.tau_c.fit(X[~t], mu1[~t] - y[~t])
        return self

    def predict(self, X) -> np.ndarray:
        g = self.propensity
        # weight the estimate learned from the *smaller* arm less: tau = g*tau_c + (1-g)*tau_t
        return g * self.tau_c.predict(X) + (1 - g) * self.tau_t.predict(X)


class ClassTransformation:
    """Single regressor on the transformed outcome Z; E[Z | X] = uplift(X)."""

    def __init__(self, propensity: float | None = None, **params):
        self.propensity = propensity
        self.model = _reg(**params)

    @staticmethod
    def transform(y, t, p: float) -> np.ndarray:
        y = np.asarray(y, dtype=np.float64)
        t = np.asarray(t).astype(bool)
        return np.where(t, y / p, -y / (1 - p))

    def fit(self, X, y, t):
        t = np.asarray(t).astype(bool)
        if self.propensity is None:
            self.propensity = float(t.mean())
        self.model.fit(X, self.transform(y, t, self.propensity))
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict(X)


class ResponseModel:
    """Rank by probability of converting when shown an ad (treated users only)."""

    def __init__(self, **params):
        self.model = _clf(**params)

    def fit(self, X, y, t):
        t = np.asarray(t).astype(bool)
        self.model.fit(X[t], y[t])
        return self

    def predict(self, X) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]


# --------------------------------------------------------------------------- #
# Curves
# --------------------------------------------------------------------------- #
def uplift_curve(y, t, score, n_points: int = 100, seed: int = 0) -> pd.DataFrame:
    """Cumulative incremental outcomes when targeting the top-x fraction by ``score``.

    For the top-k users: incremental = Y_t(k) - Y_c(k) * N_t(k) / N_c(k)
    (Qini definition: control outcomes rescaled to the treated count), and
    ``uplift_curve_incremental`` = (rate_t(k) - rate_c(k)) * k, which scales the
    lift to everyone targeted. Both are reported as a share of the full-population
    total so curves from different models are directly comparable; random
    targeting is the diagonal y = x for the uplift curve.
    Ties are broken randomly so constant scores behave like random targeting.
    """
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t).astype(bool)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(score)), -np.asarray(score)))
    y, t = y[order], t[order]

    n_t = np.cumsum(t)
    n_c = np.cumsum(~t)
    y_t = np.cumsum(y * t)
    y_c = np.cumsum(y * ~t)

    n = len(y)
    idx = np.unique(np.linspace(0, n - 1, n_points + 1)[1:].astype(int))
    nt, nc, yt, yc = n_t[idx], n_c[idx], y_t[idx], y_c[idx]
    with np.errstate(divide="ignore", invalid="ignore"):
        rate_t, rate_c = yt / nt, yc / nc
        qini = yt - yc * nt / nc
        uplift_inc = (rate_t - rate_c) * (idx + 1)
    total_uplift_inc = uplift_inc[-1]
    total_qini = qini[-1]
    frac = (idx + 1) / n
    out = pd.DataFrame({
        "frac_targeted": np.concatenate([[0.0], frac]),
        "uplift_in_segment": np.concatenate([[np.nan], rate_t - rate_c]),
        "incremental": np.concatenate([[0.0], uplift_inc]),
        "incremental_share": np.concatenate([[0.0], uplift_inc / total_uplift_inc]),
        "qini": np.concatenate([[0.0], qini]),
        "qini_share": np.concatenate([[0.0], qini / total_qini]),
    })
    return out


def auuc_score(curve: pd.DataFrame, col: str = "incremental_share") -> float:
    """Area between the model's normalised curve and the random-targeting diagonal.

    0 = no better than random; positive = better. (Normalised Qini/AUUC coefficient.)
    """
    x, yv = curve["frac_targeted"].to_numpy(), curve[col].to_numpy()
    return float(np.trapezoid(yv, x) - 0.5)


def uplift_by_bin(y, t, score, n_bins: int = 10, metric: str = "", seed: int = 0) -> pd.DataFrame:
    """Observed treatment-vs-control lift within each score bin (bin 1 = highest score).

    The calibration check for an uplift model: if the ranking is real, observed
    lift should fall from bin 1 to bin 10, and should line up with mean predicted uplift.
    """
    y = np.asarray(y)
    t = np.asarray(t).astype(bool)
    score = np.asarray(score)
    # Ties broken at random: raw logs are often ordered (e.g. by arm), so ordering
    # tied scores by row position could put all control users in one bin.
    order = np.lexsort((np.random.default_rng(seed).random(len(score)), -score))
    ranks = np.empty(len(score), dtype=np.int64)
    ranks[order] = np.arange(1, len(score) + 1)
    bins = np.ceil(ranks / len(score) * n_bins).astype(int)
    rows = []
    for b in range(1, n_bins + 1):
        m = bins == b
        r = two_prop_lift(int(y[m & t].sum()), int((m & t).sum()),
                          int(y[m & ~t].sum()), int((m & ~t).sum()), metric)
        rows.append({"bin": b, "n": int(m.sum()), "mean_score": float(score[m].mean()),
                     "rate_treatment": r.rate_treatment, "rate_control": r.rate_control,
                     "observed_uplift": r.abs_lift, "ci_low": r.abs_ci_low,
                     "ci_high": r.abs_ci_high, "p_value": r.p_value})
    return pd.DataFrame(rows)


def auuc_bootstrap(y, t, score, n_boot: int = 100, n_points: int = 100, seed: int = 0):
    """AUUC (normalised, vs random) with a Poisson-bootstrap 95% CI.

    Rows are sorted once; each replicate only re-weights the cumulative sums,
    so 100 replicates on 4M rows take seconds rather than minutes.
    """
    y = np.asarray(y, dtype=np.float64)
    t = np.asarray(t).astype(bool)
    rng = np.random.default_rng(seed)
    order = np.lexsort((rng.random(len(score)), -np.asarray(score)))
    y, t = y[order], t[order]
    n = len(y)
    idx = np.unique(np.linspace(0, n - 1, n_points + 1)[1:].astype(int))
    x = np.concatenate([[0.0], (idx + 1) / n])

    def area(w):
        wt, wc = w * t, w * ~t
        nt, nc = np.cumsum(wt)[idx], np.cumsum(wc)[idx]
        yt, yc = np.cumsum(y * wt)[idx], np.cumsum(y * wc)[idx]
        inc = (yt / nt - yc / nc) * np.cumsum(w)[idx]
        share = np.concatenate([[0.0], inc / inc[-1]])
        return np.trapezoid(share, x) - 0.5

    point = area(np.ones(n))
    draws = np.array([area(rng.poisson(1.0, n).astype(np.float64)) for _ in range(n_boot)])
    lo, hi = np.quantile(draws, [0.025, 0.975])
    return float(point), float(lo), float(hi)
