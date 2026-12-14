import numpy as np
import pytest
from statsmodels.stats.proportion import proportions_ztest

from incrementality import stats as S


def test_ztest_matches_statsmodels():
    r = S.two_prop_lift(36711, 11882655, 4063, 2096937)
    z, p = proportions_ztest([36711, 4063], [11882655, 2096937])
    assert r.z == pytest.approx(z, rel=1e-9)
    assert r.p_value == pytest.approx(p, rel=1e-6, abs=1e-300)


def test_relative_ci_contains_point_and_is_asymmetric():
    r = S.two_prop_lift(120, 10_000, 100, 10_000)
    assert r.rel_ci_low < r.rel_lift < r.rel_ci_high
    assert (r.rel_ci_high - r.rel_lift) > (r.rel_lift - r.rel_ci_low)  # log-scale interval


def test_ci_coverage_on_simulated_experiments():
    """95% CI should cover the true lift ~95% of the time."""
    rng = np.random.default_rng(1)
    p_c, p_t, n = 0.03, 0.036, 20_000
    covered = 0
    for _ in range(1000):
        r = S.two_prop_lift(rng.binomial(n, p_t), n, rng.binomial(n, p_c), n)
        covered += r.abs_ci_low <= p_t - p_c <= r.abs_ci_high
    assert 0.93 <= covered / 1000 <= 0.97


def test_srm_flags_bad_split_only():
    assert not S.srm_check(850_000, 150_000, 0.85)["srm_detected"]
    assert S.srm_check(850_000, 152_000, 0.85)["srm_detected"]


def test_mde_consistent_with_required_n():
    n = S.required_n_per_arm(0.05, 0.10)
    m = S.mde(0.05, n, n)
    assert m["mde_rel"] == pytest.approx(0.10, rel=0.05)


def test_cuped_unbiased_and_reduces_variance():
    rng = np.random.default_rng(0)
    n = 200_000
    x = rng.normal(size=n)
    t = rng.random(n) < 0.5
    y = 2.0 * x + 0.3 * t + rng.normal(size=n)
    r = S.cuped(y, t, x)
    assert r["cuped_ate"] == pytest.approx(0.3, abs=4 * r["cuped_se"])
    assert r["variance_reduction"] > 0.7  # rho^2 = 4/5


def test_wald_cace_recovers_complier_effect():
    rng = np.random.default_rng(0)
    n = 400_000
    t = rng.random(n) < 0.8
    complier = rng.random(n) < 0.1
    d = t & complier                    # one-sided non-compliance
    base = np.where(complier, 0.05, 0.01)   # compliers differ at baseline (selection)
    y = rng.random(n) < base + 0.02 * d     # true effect on exposed = 2pp
    r = S.wald_cace(y, t, d)
    assert r["cace"] == pytest.approx(0.02, abs=3 * r["cace_se"])
    naive = S.naive_exposed_vs_unexposed(y, d)
    assert naive["naive_diff"] > r["cace"] + 0.02  # naive is biased upward


def test_poisson_bootstrap_ci_brackets_mean():
    rng = np.random.default_rng(0)
    y = rng.normal(5, 1, 50_000)
    lo, hi, _ = S.poisson_bootstrap(lambda w: np.average(y, weights=w), len(y), n_boot=200)
    assert lo < 5 < hi and hi - lo < 0.05


def test_heterogeneity_test_detects_only_real_differences():
    rng = np.random.default_rng(0)
    base = np.array([0.02, 0.01, 0.005, 0.002])
    n = np.full(4, 400_000)
    same = S.relative_lift_heterogeneity(rng.binomial(n, base * 1.5), n, rng.binomial(n, base), n)
    diff = S.relative_lift_heterogeneity(rng.binomial(n, base * [2.0, 1.5, 1.1, 1.0]), n, rng.binomial(n, base), n)
    assert same["p_value"] > 0.01 and diff["p_value"] < 1e-6
    assert same["pooled_rel_lift"] == pytest.approx(0.5, abs=0.1)
