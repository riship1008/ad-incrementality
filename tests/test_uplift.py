import numpy as np
import pytest

from incrementality.simulate import simulate_policies
from incrementality.uplift import (ClassTransformation, TLearner, XLearner, auuc_score,
                                   uplift_by_bin, uplift_curve)


@pytest.fixture(scope="module")
def synthetic():
    """Users with x0 > 0 are persuadable (+4pp); x1 drives baseline conversion only."""
    rng = np.random.default_rng(0)
    n = 120_000
    X = rng.normal(size=(n, 3)).astype(np.float32)
    t = rng.random(n) < 0.7
    tau = np.where(X[:, 0] > 0, 0.04, 0.0)
    base = 0.02 + 0.03 * (X[:, 1] > 0)
    y = (rng.random(n) < base + tau * t).astype(np.int8)
    return X, y, t, tau, base


def test_oracle_beats_random(synthetic):
    X, y, t, tau, base = synthetic
    oracle = auuc_score(uplift_curve(y, t, tau))
    rand = auuc_score(uplift_curve(y, t, np.zeros(len(y))))
    assert oracle > 0.15
    assert abs(rand) < 0.05


def test_curve_endpoints(synthetic):
    X, y, t, tau, _ = synthetic
    c = uplift_curve(y, t, tau)
    assert c["incremental_share"].iloc[0] == 0
    assert c["incremental_share"].iloc[-1] == pytest.approx(1.0)


def test_tlearner_finds_persuadables_not_likely_converters(synthetic):
    X, y, t, tau, base = synthetic
    m = TLearner(max_iter=100).fit(X, y, t)
    s = m.predict(X)
    assert s[X[:, 0] > 0].mean() > s[X[:, 0] <= 0].mean() + 0.02
    # response-style ranking (baseline propensity) does far worse than T-learner
    assert auuc_score(uplift_curve(y, t, s)) > auuc_score(uplift_curve(y, t, base)) + 0.1


def test_uplift_by_bin_monotone_for_oracle(synthetic):
    X, y, t, tau, _ = synthetic
    b = uplift_by_bin(y, t, tau, n_bins=4)
    assert b["observed_uplift"].iloc[0] > b["observed_uplift"].iloc[-1] + 0.02


def test_simulation_share_is_one_when_targeting_everyone(synthetic):
    X, y, t, tau, _ = synthetic
    sim = simulate_policies(y, t, {"oracle": tau}, [0.5, 1.0], n_population=1_000_000,
                            cost_per_1000_targeted=5.0, n_boot=20)
    full = sim[sim.frac_targeted == 1.0].iloc[0]
    assert full.share_of_total_incremental == pytest.approx(1.0)
    half = sim[sim.frac_targeted == 0.5].iloc[0]
    assert half.share_of_total_incremental > 0.9   # all uplift lives in the top half


def test_uplift_by_bin_ties_do_not_follow_row_order():
    """Regression: an arm-sorted log with tied scores must still give mixed bins."""
    n = 10_000
    t = np.r_[np.zeros(1500, bool), np.ones(8500, bool)]   # file sorted by arm
    y = np.zeros(n, np.int8); y[::50] = 1
    b = uplift_by_bin(y, t, np.zeros(n), n_bins=10)        # all scores tied
    assert b["rate_control"].notna().all()
    assert b["n"].min() == 1000


@pytest.mark.parametrize("cls", [XLearner, ClassTransformation])
def test_other_learners_find_persuadables(synthetic, cls):
    X, y, t, tau, base = synthetic
    s = cls(max_iter=100).fit(X, y, t).predict(X)
    assert s[X[:, 0] > 0].mean() > s[X[:, 0] <= 0].mean() + 0.02
    assert auuc_score(uplift_curve(y, t, s)) > auuc_score(uplift_curve(y, t, np.zeros(len(y)))) + 0.15


def test_class_transformation_target_is_unbiased():
    """E[Z] equals the true ATE under an unequal split."""
    rng = np.random.default_rng(1)
    n, p = 2_000_000, 0.85
    t = rng.random(n) < p
    y = (rng.random(n) < 0.03 + 0.02 * t).astype(np.int8)
    z = ClassTransformation.transform(y, t, p)
    assert z.mean() == pytest.approx(0.02, abs=0.002)
