"""The literature methods in coverage/literature_baselines.py, on synthetic runs."""

import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
import literature_baselines as lit


def population(n=20_000, seed=0):
    """Outcomes and an informative but miscalibrated step-0 prediction."""
    rng = np.random.default_rng(seed)
    p = rng.beta(2, 2, n)
    y = (rng.random(n) < p).astype(float)
    return y, np.clip(0.2 + 0.6 * p, 0.01, 0.99)


@pytest.mark.parametrize("q", [0.1, 0.5])
def test_ppi_plus_and_its_stratified_form_are_unbiased_with_honest_intervals(q):
    y, f = population()
    rng = np.random.default_rng(1)
    idx = rng.integers(0, len(y), (3000, 500))
    est, var = lit.ppi_plus(y[idx], f[idx], lit.uniform_labels(idx.shape, q, rng))
    s_est, s_var, labelled = lit.stratified_ppi(y[idx], f[idx], q, rng)
    assert labelled.sum(axis=1).min() == labelled.sum(axis=1).max() == round(q * 500)
    plain = y[idx][:, : round(q * 500)].var(axis=1, ddof=1).mean() / round(q * 500)  # the finished tasks alone
    for e, v in ((est, var), (s_est, s_var)):
        assert abs(e.mean() - y.mean()) < 4 * e.std() / np.sqrt(len(e))  # unbiased
        assert 0.85 < v.mean() / e.var() < 1.2                           # the variance estimate is right
        assert 0.92 < (np.abs(e - y.mean()) <= 1.96 * np.sqrt(v)).mean() < 0.97
        assert v.mean() < plain                                          # the predictions help


def test_active_probabilities_follow_the_uncertainty_and_meet_the_budget():
    f0 = np.array([0.02, 0.5, 0.5, 0.9, 0.98, 0.3])
    pi = lit.active_probabilities(f0, 0.3)
    assert pi.mean() == pytest.approx(0.3, abs=1e-6) and pi.min() >= 0.05 and pi.max() <= 1
    assert pi[1] == pi[2] == pi.max() and pi[0] == pytest.approx(pi[4]) and pi[0] == pi.min()


def test_compute_from_the_actual_spread_does_not_reward_a_narrow_interval():
    rng = np.random.default_rng(0)
    y = (rng.random(500) < 0.4).astype(float)
    mean = y.mean() + rng.normal(0, 0.03, 2000)  # batch scores that spread by 0.03
    paid = np.ones(2000)
    honest = lit.summarize(mean, np.full(2000, 1.96 * 0.03), paid, y, 1.0, 500)
    narrow = lit.summarize(mean, np.full(2000, 1.96 * 0.02), paid, y, 1.0, 500)
    assert narrow["relative_compute"] < honest["relative_compute"]                  # the reported width rewards it
    assert narrow["relative_compute_actual"] == honest["relative_compute_actual"]   # the spread does not
    assert honest["relative_compute_actual"] == pytest.approx(honest["relative_compute"], rel=0.1)


def test_deterministic_rules_score_stopped_runs_as_described():
    #            f0    f1    f2    Y
    F = np.array([[0.5, 0.08, 0.6, 1.0],   # dips below 0.1 after one step, then would have passed
                  [0.5, 0.95, 0.7, 0.0],   # looks solved after one step, then fails
                  [0.5, 0.5, 0.5, 1.0]])   # never confident
    cost = np.full((3, 3), 10.0)
    label, paid = lit.failure_abort(F, cost, 0.1)
    assert label.tolist() == [0.0, 0.0, 1.0] and paid.tolist() == [10.0, 30.0, 30.0]  # only failures are predicted
    label, paid = lit.soft_imputation(F, cost, 0.1, 0.9)
    assert label.tolist() == [0.08, 0.95, 1.0] and paid.tolist() == [10.0, 10.0, 30.0]  # scored by the prediction


def test_anchor_tasks_weight_each_cluster_by_its_size():
    rng = np.random.default_rng(0)
    easy, hard = np.ones((30, 8)), np.zeros((10, 8))
    others = np.concatenate([easy, hard]) + 0.01 * rng.random((40, 8))  # tasks x other agents
    anchors, weight = lit.anchor_tasks(others, 2, seed=0)
    assert sorted(weight.tolist()) == [0.25, 0.75] and weight.sum() == 1
    assert sorted(a < 30 for a in anchors) == [False, True]  # one anchor from each group
