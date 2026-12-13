import sys
from pathlib import Path

import numpy as np
import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "coverage"))
sys.path.insert(0, str(Path(__file__).parent.parent / "predictor"))
import stopping
from balanced import later_step_table, reach_for
from small_batch import (
    bernstein_interval,
    betting_interval,
    bootstrap_intervals,
    caps_for,
    estimate_range,
    estimate_table,
    later_step_table_capped,
    reach_probs,
    simulate,
)


def random_runs(rng, n, T, floor=0.05):
    """n runs of T steps: predictions, 0/1 outcomes and non-increasing reach probabilities."""
    F = rng.uniform(0.0, 1.0, (n, T + 1))
    F[:, -1] = rng.integers(0, 2, n)
    reach = np.minimum.accumulate(rng.uniform(floor, 1.0, (n, T)), axis=1)
    return F, reach


def stop_distribution(reach):
    """P(stop after s), s = 0..T, for each run."""
    P = np.concatenate([np.ones((len(reach), 1)), reach, np.zeros((len(reach), 1))], axis=1)
    return P[:, :-1] - P[:, 1:]


def test_policy_and_estimate_match_the_existing_code():
    rng = np.random.default_rng(0)
    F, reach = random_runs(rng, 30, 8)
    cost = rng.uniform(0, 5, (30, 8))
    cost[:, -2:] = 0.0  # padded steps
    r_rel = rng.uniform(0.2, 3.0, (30, 8))
    assert np.array_equal(reach_probs(F, cost, r_rel, 0.4, 0.05), reach_for(F, cost, r_rel, "cost-aware", 0.4))
    assert np.allclose(estimate_table(F, reach), stopping.estimate_table(F, reach))
    assert np.allclose(estimate_table(F, reach, cap=1 / reach.min()), stopping.estimate_table(F, reach))


def test_capped_estimate_has_the_stated_bias_and_range():
    """E[estimate | run] = Y - sum over steps with 1 / P_k > W of (f_k - f_{k-1}) (1 - W P_k),
    and every estimate lies in [1 - W, W] (and in [1 - 1 / floor, 1 / floor] without a cap)."""
    rng = np.random.default_rng(1)
    F, reach = random_runs(rng, 200, 10)
    probs = stop_distribution(reach)
    for cap in [None, 10.0, 5.0, 2.0]:
        table = estimate_table(F, reach, cap)
        mean = (probs * table).sum(axis=1)
        shrink = 0.0 if cap is None else np.clip(1 - cap * reach, 0, None)
        assert np.allclose(mean, F[:, -1] - (np.diff(F, axis=1) * shrink).sum(axis=1))
        lo, hi = estimate_range(0.05, cap)
        assert (table >= lo - 1e-9).all() and (table <= hi + 1e-9).all()
    assert estimate_range(0.05, None) == (-19.0, 20.0) and estimate_range(0.2, 10.0) == (-4.0, 5.0)
    assert caps_for(0.05) == [None, 15.0, 10.0, 5.0] and caps_for(0.1) == [None, 5.0] and caps_for(0.2) == [None]


@pytest.mark.parametrize("cap", [None, 10.0, 4.0])
def test_later_step_noise_of_the_capped_estimate_is_unbiased(cap):
    """Given a start, omega_hat averages exactly to Var(correction | started), for capped weights
    too; without a cap it has the expectation of balanced.later_step_table."""
    rng = np.random.default_rng(2)
    F, reach = random_runs(rng, 60, 7)
    started = stop_distribution(reach)[:, 1:] / reach[:, :1]  # P(stop after s | started), s >= 1
    c = estimate_table(F, reach, cap)[:, 1:] - F[:, :1]
    var = (started * c ** 2).sum(axis=1) - (started * c).sum(axis=1) ** 2
    om = later_step_table_capped(F, reach, cap)
    assert np.allclose((started * om[:, 1:]).sum(axis=1), var)
    assert (om >= -1e-12).all() and np.allclose(om[:, :2], 0.0)
    if cap is None:
        assert np.allclose((started * later_step_table(F, reach)[:, 1:]).sum(axis=1), var)


def test_bernstein_matches_maurer_pontil():
    x = np.array([[0.0, 1.0, 2.0, 3.0, 4.0]])
    lo, hi = bernstein_interval(x, -1.0, 5.0)
    L = np.log(4 / 0.05)
    half = np.sqrt(2 * 2.5 * L / 5) + 7 * 6 * L / (3 * 4)
    assert np.allclose([lo[0], hi[0]], [2 - half, 2 + half])


def test_bootstrap_agrees_with_the_normal_interval_for_a_large_normal_sample():
    rng = np.random.default_rng(3)
    x = rng.normal(0.3, 1.0, (20, 400))
    (p_lo, p_hi), (t_lo, t_hi) = bootstrap_intervals(x, rng, boot=4000)
    mean, se = x.mean(axis=1), x.std(axis=1, ddof=1) / 20
    for lo, hi in [(p_lo, p_hi), (t_lo, t_hi)]:
        assert np.allclose(lo, mean - 1.96 * se, atol=0.15 * se)
        assert np.allclose(hi, mean + 1.96 * se, atol=0.15 * se)


def test_betting_interval_covers_a_skewed_mean_and_its_ends_are_where_the_capital_crosses():
    """Rare large values, as from a run finished at the floor: the betting interval keeps 95%
    coverage at n = 50 (it is valid for any n), and its ends sit where the capital crosses 2 / alpha."""
    rng = np.random.default_rng(4)
    R, n, lower, upper = 2000, 50, -1.0, 20.0
    x = np.where(rng.random((R, n)) < 0.03, 20.0, rng.uniform(-1.0, 1.0, (R, n)))
    mu = 0.03 * 20.0
    lo, hi = betting_interval(x, lower, upper)
    assert ((lo <= mu) & (mu <= hi)).mean() >= 0.95 - 3 * np.sqrt(0.95 * 0.05 / R)
    assert ((lo <= x.mean(axis=1)) & (x.mean(axis=1) <= hi)).mean() > 0.99
    # the ends: the running maximum of the capital is at the bar 2 / alpha there
    z = (x[:5] - lower) / (upper - lower)
    t = np.arange(1, n + 1)
    mu_t = (0.5 + np.cumsum(z, axis=1)) / (t + 1)
    s2 = (0.25 + np.cumsum((z - mu_t) ** 2, axis=1)) / (t + 1)
    lam = np.sqrt(2 * np.log(40) / (n * np.concatenate([np.full((5, 1), 0.25), s2[:, :-1]], axis=1)))
    for r in range(5):
        m_lo, m_hi = (lo[r] - lower) / (upper - lower), (hi[r] - lower) / (upper - lower)
        if m_lo > 1e-6:
            assert log_capital(z[r], lam[r], m_lo - 1e-6, +1) >= np.log(40)
            assert log_capital(z[r], lam[r], m_lo + 1e-6, +1) < np.log(40)
        assert log_capital(z[r], lam[r], m_hi - 1e-6, -1) < np.log(40)
        assert log_capital(z[r], lam[r], m_hi + 1e-6, -1) >= np.log(40)


def log_capital(z, lam, m, sign):
    """The running maximum of log K+ (sign +1) or log K- (sign -1) at the candidate mean m, c = 1/2."""
    cap = 0.5 / m if sign > 0 else 0.5 / (1 - m)
    return np.cumsum(np.log1p(sign * np.minimum(lam, cap) * (z - m))).max()


def test_betting_interval_narrows_with_more_data():
    rng = np.random.default_rng(5)
    widths = []
    for n in [50, 200, 800]:
        x = rng.uniform(0.0, 1.0, (200, n))
        lo, hi = betting_interval(x, -4.0, 5.0)
        widths.append((hi - lo).mean())
    assert widths[0] > widths[1] > widths[2]


def test_simulate_runs_end_to_end_and_stays_unbiased_without_a_cap():
    rng = np.random.default_rng(6)
    n_tasks, T = 120, 6
    F = rng.uniform(0.05, 0.95, (n_tasks, T + 1))
    F[:, -1] = (rng.random(n_tasks) < F[:, 0]).astype(float)
    cost = rng.uniform(1, 10, (n_tasks, T))
    job = ("toy", 0, F, cost, np.ones((n_tasks, T)), {0.05: 0.4, 0.1: 0.4, 0.2: 0.4}, 60, 400, 200,
           (0.05, 0.1, 0.2), (15.0, 10.0, 5.0))
    rows = simulate(job)
    standard = [r for r in rows if r["design"] == "standard"]
    balanced = [r for r in rows if r["design"] == "balanced"]
    assert len(standard) == 7 * 7 and len(balanced) == 2 * 7  # (floor, cap) cells: 4 + 2 + 1
    for r in rows:
        assert 0 <= r["coverage"] <= 1 and np.isfinite(r["width"]) and r["width"] > 0
        assert r["miss_below"] + r["miss_above"] + r["coverage"] == pytest.approx(1)
        if np.isnan(r["cap"]):
            assert abs(r["bias"]) < 0.05


def test_skipping_the_slow_intervals_keeps_the_others_identical():
    rng = np.random.default_rng(7)
    n_tasks, T = 80, 5
    F = rng.uniform(0.05, 0.95, (n_tasks, T + 1))
    F[:, -1] = (rng.random(n_tasks) < F[:, 0]).astype(float)
    job = ("toy", 3, F, rng.uniform(1, 10, (n_tasks, T)), np.ones((n_tasks, T)), {0.05: 0.4, 0.1: 0.5, 0.2: 0.9},
           50, 200, 100, (0.05, 0.1, 0.2), (15.0, 10.0, 5.0))
    fast = {(r["design"], r["floor"], str(r["cap"]), r["interval"]): r for r in simulate((*job, False))}
    full = {(r["design"], r["floor"], str(r["cap"]), r["interval"]): r for r in simulate(job)}
    assert {k[3] for k in fast} == {"normal", "t", "t, started df", "proven t", "proven normal"}
    for key, row in fast.items():
        assert row == full[key]
