"""Methods from the literature, re-implemented on the same runs and the same predictor.

    python coverage/literature_baselines.py                                   # stand-in, loao
    python coverage/literature_baselines.py --data data/predictor/for_coverage --tag _lgbm

Each is our implementation of a published idea with this project's predictor, not a
reproduction of that paper's system. As in experiments.py, a replicate resamples the tasks
with replacement, the method produces a score and a 95% interval, and coverage is how often
the interval contains the agent's resolve rate on all tasks.

Stopping inside a run (deterministic; the score is not unbiased):
    failure abort       Stop a run once its prediction falls to `lo` and count it as failed;
                        successes are never predicted (Fail-Fast, Restart-Smart, arXiv
                        2608.03222; Doomed from the Start, arXiv 2607.06503).
    soft imputation     Stop at the first prediction outside (lo, hi) and score the run by the
                        prediction itself, which is unbiased only if the predictor is calibrated
                        for the agent. EarlyEval-style stopping in experiments.py scores the run
                        by the thresholded prediction instead.

Label-efficient inference (finish some tasks, use the step-0 prediction for the rest; valid):
    PPI++               Finish a uniform fraction q, and weight the predictions by a factor
                        lambda fitted on the finished tasks (Angelopoulos et al., arXiv
                        2311.01453). One-shot in experiments.py is the case lambda = 1.
    stratified PPI++    The same within five strata of the step-0 prediction, with
                        proportional allocation (Fisch et al., arXiv 2406.04291).
    active inference    Finish task i with probability proportional to the predictor's
                        uncertainty sqrt(f0 (1 - f0)), scaled to an expected fraction q, and
                        weight by the inverse probability (Zrnic and Candes, arXiv 2403.03208).

Benchmark compression (choose a few tasks from other agents' results; no interval of its own):
    anchor tasks        Cluster the tasks by the other agents' outcomes, run one task per
                        cluster and weight it by the cluster's size (Anchor Points, Vivek et
                        al., arXiv 2309.08638; the selection step of tinyBenchmarks, arXiv
                        2402.14992, without its IRT estimator). Here a replicate is a new
                        clustering seed, the tasks are not resampled, and the interval is the
                        binomial one for k tasks. On the temporal split the clusters use every
                        other agent in the file, later ones included, so they see the future.

Output: coverage/results/literature_<split><tag>.csv, with the columns of experiments.py plus
relative_compute_actual: the compute for a given width from the actual spread of the scores,
which an interval that is too narrow does not lower (empty for anchor tasks).
"""

from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
from experiments import Z, pad_runs, sample_estimates

QS = [0.1, 0.2, 0.5]
# Lower fractions: 0.09 is about the compute our designs use (8.6%), 0.05 is below it. They draw
# from their own random stream (main), so adding them left every row for QS unchanged.
EXTRA_QS = [0.05, 0.09]


def summarize(mean: np.ndarray, half: np.ndarray, paid: np.ndarray, y: np.ndarray, full_cost: float,
              n: int) -> dict:
    """Coverage, width and cost from per-replicate scores, half-widths and tokens paid per task."""
    target = y.mean()
    return {"true_rate": target, "coverage": float((np.abs(mean - target) <= half).mean()),
            "ci_half_width": float(half.mean()), "bias": float(mean.mean() - target),
            "rmse": float(np.sqrt(((mean - target) ** 2).mean())),
            "cost_fraction": float(paid.mean() / full_cost),
            # compute needed to reach a given *reported* width, relative to full runs
            "relative_compute": float((half.mean() / Z) ** 2 * n * paid.mean() / (y.var() * full_cost)),
            # the same from the actual spread of the scores, as relative_compute_actual in
            # predictor/balanced.py: an interval that is too narrow does not lower it
            "relative_compute_actual": float(mean.var() * n * paid.mean() / (y.var() * full_cost))}


def per_task(estimates: np.ndarray, paid: np.ndarray, y: np.ndarray, full_cost: float) -> dict:
    """For methods that give one estimate per task: the usual interval over the tasks."""
    n = estimates.shape[1]
    half = Z * estimates.std(axis=1, ddof=1) / np.sqrt(n)
    return summarize(estimates.mean(axis=1), half, paid.mean(axis=1), y, full_cost, n)


def stop_at_threshold(F: np.ndarray, cost: np.ndarray, lo: float, hi: float):
    """(prediction at the stop or the outcome, cost paid, stopped early) per run."""
    preds = F[:, :-1]
    confident = (preds <= lo) | (preds >= hi)
    stop = np.where(confident.any(axis=1), confident.argmax(axis=1), preds.shape[1])
    rows = np.arange(len(F))
    paid = np.concatenate([np.zeros((len(F), 1)), np.cumsum(cost, axis=1)], axis=1)[rows, stop]
    return F[rows, stop], paid, stop < preds.shape[1]


def failure_abort(F, cost, lo: float):
    value, paid, stopped = stop_at_threshold(F, cost, lo, 2.0)  # 2.0: successes are never predicted
    return np.where(stopped, 0.0, value), paid


def soft_imputation(F, cost, lo: float, hi: float):
    value, paid, _ = stop_at_threshold(F, cost, lo, hi)
    return value, paid


def ppi_plus(y: np.ndarray, f: np.ndarray, labelled: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """PPI++ for a mean, per replicate: (estimate, variance). y, f, labelled have shape
    (replicates, n); labelled marks the finished tasks, and the others contribute f only."""
    m, rest = labelled.sum(axis=1), (~labelled).sum(axis=1)

    def mean_var(x, mask, count):
        mu = np.where(mask, x, 0.0).sum(axis=1) / count
        var = np.where(mask, (x - mu[:, None]) ** 2, 0.0).sum(axis=1) / np.maximum(count - 1, 1)
        return mu, var

    mu_y, _ = mean_var(y, labelled, m)
    mu_f, var_f = mean_var(f, labelled, m)
    cov = np.where(labelled, (y - mu_y[:, None]) * (f - mu_f[:, None]), 0.0).sum(axis=1) / np.maximum(m - 1, 1)
    lam = np.clip(cov / np.maximum((1 + m / rest) * var_f, 1e-12), 0.0, 1.0)  # the power-tuning weight
    mu_f_rest, var_f_rest = mean_var(f, ~labelled, rest)
    _, var_resid = mean_var(y - lam[:, None] * f, labelled, m)
    return mu_y + lam * (mu_f_rest - mu_f), var_resid / m + lam**2 * var_f_rest / rest


def uniform_labels(shape: tuple[int, int], q: float, rng) -> np.ndarray:
    """Exactly round(q n) finished tasks per replicate, chosen uniformly."""
    m = max(2, round(q * shape[1]))
    return rng.random(shape).argsort(axis=1).argsort(axis=1) < m


def stratified_ppi(y, f, q: float, rng, strata: int = 5):
    """PPI++ within strata of the step-0 prediction, proportional allocation: (estimate, variance,
    finished tasks). The strata are quantiles of the batch's own predictions, so their make-up
    changes with the batch. The variance is therefore the task-sampling term theta (1 - theta) / n
    plus the design variance given the batch: within each stratum of N tasks with m finished,
    (1 - m / N) s^2(Y - lambda f) / m for the estimate mean_finished(Y - lambda f) + lambda mean_all(f).
    s^2 divides by m - 2, as for any regression estimator with a fitted slope (Cochran, Sampling
    Techniques, chapter 7): the mean and lambda both come from the m finished runs, 10 per stratum
    at q = 0.1, and with m - 1 the intervals ran narrow (93.4% coverage on the LightGBM runs)."""
    n = y.shape[1]
    order_all = f.argsort(axis=1)
    bounds = [h * n // strata for h in range(strata + 1)]
    estimate, design, labelled_all = 0.0, 0.0, np.zeros_like(y, dtype=bool)
    for h in range(strata):
        order = order_all[:, bounds[h]:bounds[h + 1]]
        size = order.shape[1]
        ys, fs = np.take_along_axis(y, order, 1), np.take_along_axis(f, order, 1)
        labelled = uniform_labels(ys.shape, q, rng)
        m = labelled.sum(axis=1)
        mu_y = np.where(labelled, ys, 0.0).sum(axis=1) / m
        mu_f = np.where(labelled, fs, 0.0).sum(axis=1) / m
        dy, df = ys - mu_y[:, None], fs - mu_f[:, None]
        cov = np.where(labelled, dy * df, 0.0).sum(axis=1) / (m - 1)
        var_f = np.where(labelled, df**2, 0.0).sum(axis=1) / (m - 1)
        lam = np.clip(cov / np.maximum(var_f, 1e-12), 0.0, 1.0)
        resid_var = np.where(labelled, (dy - lam[:, None] * df) ** 2, 0.0).sum(axis=1) / np.maximum(m - 2, 1)
        estimate = estimate + size / n * (mu_y + lam * (fs.mean(axis=1) - mu_f))
        design = design + (size / n) ** 2 * (1 - m / size) * resid_var / m
        np.put_along_axis(labelled_all, order, labelled, 1)
    theta = np.clip(estimate, 0, 1)
    return estimate, theta * (1 - theta) / n + design, labelled_all


def active_probabilities(f0: np.ndarray, q: float, floor: float = 0.05) -> np.ndarray:
    """pi_i proportional to sqrt(f0 (1 - f0)), clipped to [floor, 1], with mean q (by bisection)."""
    u = np.sqrt(f0 * (1 - f0))
    lo, hi = 0.0, 1e6
    for _ in range(80):
        c = (lo + hi) / 2
        lo, hi = (c, hi) if np.clip(c * u, floor, 1).mean() < q else (lo, c)
    return np.clip(hi * u, floor, 1)


def anchor_tasks(others: np.ndarray, k: int, seed: int) -> tuple[np.ndarray, np.ndarray]:
    """(anchor task per cluster, cluster weight): k-means on the tasks' outcome vectors among
    the other agents, the task nearest each centre, weighted by the cluster's share of tasks."""
    from sklearn.cluster import KMeans

    km = KMeans(n_clusters=k, n_init=1, random_state=seed).fit(others)
    dist = ((others[:, None, :] - km.cluster_centers_[None, :, :]) ** 2).sum(axis=2)
    dist[km.labels_[:, None] != np.arange(k)[None, :]] = np.inf  # an anchor belongs to its cluster
    weight = np.bincount(km.labels_, minlength=k) / len(others)
    keep = weight > 0
    return dist.argmin(axis=0)[keep], weight[keep]


def evaluate_agent(F, cost, others: np.ndarray, replicates: int, rng, seeds: int, rng_extra=None) -> list[dict]:
    y, f0, task_cost = F[:, -1], F[:, 0], cost.sum(axis=1)
    n, full_cost = len(F), cost.sum(axis=1).mean()
    idx = rng.integers(0, n, (replicates, n))
    rows = []

    def add(method: str, family: str, stats: dict) -> None:
        rows.append({"method": method, "kind": family, **stats})

    for lo in [0.05, 0.1, 0.2]:
        label, paid = failure_abort(F, cost, lo)
        add(f"failure abort {lo}", "deterministic", per_task(label[idx], paid[idx], y, full_cost))
    for lo, hi in [(0.05, 0.95), (0.1, 0.9), (0.2, 0.8)]:
        label, paid = soft_imputation(F, cost, lo, hi)
        add(f"soft imputation {lo}/{hi}", "deterministic", per_task(label[idx], paid[idx], y, full_cost))

    def label_efficient(q: float, gen) -> None:
        labelled = uniform_labels(idx.shape, q, gen)
        est, var = ppi_plus(y[idx], f0[idx], labelled)
        paid = np.where(labelled, task_cost[idx], 0.0).mean(axis=1)
        add(f"PPI++ q={q}", "label-efficient", summarize(est, Z * np.sqrt(var), paid, y, full_cost, n))

        est, var, labelled = stratified_ppi(y[idx], f0[idx], q, gen)
        paid = np.where(labelled, task_cost[idx], 0.0).mean(axis=1)
        add(f"stratified PPI++ q={q}", "label-efficient", summarize(est, Z * np.sqrt(var), paid, y, full_cost, n))

        reach = np.repeat(active_probabilities(f0, q)[:, None], F.shape[1] - 1, axis=1)
        estimates = sample_estimates(F, reach, idx, gen)
        # expected cost of the design, as experiments.py reports for randomized methods
        paid = np.broadcast_to((active_probabilities(f0, q) * task_cost)[idx].mean(axis=1, keepdims=True), idx.shape)
        add(f"active inference q={q}", "label-efficient", per_task(estimates, paid, y, full_cost))

    for q in QS:
        label_efficient(q, rng)

    for k in [50, 100]:
        est, half, paid = np.empty(seeds), np.empty(seeds), np.empty(seeds)
        for seed in range(seeds):
            anchors, weight = anchor_tasks(others, k, seed)
            est[seed] = (weight * y[anchors]).sum()
            p = np.clip(est[seed], 0, 1)
            half[seed] = Z * np.sqrt(p * (1 - p) / len(anchors))
            paid[seed] = task_cost[anchors].sum() / n
        stats = summarize(est, half, paid, y, full_cost, n)
        stats["relative_compute_actual"] = float("nan")  # the seeds vary the clustering, not the tasks
        add(f"anchor tasks k={k}", "compression", stats)

    if rng_extra is not None:  # last, on the same resampled tasks idx
        for q in EXTRA_QS:
            label_efficient(q, rng_extra)
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--data", type=Path, default=Path("data/swebench_verified"))
    parser.add_argument("--split", choices=["loao", "temporal", "lofo"], default="loao")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--anchor-seeds", type=int, default=20, help="clusterings per agent")
    parser.add_argument("--tag", default="", help="added to the output name, e.g. _lgbm")
    args = parser.parse_args()

    predictions = pd.read_pickle(args.data / f"predictions_{args.split}.pkl")
    known = predictions
    if args.split == "temporal":  # its first agents are scored by nothing, but anchors may use them
        known = pd.read_pickle(args.data / "predictions_loao.pkl")
    outcomes = known[known["k"] == 0].pivot(index="task_id", columns="agent", values="outcome").sort_index()
    rng, rng_extra = np.random.default_rng(0), np.random.default_rng([0, 2])  # EXTRA_QS use their own
    rows = []
    for agent, agent_rows in predictions.groupby("agent", sort=True):
        F, cost = pad_runs(agent_rows)  # tasks in sorted order, as in `outcomes`
        others = outcomes.loc[sorted(agent_rows["task_id"].unique())].drop(columns=agent)
        if args.split == "temporal":  # as for the predictor: only agents submitted earlier
            others = others[[a for a in others.columns if a[:8] < agent[:8]]]
        others = others.dropna(axis=1).to_numpy(dtype=float)  # agents with a run of every task
        rows += [{"agent": agent, **r}
                 for r in evaluate_agent(F, cost, others, args.replicates, rng, args.anchor_seeds, rng_extra)]
        print(f"done {agent}", flush=True)

    results = pd.DataFrame(rows)
    out = Path(__file__).parent / "results" / f"literature_{args.split}{args.tag}.csv"
    results.to_csv(out, index=False)
    geo = lambda s: float(np.exp(np.log(s).mean()))  # geometric mean, as in the README
    summary = results.groupby("method", sort=False).agg(
        coverage=("coverage", "mean"), worst_coverage=("coverage", "min"),
        mean_abs_bias=("bias", lambda b: b.abs().mean()), cost_fraction=("cost_fraction", "mean"),
        relative_compute=("relative_compute", geo), relative_compute_actual=("relative_compute_actual", geo),
        worst_relative_compute_actual=("relative_compute_actual", "max"))
    print(summary.round(3).to_string())
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
