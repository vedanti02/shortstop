"""Learning on the job: does a short burn-in make the predictor save compute on an unseen agent?

    python -I predictor/burn_in_check.py                     # Verified-trained models
    python -I predictor/burn_in_check.py --runtime data/predictor/runtime/openhands --name burn_in_openhands

The runs are the OpenHands batches of openhands_check.py (500 SWE-rebench tasks each, an agent,
scaffold and task set the Verified-trained models never saw). Each batch is one evaluation. Its
tasks are put in a random order; the first N run to completion (the burn-in), and their logs
fit a small adapter on top of the trained predictor: a logistic regression of the outcome on
the prediction after k steps, the run's first prediction and log(1 + k), each run weighted
equally. The remaining tasks are stopped at random with the adapted predictions.

The estimate stays unbiased: the adapter is fixed before any of the remaining runs starts, and
which tasks are burned in is random. Burned-in tasks count at full cost and add no stopping
variance (they always continue).

Variants, each a policy for the remaining tasks:
    as trained   the trained predictor, no burn-in data used (N = 0 is the plain replay)
    shift        the logit shift that matches the burn-in solve rate (Runtime.calibrate)
    adapter      the adapter above
    guarded      the adapter, unless a cross-fit on the burn-in runs (fit on one half, scored on
                 the other) says stopping would cost more than full runs: then every remaining
                 task runs in full. Decided before the remaining runs start, so still unbiased.

Compute for the same precision over the whole batch (burn-in included), exact over the
stopping randomness (stopping.exact_moments), relative to running every task in full; the
coverage of the 95% interval from resampled tasks. Several random orders per batch.

Output: predictor/results/<name>.csv
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.special import logit
from sklearn.linear_model import LogisticRegression

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "coverage"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
import experiments
import stopping
from balanced import reach_for
from openhands_check import one_run_per_task
from runtime import Runtime, gold_table, logit_shift, shift_probabilities
from step_features import gold_info
from tool_ab_check import predict_runs, run_arrays

from shortstop import load_trajectories

RESULTS = Path(__file__).parent / "results"
VARIANTS = ["as trained", "shift", "adapter", "guarded"]


def features(F: np.ndarray, lengths: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Adapter inputs for every real step row of padded F, and a mask of those rows."""
    T = F.shape[1] - 1
    k = np.arange(T)[None, :].repeat(len(F), 0)
    real = k < lengths[:, None]
    z = logit(np.clip(F[:, :-1], 1e-4, 1 - 1e-4))
    x = np.stack([z, z[:, :1].repeat(T, 1), np.log1p(k)], axis=-1)
    return x, real


def fit_adapter(F: np.ndarray, lengths: np.ndarray) -> LogisticRegression | None:
    x, real = features(F, lengths)
    y = np.broadcast_to(F[:, -1:], real.shape)[real]
    if y.min() == y.max():
        return None  # all solved or all failed: nothing to learn the slope from
    w = (1.0 / lengths[:, None]).repeat(real.shape[1], 1)[real]  # each run counts once
    return LogisticRegression(C=1.0, max_iter=1000).fit(x[real], y, sample_weight=w * len(F) / w.sum())


def adapt(model: LogisticRegression | None, F: np.ndarray, lengths: np.ndarray, base_rate: float) -> np.ndarray:
    out = F.copy()
    x, real = features(F, lengths)
    if model is None:
        out[:, :-1] = np.where(real, base_rate, out[:, :-1])
    else:
        p = model.predict_proba(x.reshape(-1, x.shape[-1]))[:, 1].reshape(real.shape)
        out[:, :-1] = np.where(real, np.clip(p, 1e-4, 1 - 1e-4), out[:, :-1])
    return out


def compute(F, cost, reach) -> float:
    """Compute for the same precision relative to full runs, exact over the stopping randomness."""
    y = F[:, -1]
    run_var, run_cost = stopping.exact_moments(F, cost, reach)
    return float((y.var() + run_var.mean()) * run_cost.mean() / (y.var() * cost.sum(axis=1).mean()))


def evaluate(F, cost, r_rel, lengths, n_burn, variant, policy, kappa, seed, replicates) -> dict:
    rng = np.random.default_rng(seed)
    n = len(F)
    order = rng.permutation(n)
    burn, rest = order[:n_burn], order[n_burn:]
    G = F.copy()
    stop = True
    if variant == "shift" and n_burn:
        real = np.arange(F.shape[1] - 1)[None, :] < lengths[:, None]  # padding keeps the outcome
        G[:, :-1] = np.where(real, shift_probabilities(F[:, :-1], logit_shift(F[burn, 0], F[burn, -1])), F[:, :-1])
    elif variant in ("adapter", "guarded") and n_burn:
        G = adapt(fit_adapter(F[burn], lengths[burn]), F, lengths, F[burn, -1].mean())
        if variant == "guarded":
            halves = np.array_split(rng.permutation(burn), 2)
            H = F[burn].copy()
            pos = {t: i for i, t in enumerate(burn)}
            for a, b in [(halves[0], halves[1]), (halves[1], halves[0])]:
                rows = [pos[t] for t in b]
                H[rows] = adapt(fit_adapter(F[a], lengths[a]), F[b], lengths[b], F[a, -1].mean())
            Hc, Hr = cost[burn], r_rel[burn]
            stop = compute(H, Hc, reach_for(H, Hc, Hr, policy, kappa)) < 1.0
    reach = reach_for(G, cost, r_rel, policy, kappa)
    reach[burn] = 1.0
    if not stop:
        reach[rest] = 1.0
    idx = rng.integers(0, n, (replicates, n))
    cov = experiments.interval_stats(experiments.sample_estimates(G, reach, idx, rng), F[:, -1].mean())["coverage"]
    return {"burn_in": n_burn, "variant": variant, "policy": policy, "seed": seed, "stopping": stop,
            "relative_compute": compute(G, cost, reach), "coverage": cov,
            "brier0_rest": float(((G[rest, 0] - G[rest, -1]) ** 2).mean())}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, default=Path("data/openhands/nebius.jsonl.gz"))
    parser.add_argument("--gold", type=Path, default=Path("data/meta/swerebench_gold.parquet"))
    parser.add_argument("--runtime", type=Path, default=Path("data/predictor/runtime/all"))
    parser.add_argument("--kappas", type=Path, default=RESULTS / "cost_aware.csv")
    parser.add_argument("--batch", type=int, default=500)
    parser.add_argument("--batches", type=int, default=2)
    parser.add_argument("--burn-ins", type=int, nargs="+", default=[0, 25, 50, 100, 150])
    parser.add_argument("--orders", type=int, default=10, help="random task orders per batch")
    parser.add_argument("--replicates", type=int, default=400)
    parser.add_argument("--name", default="burn_in")
    args = parser.parse_args()

    cache = Path("data/openhands") / f"pred_{args.runtime.name}_{args.batch}x{args.batches}.parquet"
    if cache.exists():
        pred = pd.read_parquet(cache)
    else:
        trained = Runtime.load(args.runtime)
        gold = gold_info(gold_table([*trained.meta["gold_meta"], str(args.gold.resolve())]))
        rt = Runtime(trained.success_models, trained.cost_model, trained.meta, gold)
        pred = predict_runs(rt, one_run_per_task(load_trajectories(args.runs), args.batch, args.batches))
        pred.to_parquet(cache)
    tuned = pd.read_csv(args.kappas)
    rt_meta = Runtime.load(args.runtime).meta
    kappas = {"tracking": float(tuned.loc[tuned["rule"] == "tracking", "kappa"].mode().iloc[0]),
              "cost-aware": float(rt_meta["kappa"])}

    rows = []
    for agent, g in pred.groupby("agent"):
        F, cost, r_rel = run_arrays(g)
        lengths = g.groupby("task_id").size().sort_index().to_numpy()
        for n_burn in args.burn_ins:
            for variant in (["as trained"] if n_burn == 0 else VARIANTS[1:]):
                for policy, kappa in kappas.items():
                    for s in range(args.orders):
                        seed = [s, n_burn, int(agent.rsplit("-", 1)[1])]
                        rows.append({"agent": agent, **evaluate(F, cost, r_rel, lengths, n_burn, variant,
                                                                 policy, kappa, seed, args.replicates)})
        print(f"{agent} done", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / f"{args.name}.csv", index=False)
    summary = out.groupby(["policy", "burn_in", "variant", "agent"]).agg(
        compute=("relative_compute", "mean"), worst=("relative_compute", "max"),
        coverage=("coverage", "mean"), stopping=("stopping", "mean")).unstack("agent")
    print(f"kappas: {kappas}")
    print(summary.round(3).to_string())
    print(f"wrote {RESULTS / (args.name + '.csv')}")


if __name__ == "__main__":
    main()
