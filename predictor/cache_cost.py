"""What prompt caching does to the cost of a run's later steps, and to early stopping's saving.

    python -I predictor/cache_cost.py costs       # -> results/cache_cost.csv
    python -I predictor/cache_cost.py rescore     # -> results/cache_cost_compute.csv (runs evaluate.py)

An agent re-reads its whole conversation at every step, so most of a run's input tokens repeat
earlier steps. A server that keeps the processed prefix pays for those tokens only once: vLLM's
prefix caching, or the providers' prompt caching, which bills cached input at a fraction of the
price. With a cache-read price c, as a fraction of a fresh input token, step s costs

    (in_s - in_{s-1}) + out_s + c * in_{s-1}        fresh input + output + the cached prefix

instead of in_s + out_s. This reuses a run's existing steps to make its later steps cheaper, without
changing anything the agent sees. If the context shrank (in_s < in_{s-1}), nothing counts as cached.

`costs` reports, over the 37 Verified agents' runs, how much of the token cost is re-reading, and how
the cost moves within a run. `rescore` re-scores early stopping with cached costs: new_tasks.py's
predictions (known tasks, 3 and all earlier agents) with next_cost replaced by the cached cost of the
step it pays for, through evaluate.py, as cache_cost_<condition>_c<price>.
"""

from __future__ import annotations

import argparse
import gzip
import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
ROOT = HERE.parent
RUNS = ROOT / "data" / "swebench_verified"
PREDICTIONS = ROOT / "data" / "predictor" / "new_tasks"
OUT = ROOT / "data" / "predictor" / "cache_cost"
PRICES = (1.0, 0.25, 0.1, 0.0)  # 1.0: no caching (the metric so far)
CONDITIONS = {"known": "known", "3 earlier agents": "new_p3", "all earlier agents": "new_pall"}


def load_steps() -> pd.DataFrame:
    rows = []
    for path in sorted(RUNS.glob("*.jsonl.gz")):
        with gzip.open(path, "rt") as f:
            for line in f:
                r = json.loads(line)
                rows.append((r["agent"], r["task_id"].split("@")[0], int(r["step"]), r["tokens_in"], r["tokens_out"]))
    df = pd.DataFrame(rows, columns=["agent", "task", "step", "tokens_in", "tokens_out"])
    return df.sort_values(["agent", "task", "step"]).reset_index(drop=True)


def cached_cost(df: pd.DataFrame, price: float) -> np.ndarray:
    prev = df.groupby(["agent", "task"])["tokens_in"].shift(1).fillna(0).to_numpy()
    tin, tout = df["tokens_in"].to_numpy(float), df["tokens_out"].to_numpy(float)
    reused = np.where(tin >= prev, prev, 0.0)
    return (tin - reused) + tout + price * reused


def costs() -> None:
    df = load_steps()
    full = df["tokens_in"] + df["tokens_out"]
    df["position"] = df.groupby(["agent", "task"])["step"].rank(pct=True)
    rows = []
    for price in PRICES:
        c = cached_cost(df, price)
        late = df["position"] > 0.5
        rows.append({"cache-read price": price, "cost relative to no caching": c.sum() / full.sum(),
                     "share of a run's cost in its second half": c[late].sum() / c.sum(),
                     "median agent, cost relative to no caching": (pd.Series(c).groupby(df["agent"]).sum()
                                                                   / full.groupby(df["agent"]).sum()).median()})
    out = pd.DataFrame(rows)
    print(f"{df.groupby(['agent', 'task']).ngroups} runs of {df['agent'].nunique()} agents, {len(df)} steps")
    print(out.round(3).to_string(index=False))
    out.to_csv(HERE / "results" / "cache_cost.csv", index=False)
    print(f"wrote {HERE / 'results' / 'cache_cost.csv'}")


def rescore(prices: list[float]) -> None:
    df = load_steps()
    OUT.mkdir(parents=True, exist_ok=True)
    rows = []
    for label, cond in CONDITIONS.items():
        pred = pd.read_pickle(PREDICTIONS / f"predictions_{cond}.pkl")
        pred["task"] = pred["task_id"].str.split("@").str[0]
        pred["step"] = pred["k"].astype(int) + 1  # row k pays for the step taken from it
        for price in prices:
            name = f"cache_cost_{cond}_c{price:g}"
            c = df.assign(next_cost=cached_cost(df, price))[["agent", "task", "step", "next_cost"]]
            merged = pred.drop(columns="next_cost").merge(c, on=["agent", "task", "step"], how="left")
            if merged["next_cost"].isna().any():
                raise SystemExit(f"{merged['next_cost'].isna().sum()} prediction rows have no step cost")
            path = OUT / f"predictions_{cond}_c{price:g}.pkl"
            merged[pred.columns.drop(["task", "step"])].to_pickle(path)
            subprocess.run([sys.executable, "-I", str(HERE / "evaluate.py"), str(path), "--name", name],
                           check=True, capture_output=True)
            track = pd.read_csv(HERE / "results" / f"{name}_policy.csv").query("policy == 'tracking'")
            rows.append({"condition": label, "cache-read price": price,
                         "compute": float(np.exp(np.log(track["relative_compute"]).mean())),
                         "coverage": track["coverage"].mean(), "worst coverage": track["coverage"].min()})
            print(rows[-1], flush=True)
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    out.to_csv(HERE / "results" / "cache_cost_compute.csv", index=False)
    print(f"wrote {HERE / 'results' / 'cache_cost_compute.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["costs", "rescore"])
    parser.add_argument("--prices", type=float, nargs="+", default=[1.0, 0.1, 0.0])
    args = parser.parse_args()
    if args.command == "costs":
        costs()
    else:
        rescore(args.prices)


if __name__ == "__main__":
    main()
