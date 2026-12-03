"""Cross-agent warm start on live SWE-rebench runs: another agent's solve rates as task difficulty.

    python -I predictor/rebench_warm_start.py

The runs are the live full runs of rebench_live_tasks.py's 100 tasks (OpenHands SDK 1.64.1 with
Qwen3-Coder-30B, converted by shortstop_openhands.convert). Each task's solve rate comes from k of
Nebius's logged runs of another agent (Qwen3-Coder-480B, OpenHands 0.54), drawn at random
(data/openhands/rebench_live_rates.json; k = 0: no rate, the runtime's default). The
Verified-trained models (data/predictor/runtime/all) take it as their task_rate feature; nothing
is retrained. Tasks whose gold patch fails the harness (--exclude, found before any agent ran)
are left out, which leaves one batch.

Per k and calibration (as trained; cross-fit, tool_ab_check.py), as openhands_warm_start.py:
compute for the same precision relative to full runs, exact over the stopping randomness, and
the coverage of the 95% interval with tasks resampled, for tracking and the learned-remaining-cost
policy.

Output: predictor/results/rebench_warm_start.csv
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from burn_in_check import evaluate
from openhands_check import one_run_per_task
from runtime import Runtime, gold_table
from step_features import gold_info
from tool_ab_check import calibrate, predict_runs, run_arrays

from shortstop import load_trajectories

RESULTS = Path(__file__).parent / "results"
GOLD_FAILS = ["GenericMappingTools__pygmt-574", "Ouranosinc__xclim-347", "Ouranosinc__xclim-377",
              "PennyLaneAI__pennylane-3386", "PennyLaneAI__pennylane-5846", "PyCQA__pyflakes-275"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, default=Path("data/openhands_live/rebench_full/rebench-logged.jsonl"))
    parser.add_argument("--rates", type=Path, default=Path("data/openhands/rebench_live_rates.json"))
    parser.add_argument("--gold", type=Path, default=Path("data/meta/swerebench_gold.parquet"))
    parser.add_argument("--runtime", type=Path, default=Path("data/predictor/runtime/all"))
    parser.add_argument("--kappas", type=Path, default=RESULTS / "cost_aware.csv")
    parser.add_argument("--exclude", nargs="*", default=GOLD_FAILS)
    parser.add_argument("--ks", type=int, nargs="+", default=[0, 1, 3, 100], help="100: every logged run")
    parser.add_argument("--replicates", type=int, default=400)
    args = parser.parse_args()

    trained = Runtime.load(args.runtime)
    gold = gold_info(gold_table([*trained.meta["gold_meta"], str(args.gold.resolve())]))
    runs = {key: steps for key, steps in load_trajectories(args.runs).items()
            if key[0].partition("@")[0] not in set(args.exclude)}
    kept = one_run_per_task(runs, len(runs), 1)
    logged = json.loads(args.rates.read_text())
    tuned = pd.read_csv(args.kappas)
    kappas = {"tracking": float(tuned.loc[tuned["rule"] == "tracking", "kappa"].mode().iloc[0]),
              "cost-aware": float(trained.meta["kappa"])}

    rows = []
    for k in args.ks:
        rng = np.random.default_rng(k)
        rates = {t: float(np.mean(rng.choice(v, size=min(k, len(v)), replace=False)))
                 for t, v in logged.items() if k}
        rt = Runtime(trained.success_models, trained.cost_model, {**trained.meta, "task_rate": rates}, gold)
        pred = predict_runs(rt, kept)
        for cal in ["as trained", "cross-fit"]:
            p = calibrate(pred, cal)[0]
            F, cost, r_rel = run_arrays(p)
            lengths = p.groupby("task_id").size().sort_index().to_numpy()
            auc0 = roc_auc_score(F[:, -1], F[:, 0])
            brier0 = float(((F[:, 0] - F[:, -1]) ** 2).mean())
            for policy, kappa in kappas.items():
                res = evaluate(F, cost, r_rel, lengths, 0, "as trained", policy, kappa, [k, 7], args.replicates)
                rows.append({"k": k, "calibration": cal, "tasks": len(F), "solve_rate": F[:, -1].mean(),
                             "auc0": auc0, "brier0": brier0, **res})
        print(f"k={k} done", flush=True)

    out = pd.DataFrame(rows)
    out.to_csv(RESULTS / "rebench_warm_start.csv", index=False)
    cols = ["policy", "calibration", "k", "tasks", "solve_rate", "auc0", "brier0", "relative_compute", "coverage"]
    print(out[[c for c in cols if c in out]].sort_values(["policy", "calibration", "k"]).round(3).to_string(index=False))
    print(f"wrote {RESULTS / 'rebench_warm_start.csv'}")


if __name__ == "__main__":
    main()
