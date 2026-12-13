"""Does learning the agent's strength bring back the in-run advantage? Calibration on both sides.

    python -I predictor/combined_calibration.py                    # all three inputs (2 workers)
    python -I predictor/combined_calibration.py --inputs temporal  # verified, temporal or rebench

Steps 1-3 compared stopping inside a run (baselines.py's "in-run, stratified") with deciding before
it (its "stratified active PPI") with the predictor as trained. worst_case.py found that a shift
learned from the agent's own finished runs, cross-fitted over strata after the batch, cuts the
in-run design's compute. A fair test applies the same shift to the step-0 design too, so that the
comparison isolates the value of stopping inside a run, not of calibration:

    in-run, stratified                           the two designs as trained (they reproduce
    stratified active PPI                        baselines.py's rows draw for draw)
    in-run, stratified, cross-fitted shift       the same batches, each stratum's runs re-scored
    stratified active PPI, cross-fitted shift    with the predictor shifted by the agent's strength,
                                                 fitted on the other strata's finished runs

each with its proven interval and with the scaled model floor (worst_case.py). The stopping
decisions of all four use the predictor as trained. PPI++ and stratified PPI++ fit their own
power-tuning weight; they are taken as they are from baselines.py's run on the same inputs and
seeds (the files below), not re-run.

Protocol (baselines.py's): each replicate resamples the agent's tasks with replacement; kappa is
tuned per method and interval on 300 replicates (seeds [agent, kappa index, 0], kappa 0.11 to 1.32
of baselines.py's grid) over the agents baselines.py would use, picking the lowest geometric mean
of the reported compute; the final run uses 1,000 replicates with seed [agent, 1].

    verified   data/predictor/cost_aware_inputs.pkl; leave one agent out (baselines_v2.csv)
    temporal   data/predictor/cost_aware_temporal_inputs.pkl; kappa and the floor's scale from the
               agents submitted earlier only, and agents with fewer than 5 of them left out, as
               baselines.py --split temporal (baselines_temporal.csv)
    rebench    data/predictor/cost_aware_rebench_inputs.pkl; leave one agent out
               (baselines_rebench.csv)

The comparisons are baselines.paired's: the per-agent compute ratio's geometric mean over agents,
its 95% percentile bootstrap interval, the agents where the first method is cheaper, and a
two-sided sign test, for the reported width and for the actual spread.

Output: predictor/results/combined_calibration_<input>.csv (one row per agent and method, with the
PPI++ rows copied in), combined_calibration_<input>_tuning.csv, and over the inputs
combined_calibration_comparisons.csv and combined_calibration_summary.csv.
"""

from __future__ import annotations

import argparse
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import worst_case as wc
from baselines import geo, held_out_kappas, paired
from cost_aware import training_agents

RESULTS = HERE / "results"
DATA = HERE.parent / "data" / "predictor"
INPUTS = {  # path, split, baselines.py's run on these inputs
    "verified": (DATA / "cost_aware_inputs.pkl", "loao", "baselines_v2"),
    "temporal": (DATA / "cost_aware_temporal_inputs.pkl", "temporal", "baselines_temporal"),
    "rebench": (DATA / "cost_aware_rebench_inputs.pkl", "loao", "baselines_rebench"),
}
VARIANTS = ["in-run, stratified", "stratified active PPI", "in-run, stratified, cross-fitted shift",
            "stratified active PPI, cross-fitted shift"]
KAPPA_INDEX = range(4, 11)  # baselines.py's KAPPAS[4:11], 0.11 to 1.32; seeds use the index
MIN_TUNE_AGENTS = 5  # baselines.py's default for the temporal split
POWER_TUNED = ["PPI++", "stratified PPI++"]
INTERVALS = ["proven", "proven + scaled model floor"]


def model_scales(arrays: dict, split: str) -> dict[str, float]:
    """Each agent's model-floor scale: the median of worst_case.model_scale_ratio over the agents
    it may learn from (every other agent, or the earlier ones), 1 if there are none."""
    agents = sorted(arrays)
    ratios = {a: wc.model_scale_ratio(arrays[a][0]) for a in agents}
    pools = {a: training_agents(a, agents, split) for a in agents}
    return {a: float(np.median([ratios[b] for b in pools[a]])) if pools[a] else 1.0 for a in agents}


def comparisons(res: pd.DataFrame) -> pd.DataFrame:
    """The paired comparisons that answer the question, for both compute measures."""
    rows = []
    best_ppi = min(POWER_TUNED, key=lambda m: geo(res.loc[res["method"] == m, "relative_compute"]))
    pairs = []
    for k in INTERVALS:
        ours, step0 = "in-run, stratified", "stratified active PPI"
        fit = "cross-fitted shift"
        pairs += [(f"{ours}, {fit} [{k}]", f"{step0}, {fit} [{k}]", "calibrated, in-run vs step 0"),
                  (f"{ours} [{k}]", f"{step0} [{k}]", "as trained, in-run vs step 0"),
                  (f"{ours}, {fit} [{k}]", f"{ours} [{k}]", "calibration, in-run"),
                  (f"{step0}, {fit} [{k}]", f"{step0} [{k}]", "calibration, step 0")]
    pairs.append(("in-run, stratified, cross-fitted shift [proven]", best_ppi,
                  "calibrated in-run vs PPI++"))
    for ours, ref, what in pairs:
        for col in ["relative_compute", "relative_compute_actual"]:
            rows.append({"comparison": what, **paired(res, ours, ref, col)})
    return pd.DataFrame(rows)


def method_table(res: pd.DataFrame) -> pd.DataFrame:
    """Per method: geometric means, the worst agent, agents above full runs (actual spread),
    coverage (mean and worst agent) and median tokens."""
    return res.groupby("method", sort=False).agg(
        agents=("agent", "nunique"), compute=("relative_compute", geo),
        compute_actual=("relative_compute_actual", geo), worst=("relative_compute", "max"),
        worst_actual=("relative_compute_actual", "max"),
        over_full=("relative_compute_actual", lambda s: int((s > 1).sum())),
        coverage=("coverage", "mean"), worst_coverage=("coverage", "min"),
        tokens=("cost_fraction", "median")).reset_index()


def run_input(name: str, args) -> tuple[pd.DataFrame, pd.DataFrame]:
    path, split, base_name = INPUTS[name]
    arrays = wc.load(path)
    agents = sorted(arrays)
    scales = model_scales(arrays, split)
    meta = {a: {"testbed": name, "agent": a, "model_scale": scales[a]} for a in agents}
    tuning_path = RESULTS / f"combined_calibration_{name}_tuning.csv"
    if args.reuse_tuning and tuning_path.exists():
        tuning = pd.read_csv(tuning_path)
    else:
        jobs = [(meta[a], arrays[a], v, float(wc.KAPPAS[j]), args.tune_replicates, [i, j, 0])
                for v in VARIANTS for j in KAPPA_INDEX for i, a in enumerate(agents)]
        print(f"{name}: tuning {len(jobs)} jobs", flush=True)
        with Pool(args.workers) as pool:
            rows = [r for rs in pool.imap(wc.simulate, jobs, chunksize=2) for r in rs]
        tuning = pd.DataFrame(rows)
        tuning.to_csv(tuning_path, index=False)

    methods = sorted(tuning["method"].unique())
    min_agents = MIN_TUNE_AGENTS if split == "temporal" else 1
    kappas = held_out_kappas(tuning, agents, methods, split, min_agents)
    variant_of = dict(zip(tuning["method"], tuning["variant"]))
    final = sorted({(a, variant_of[m], k) for a, ks in kappas.items() for m, k in ks.items()})
    jobs = [(meta[a], arrays[a], v, k, args.replicates, [agents.index(a), 1]) for a, v, k in final]
    print(f"{name}: final {len(jobs)} jobs for {len(kappas)} agents", flush=True)
    with Pool(args.workers) as pool:
        rows = [r for rs in pool.imap(wc.simulate, jobs, chunksize=1) for r in rs]
    res = pd.DataFrame(rows)
    res = res[[kappas[r.agent][r.method] == r.kappa for r in res.itertuples()]].copy()

    # baselines.py's run on the same inputs: its PPI++ rows as they are, and a check that the two
    # designs as trained came out the same here (same seeds, same draws)
    base = pd.read_csv(RESULTS / f"{base_name}.csv")
    if set(base["agent"]) != set(res["agent"]):
        raise SystemExit(f"{base_name}.csv scores other agents than this run")
    for ours, theirs in [("in-run, stratified [proven]", "in-run, stratified"),
                         ("stratified active PPI [proven]", "stratified active PPI")]:
        a = res[res["method"] == ours].set_index("agent")["relative_compute"]
        b = base[base["method"] == theirs].set_index("agent")["relative_compute"]
        gap = float((a - b.reindex(a.index)).abs().max())
        print(f"{name}: {ours} against {base_name}.csv, largest difference {gap:.2e}", flush=True)
    ppi = base[base["method"].isin(POWER_TUNED)].assign(
        testbed=name, variant=lambda d: d["method"], interval="plug-in")
    res = pd.concat([res, ppi], ignore_index=True)
    res.to_csv(RESULTS / f"combined_calibration_{name}.csv", index=False)
    return res, comparisons(res).assign(testbed=name)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--inputs", nargs="+", default=list(INPUTS), choices=list(INPUTS))
    parser.add_argument("--tune-replicates", type=int, default=300)
    parser.add_argument("--replicates", type=int, default=1000)
    parser.add_argument("--workers", type=int, default=2)
    parser.add_argument("--reuse-tuning", action="store_true",
                        help="read the tuning CSV if it exists")
    args = parser.parse_args()

    tables, comps = [], []
    for name in args.inputs:
        res, comp = run_input(name, args)
        tables.append(method_table(res).assign(testbed=name))
        comps.append(comp)
    summary_path = RESULTS / "combined_calibration_summary.csv"
    comp_path = RESULTS / "combined_calibration_comparisons.csv"
    summary, comp = pd.concat(tables, ignore_index=True), pd.concat(comps, ignore_index=True)
    if set(args.inputs) != set(INPUTS):  # keep the other inputs' rows
        for path, new in [(summary_path, summary), (comp_path, comp)]:
            if path.exists():
                old = pd.read_csv(path)
                new = pd.concat([old[~old["testbed"].isin(args.inputs)], new], ignore_index=True)
            new.to_csv(path, index=False)
    else:
        summary.to_csv(summary_path, index=False)
        comp.to_csv(comp_path, index=False)
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(summary.round(3).to_string(index=False))
        print(comp.round(4).to_string(index=False))


if __name__ == "__main__":
    main()
