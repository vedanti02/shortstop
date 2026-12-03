"""Reading the agent's code mid-run: its diff, compared with the task's reference patch, as a predictor.

    python -I predictor/code_reader.py          # -> results/code_reader_*.csv, data/probes/code_reader/

The restarts (restarts.py) say a Qwen run's outcome is mostly decided by halfway, even when the
hidden tests do not show it yet. This asks whether features of the agent's current code, compared
with the reference patch, predict the outcome mid-run better than the predictor plus the probe.

The code at step k is the latest non-empty diff saved at or before step k (info.step_diffs of the
runs in data/probes/runs/baseline), the rule of probes.py's probe table; a diff cut at 50,000
characters is salvaged as probes.py does, and a revert to an empty diff keeps the previous one. The
reference is SWE-bench Verified's gold patch from the local Hugging Face cache (task_features.CACHE):
information the evaluator has, like the hidden tests. Nothing here uses a run's outcome to build
its own features.

Features ("source" files: files the repository already had that are not tests, plus any file the
reference patch changes):

    ref_files      share of the reference patch's files the code changes (> 0: any, 1: all)
    file_jaccard   Jaccard overlap of the code's source files and the reference files
    hunk_overlap   share of the reference hunks whose old-file line range (from the @@ header, which
                   includes 3 lines of context) overlaps a hunk of the code's diff in the same file
    size_ratio     log((source lines changed + 1) / (reference lines changed + 1)); 0 without
                   a source change
    no_source      no source file changed yet: no diff, or only tests, helper scripts and backups
    stale          log(1 + steps since the code last changed); 0 before the first change

The compact set is file_jaccard and hunk_overlap. Both sets were fixed before any outcome was
looked at. They enter probe_gain.py's cross-fitted logistic regression (the same 5 task folds, each
run weighted equally, C = 100) next to logit f and, with the probe, probe passed and probe failed;
the code columns are standardized on the training folds. Without code columns it is exactly
probe_gain.with_probe. Scoring is probe_gain.score: compute at each variant's best kappa on the
runs, simulated coverage, AUC at 0/25/50/75% of each run, plus the swing per run (the total
variation of the prediction within a run: every move made after the reach has dropped costs
variance).

Exploratory, added after the main result: the compact set as running maxima over the run so far
("running max"), which cannot move back when the agent reverts an edit.

Noise checks: the cross-fit is repeated over --seeds fold seeds, and a paired bootstrap over tasks
gives the compute difference against the matching baseline (best kappa picked again in each
resample; the predictions stay fixed).

Outputs:
    results/code_reader_gain.csv        compute, coverage, AUC per variant (fold seed 0)
    results/code_reader_seeds.csv       compute and coverage over fold seeds (mean, sd, min, max)
    results/code_reader_bootstrap.csv   compute difference against the baseline, over resampled tasks
    results/code_reader_features.csv    per feature and share of the run: availability, means by
                                        outcome, AUC; and AUC where the tests do not pass yet
    data/probes/code_reader/code_features.pkl, predictions.pkl
"""

from __future__ import annotations

import argparse
import glob
import json
import os
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import optimal_policy as op
import probe_gain as pg
import stopping
from experiments import pad_runs
from probes import CUT_MARK, salvage
from runtime import Runtime
from task_features import CACHE

from shortstop import load_trajectories

DATA = HERE.parent / "data" / "probes"
OUT = DATA / "code_reader"
RESULTS = HERE / "results"
HUNK = re.compile(r"^@@ -(\d+)(?:,(\d+))? \+\d+(?:,\d+)? @@")
TEST_PATH = re.compile(r"(?:^|/)(?:tests|testing)/|(?:^|/)(?:test_[^/]*|[^/]*_tests?|tests|conftest)\.py$")
FULL = ["ref_files", "file_jaccard", "hunk_overlap", "size_ratio", "no_source", "stale"]
COMPACT = ["file_jaccard", "hunk_overlap"]
RUNNING_MAX = [f"{c}_max" for c in COMPACT]


# --- the code at each step, against the reference patch --------------------------------------


def parse_diff(text: str) -> dict[str, dict]:
    """{path: {new, hunks: [(old start, old length)], changed: +/- lines}} for a git diff."""
    files: dict[str, dict] = {}
    current, in_hunk = None, False
    for line in text.splitlines():
        if line.startswith("diff --git "):
            current = files.setdefault(line.split(" b/")[-1], {"new": False, "hunks": [], "changed": 0})
            in_hunk = False
        elif current is None:
            continue
        elif line.startswith("@@"):
            m = HUNK.match(line)
            if m:
                current["hunks"].append((int(m.group(1)), int(m.group(2) or 1)))
                in_hunk = True
        elif not in_hunk:
            current["new"] |= line.startswith("new file mode")
        elif line[:1] in "+-":
            current["changed"] += 1
    return files


def is_test(path: str) -> bool:
    return bool(TEST_PATH.search(path))


def overlaps(a: tuple[int, int], b: tuple[int, int]) -> bool:
    """Whether two old-file ranges (start, length) share a line; an empty range counts as one line."""
    return a[0] < b[0] + max(b[1], 1) and b[0] < a[0] + max(a[1], 1)


def code_features(diff: dict, ref: dict) -> dict:
    """The features of one parsed diff against the parsed reference patch (stale is added later)."""
    source = {p for p, d in diff.items() if p in ref or not (d["new"] or is_test(p))}
    shared = source & set(ref)
    hunks = [(p, h) for p, d in ref.items() for h in d["hunks"]]
    hit = sum(any(overlaps(h, g) for g in diff[p]["hunks"]) for p, h in hunks if p in diff)
    lines = sum(diff[p]["changed"] for p in source)
    ref_lines = sum(d["changed"] for d in ref.values())
    return {"ref_files": len(shared) / max(len(ref), 1),
            "file_jaccard": len(shared) / max(len(source | set(ref)), 1),
            "hunk_overlap": hit / max(len(hunks), 1),
            "size_ratio": float(np.log((lines + 1) / (ref_lines + 1))) if source else 0.0,
            "no_source": float(not source)}


def reference_patches(tasks, source: str) -> dict[str, dict]:
    paths = glob.glob(os.path.expanduser(source))
    if not paths:
        raise SystemExit(f"no SWE-bench Verified table at {source}; pass --source")
    patches = pd.read_parquet(paths[0], columns=["instance_id", "patch"]).set_index("instance_id")["patch"]
    missing = sorted(set(tasks) - set(patches.index))
    if missing:
        raise SystemExit(f"no reference patch for {missing[:5]}")
    return {t: parse_diff(patches[t]) for t in tasks}


def step_table(runs: Path, refs: dict) -> pd.DataFrame:
    """One row per run and step k = 0..n_steps: the code features of the diff in force after k steps."""
    rows = []
    for path in sorted(runs.glob("*/*.traj.json")):
        task = path.parent.name
        if task not in refs:
            continue
        saved = json.loads(path.read_text()).get("info", {}).get("step_diffs", [])
        by_step = {}
        for row in saved:  # as probes.distinct_diffs and make_rounds: non-empty, salvaged
            diff = row.get("diff")
            if row.get("unchanged") or not diff or not diff.strip():
                continue
            patch = salvage(diff)
            if patch.strip():
                by_step[int(row["step"])] = (patch, CUT_MARK in diff)
        n_steps = max([int(r["step"]) for r in saved] or [0])
        text, cut, changed_at = "", False, None
        feats = code_features({}, refs[task])
        best = dict.fromkeys(COMPACT, 0.0)
        for k in range(n_steps + 1):
            if k in by_step and by_step[k][0] != text:
                (text, cut), changed_at = by_step[k], k
                feats = code_features(parse_diff(text), refs[task])
                best = {c: max(best[c], feats[c]) for c in COMPACT}
            stale = float(np.log1p(k - changed_at)) if changed_at is not None else 0.0
            rows.append({"task_id": task, "k": k, "has_diff": float(changed_at is not None), "cut": float(cut),
                         **feats, "stale": stale, **{f"{c}_max": v for c, v in best.items()}})
    return pd.DataFrame(rows)


# --- prediction and scoring ------------------------------------------------------------------


def with_code(rows: pd.DataFrame, base: np.ndarray, code: np.ndarray | None, seed: int,
              probe: bool = True) -> np.ndarray:
    """probe_gain.with_probe with code columns added, standardized on the training folds."""
    clipped = np.clip(base, 1e-4, 1 - 1e-4)
    z = np.log(clipped / (1 - clipped))
    columns = [z, (rows["probe"] == 1).to_numpy(), (rows["probe"] == 0).to_numpy()] if probe else [z]
    X = np.column_stack(columns).astype(float)
    C = np.empty((len(rows), 0)) if code is None else np.asarray(code, dtype=float)
    y = rows["outcome"].to_numpy()
    w = 1 / rows.groupby("task_id")["k"].transform("size").to_numpy()
    tasks = np.array(sorted(rows["task_id"].unique()))
    fold_of = dict(zip(tasks, np.random.default_rng(seed).permutation(len(tasks)) % 5))
    folds = rows["task_id"].map(fold_of).to_numpy()
    out = np.empty(len(rows))
    for m in range(5):
        fit = folds != m
        mean = np.average(C[fit], axis=0, weights=w[fit]) if C.shape[1] else np.empty(0)
        sd = np.sqrt(np.average((C[fit] - mean) ** 2, axis=0, weights=w[fit])) if C.shape[1] else np.empty(0)
        Xm = np.column_stack([X, (C - mean) / np.where(sd > 0, sd, 1.0)])
        model = LogisticRegression(C=100.0, max_iter=1000).fit(Xm[fit], y[fit], sample_weight=w[fit])
        out[~fit] = model.predict_proba(Xm[~fit])[:, 1]
    return np.clip(out, 1e-4, 1 - 1e-4)


def variants(x: pd.DataFrame, bases: dict, seed: int) -> dict:
    """name -> (baseline it is compared with, predictions)."""
    full, compact, running = x[FULL].to_numpy(), x[COMPACT].to_numpy(), x[RUNNING_MAX].to_numpy()
    out = {}
    for b, base in bases.items():
        if b == "constant":
            out["probe only (constant first guess)"] = (None, with_code(x, base, None, seed))
            out["code only (constant first guess)"] = (None, with_code(x, base, full, seed, probe=False))
            out["probe + code (constant first guess)"] = ("probe only (constant first guess)",
                                                          with_code(x, base, full, seed))
            continue
        recal, probe = f"{b}, recalibrated", f"{b}, recalibrated + probe"
        out[recal] = (None, with_code(x, base, None, seed, probe=False))
        out[probe] = (None, with_code(x, base, None, seed))
        out[f"{b}, recalibrated + code"] = (recal, with_code(x, base, full, seed, probe=False))
        out[f"{b}, recalibrated + probe + code"] = (probe, with_code(x, base, full, seed))
        out[f"{b}, recalibrated + compact code"] = (recal, with_code(x, base, compact, seed, probe=False))
        out[f"{b}, recalibrated + probe + compact code"] = (probe, with_code(x, base, compact, seed))
        out[f"{b}, recalibrated + compact code, running max (exploratory)"] = (
            recal, with_code(x, base, running, seed, probe=False))
        out[f"{b}, recalibrated + probe + compact code, running max (exploratory)"] = (
            probe, with_code(x, base, running, seed))
    return out


def swing(rows: pd.DataFrame, f: np.ndarray) -> float:
    """Mean over runs of the total variation of the prediction within the run."""
    g = rows.assign(f=f).sort_values(["task_id", "k"])
    return float(g.groupby("task_id")["f"].apply(lambda s: np.abs(np.diff(s.to_numpy())).sum()).mean())


def best_compute(F: np.ndarray, cost: np.ndarray) -> float:
    return min(op.relative_compute(F, cost, stopping.reach_tracking(F, kappa, pg.FLOOR)) for kappa in op.KAPPAS)


def paired_bootstrap(rows: pd.DataFrame, fa: np.ndarray, fb: np.ndarray, n: int, seed: int) -> dict:
    """Compute of b minus compute of a over tasks resampled with replacement, best kappa each time."""
    Fa, cost = pad_runs(rows.assign(f=fa))
    Fb, _ = pad_runs(rows.assign(f=fb))
    rng = np.random.default_rng(seed)
    diff = np.empty(n)
    for i in range(n):
        idx = rng.integers(0, len(Fa), len(Fa))
        diff[i] = best_compute(Fb[idx], cost[idx]) - best_compute(Fa[idx], cost[idx])
    return {"difference": best_compute(Fb, cost) - best_compute(Fa, cost),
            "5%": np.percentile(diff, 5), "median": np.median(diff), "95%": np.percentile(diff, 95),
            "share of resamples where it saves": (diff < 0).mean()}


def at_share(x: pd.DataFrame, frac: float) -> pd.DataFrame:
    """Each run's row at k = floor(frac * T), as probe_gain.score picks them."""
    T = x.groupby("task_id")["k"].transform("max") + 1
    return x[x["k"] == np.floor(frac * T).astype(int)]


def auc(y, s) -> float:
    return roc_auc_score(y, s) if len(set(y)) == 2 else np.nan


def diagnostics(x: pd.DataFrame, preds: dict) -> pd.DataFrame:
    out = []
    for frac in pg.FRACTIONS[1:]:
        pick = at_share(x, frac)
        y = pick["outcome"]
        out.append({"share of run": frac, "measure": "runs with a diff", "value": pick["has_diff"].mean()})
        out.append({"share of run": frac, "measure": "runs with a source change", "value": 1 - pick["no_source"].mean()})
        out.append({"share of run": frac, "measure": "runs with a probe", "value": pick["probe"].notna().mean()})
        for c in FULL:
            out.append({"share of run": frac, "measure": f"{c}: mean, passing runs", "value": pick.loc[y == 1, c].mean()})
            out.append({"share of run": frac, "measure": f"{c}: mean, failing runs", "value": pick.loc[y == 0, c].mean()})
            out.append({"share of run": frac, "measure": f"{c}: AUC", "value": auc(y, pick[c])})
        # where the tests do not show a pass yet (probe failed or no probe)
        open_ = pick["probe"] != 1
        sub = pick[open_]
        out.append({"share of run": frac, "measure": "tests not passing yet: runs (passing later)",
                    "value": f"{len(sub)} ({int(sub['outcome'].sum())})"})
        for c in FULL:
            out.append({"share of run": frac, "measure": f"tests not passing yet: {c} AUC", "value": auc(sub["outcome"], sub[c])})
        for name, (_, f) in preds.items():
            if "constant" in name or "compact" in name or "recalibrated + code" in name:
                continue
            g = x.assign(f=f).loc[sub.index]
            out.append({"share of run": frac, "measure": f"tests not passing yet: AUC of {name}",
                        "value": auc(g["outcome"], g["f"])})
    return pd.DataFrame(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--runs", type=Path, default=DATA / "runs" / "baseline")
    parser.add_argument("--jsonl", type=Path, default=DATA / "qwen-baseline.jsonl")
    parser.add_argument("--steps", type=Path, default=DATA / "probe_steps.pkl")
    parser.add_argument("--runtime", type=Path, default=HERE.parent / "data" / "predictor" / "runtime" / "all")
    parser.add_argument("--data", type=Path, default=HERE.parent / "data" / "swebench_verified")
    parser.add_argument("--source", default=CACHE, help="SWE-bench Verified test split as parquet")
    parser.add_argument("--replicates", type=int, default=2000)
    parser.add_argument("--seeds", type=int, default=20, help="fold seeds for the noise check")
    parser.add_argument("--bootstrap", type=int, default=2000)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    rt = Runtime.load(args.runtime)
    x = pg.feature_rows(rt, load_trajectories(args.jsonl))
    probes = pd.read_pickle(args.steps).rename(columns={"task": "task_id"})[["task_id", "k", "probe"]]
    x = x.merge(probes, on=["task_id", "k"], how="left")
    refs = reference_patches(sorted(x["task_id"].unique()), args.source)
    code = step_table(args.runs, refs)
    OUT.mkdir(parents=True, exist_ok=True)
    code.to_pickle(OUT / "code_features.pkl")
    x = x.merge(code, on=["task_id", "k"], how="left")
    if x[FULL].isna().any().any():
        raise SystemExit("some steps have no code features")
    print(f"{x['task_id'].nunique()} runs, {len(x)} steps, resolve rate {x.groupby('task_id')['outcome'].first().mean():.3f}; "
          f"{x['has_diff'].mean():.0%} of steps with a diff, {(1 - x['no_source']).mean():.0%} with a source change, "
          f"{x['cut'].mean():.1%} on a salvaged diff")

    bases = {"known tasks": pg.known_task_predictions(rt, x),
             "new tasks": pg.new_task_predictions(x, args.data, args.seed),
             "constant": np.full(len(x), x.groupby("task_id")["outcome"].first().mean())}
    rows = x[["agent", "task_id", "k", "next_cost", "outcome"]]

    preds = variants(x, bases, args.seed)
    for b in ("known tasks", "new tasks"):  # without code columns it is probe_gain.with_probe
        assert np.allclose(preds[f"{b}, recalibrated + probe"][1], pg.with_probe(x, bases[b], args.seed))
    table = pd.DataFrame({name: {"compared with": ref or "", **pg.score(rows, f, args.replicates, args.seed),
                                 "swing per run": swing(rows, f)}
                          for name, (ref, f) in preds.items()}).T
    print(table.drop(columns="compared with").astype(float).round(3).to_string())
    table.to_csv(RESULTS / "code_reader_gain.csv")
    pd.DataFrame({name: f for name, (_, f) in preds.items()}).assign(
        task_id=x["task_id"].to_numpy(), k=x["k"].to_numpy(), outcome=x["outcome"].to_numpy()
    ).to_pickle(OUT / "predictions.pkl")

    boot = pd.DataFrame({name: {"compared with": ref, **paired_bootstrap(rows, preds[ref][1], f, args.bootstrap, args.seed)}
                         for name, (ref, f) in preds.items() if ref}).T
    print("\ncompute difference against the baseline, over resampled tasks:")
    print(boot.to_string())
    boot.to_csv(RESULTS / "code_reader_bootstrap.csv")

    seeds = []
    for s in range(args.seeds):
        for name, (ref, f) in variants(x, bases, s).items():
            sc = pg.score(rows, f, max(args.replicates // 4, 200), s)
            seeds.append({"variant": name, "seed": s, "compute": sc["compute"], "coverage": sc["coverage"]})
    seeds = pd.DataFrame(seeds)
    wide = seeds.pivot(index="seed", columns="variant", values="compute")
    summary = seeds.groupby("variant", sort=False).agg(
        compute_mean=("compute", "mean"), compute_sd=("compute", "std"), compute_min=("compute", "min"),
        compute_max=("compute", "max"), coverage_mean=("coverage", "mean"), coverage_min=("coverage", "min"))
    summary["seeds where it beats its baseline"] = [
        (wide[name] < wide[ref]).mean() if ref else np.nan for name, (ref, _) in preds.items()]
    print(f"\nover {args.seeds} fold seeds:")
    print(summary.round(3).to_string())
    summary.to_csv(RESULTS / "code_reader_seeds.csv")

    diag = diagnostics(x, preds)
    diag.to_csv(RESULTS / "code_reader_features.csv", index=False)
    print("\nfeatures by share of the run:")
    print(diag.to_string(index=False))
    print(f"wrote {RESULTS}/code_reader_{{gain,bootstrap,seeds,features}}.csv and {OUT}/")


if __name__ == "__main__":
    main()
