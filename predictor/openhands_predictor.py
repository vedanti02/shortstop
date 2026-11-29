"""A predictor trained on OpenHands runs: test file, training folds, checks and batch simulations.

Vedanti's check (openhands_check.py) found that the runtime models, trained on 37 mini-swe-agent
submissions on SWE-bench Verified, do not transfer to OpenHands runs: on two batches of 500
Nebius tasks (Qwen3-Coder-480B, OpenHands 0.54, SWE-rebench tasks) early stopping costs 111 to
126% of full runs. This script, with the existing training scripts, trains the models on
OpenHands runs instead, held out by task, and runs her check on them:

    python predictor/openhands_predictor.py folds                 # 1. her test file, training folds
    python predictor/train_lgbm.py --data data/openhands_folds --features gold_notask \\
        --split loao --all-tasks --out data/predictor/openhands   # 2. held-out success predictions
    python predictor/openhands_predictor.py signal                # 3. prediction quality, variance profile
    python predictor/cost_aware.py --features data/openhands_folds/features_rich.pkl \\
        --predictions data/predictor/openhands/predictions_gold_notask_loao.pkl \\
        --name openhands_cost_aware --no-task-features            # 4. remaining cost and kappa per fold
    python predictor/openhands_predictor.py designs               # 5. compute per held-out batch
    python predictor/export.py runtime --features data/openhands_folds/features_rich.pkl \\
        --name openhands --all-tasks --no-task-features \\
        --kappas predictor/results/openhands_cost_aware.csv \\
        --gold-meta data/meta/swebench_verified.parquet data/meta/swerebench_gold.parquet
    python -I predictor/openhands_check.py --runtime data/predictor/runtime/openhands \\
        --runs data/openhands/nebius_eval12k.jsonl.gz --name openhands_trained \\
        --kappas predictor/results/openhands_cost_aware.csv      # 7. her test, new models

Decisions (see "An OpenHands-trained predictor" in predictor/README.md):

- The test set is Vedanti's: the first 12,000 Nebius runs as `convert_openhands.py nebius
  --max-runs 12000` writes them, each task's first run, the first 1,000 tasks in sorted order,
  two batches of 500. `folds` copies those runs line for line from the full conversion (rerunning
  the converter with --max-runs would overwrite the full file), and no run of those tasks enters
  the training file.
- Training data is the other Nebius runs. CoderForge is the same model but not the same setup: on
  the 4,044 tasks both datasets share it solves 71.0% against Nebius's 48.9%. `--coderforge` adds
  its SWE-rebench and SWE-smith runs for an ablation (R2E-Gym tasks have no gold patch).
- Training folds are groups of repositories, so a held-out fold looks like the test set, most of
  whose tasks come from repositories with no training task. Each fold is labelled as an agent,
  so the leave-one-agent-out code of train_lgbm.py and cost_aware.py holds out a fold.
- The task's solve rate among other agents is left out: with one model it is undefined.

Output: data/openhands/nebius_eval12k.jsonl.gz, data/openhands_folds/{features_rich.pkl,
folds.csv, test_tasks.txt}, predictor/results/openhands_{folds,cv_signal,variance_profile,
cv_designs}.csv, and logs in data/predictor/openhands/logs/.
"""

from __future__ import annotations

import argparse
import gzip
import hashlib
import json
import logging
import re
import subprocess
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(REPO / "coverage"))
sys.path.insert(0, str(HERE))

RESULTS = HERE / "results"
LOGS = REPO / "data" / "predictor" / "openhands" / "logs"
FOLD_AGENT = "openhands-fold-{}"
GO_SHARE = 0.70  # the proposal's rule: under 70% of increment variance in the last two steps -> go
log = logging.getLogger("shortstop.openhands")


def setup_logging(name: str) -> None:
    """Log to the console and to data/predictor/openhands/logs/<name>.log, with timestamps."""
    LOGS.mkdir(parents=True, exist_ok=True)
    fmt = logging.Formatter("%(asctime)s %(levelname)s %(message)s", "%Y-%m-%d %H:%M:%S")
    for handler in (logging.StreamHandler(sys.stdout), logging.FileHandler(LOGS / f"{name}.log")):
        handler.setFormatter(fmt)
        log.addHandler(handler)
    log.setLevel(logging.INFO)
    log.info("start %s at commit %s: %s", name, git_commit(), " ".join(sys.argv))


def git_commit() -> str:
    try:
        return subprocess.run(["git", "rev-parse", "--short", "HEAD"], cwd=REPO, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return "unknown"


# --- tasks, repositories, folds ---------------------------------------------------------------

def base_task(task_id: str) -> str:
    """The task of a run id "<instance_id>@<run>"."""
    return task_id.split("@")[0]


SMITH = re.compile(r"^(.+?__.+?)_[0-9a-f]{7,}_")  # SWE-smith: owner__repo_<commit>_<mutation>


def repo_of(task: str) -> str:
    """owner__repo for a SWE-rebench or SWE-bench instance id (owner__repo-1234) or a SWE-smith task."""
    m = SMITH.match(task)
    return m.group(1) if m else task.rsplit("-", 1)[0]


def write_eval_runs(src: Path, dst: Path, max_runs: int) -> dict[str, tuple[int, int]]:
    """Copy the first `max_runs` runs of a converted file line for line, as the converter writes
    them with --max-runs. Returns each task's first run there: task -> (run number, outcome)."""
    first: dict[str, tuple[int, int]] = {}
    runs, key = 0, None
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".tmp")
    with gzip.open(src, "rt") as f, gzip.open(tmp, "wt") as out:
        for line in f:
            step = json.loads(line)
            if step["task_id"] != key:
                if runs == max_runs:
                    break
                runs, key = runs + 1, step["task_id"]
                task, _, run = key.partition("@")
                if task not in first or int(run or 0) < first[task][0]:
                    first[task] = (int(run or 0), int(step["outcome"]))
            out.write(line)
    if runs < max_runs:
        tmp.unlink()
        raise SystemExit(f"{src} has only {runs} runs, fewer than {max_runs}")
    tmp.rename(dst)
    return first


def test_tasks(first: dict, batch: int, batches: int) -> list[str]:
    """The tasks of Vedanti's batches: sorted, the first batch * batches, whole batches only
    (openhands_check.one_run_per_task)."""
    tasks = sorted(first)[: batch * batches]
    if len(tasks) < batch:
        raise SystemExit(f"only {len(tasks)} tasks; convert more runs or lower --batch")
    return tasks[: len(tasks) // batch * batch]


def assign_folds(tasks: pd.DataFrame, k: int) -> pd.Series:
    """Fold 1..k for each task, by repository: repositories largest first (ties in a fixed
    pseudo-random order), each to the fold with the fewest runs so far. tasks: task, repo, runs."""
    size = tasks.groupby("repo")["runs"].sum()
    order = sorted(size.index, key=lambda r: (-size[r], hashlib.sha1(r.encode()).hexdigest()))
    load, fold_of = np.zeros(k), {}
    for repo in order:
        i = int(np.argmin(load))
        fold_of[repo] = i + 1
        load[i] += size[repo]
    return tasks["repo"].map(fold_of)


def training_rows(feats: pd.DataFrame, test: set[str], k: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Feature rows without any run of the test tasks, with the agent column replaced by the
    fold ("openhands-fold-<i>") and the original agent kept as `source`. Returns the rows and a
    table of tasks: task, repo, runs, solved (mean outcome), fold."""
    task = feats["task_id"].astype(str).map(base_task)
    rows = feats[~task.isin(test)].copy()
    rows["task"] = task[~task.isin(test)]
    rows["source"] = rows["agent"].astype(str)
    first = rows[rows["k"] == 0]
    table = (first.groupby("task").agg(runs=("task_id", "size"), solved=("outcome", "mean"))
             .reset_index())
    table["repo"] = table["task"].map(repo_of)
    table["fold"] = assign_folds(table, k)
    rows["agent"] = rows["task"].map(table.set_index("task")["fold"]).map(lambda i: FOLD_AGENT.format(int(i)))
    return rows.drop(columns=["task"]), table


def coderforge_rows(path: Path, test: set[str], table: pd.DataFrame, k: int, frac: float = 1.0) -> pd.DataFrame:
    """CoderForge's SWE-rebench and SWE-smith rows for the ablation, in the fold of their task's
    repository (a hash of the repository when Nebius has none). Run ids get a "cf:" prefix: the
    same task can have a run "<task>@0" in both datasets, and they now share a fold label.
    frac keeps that share of the runs, chosen by a hash of the run id."""
    cf = pd.read_pickle(path)
    cf = cf[~cf["agent"].astype(str).str.endswith("R2E_Gym")].copy()
    if frac < 1:
        run_id = cf["agent"].astype(str) + "/" + cf["task_id"].astype(str)
        keep = run_id.map(lambda r: int(hashlib.sha1(r.encode()).hexdigest()[:8], 16) / 16**8 < frac)
        cf = cf[keep.to_numpy()].copy()
    task = cf["task_id"].astype(str).map(base_task)
    cf = cf[~task.isin(test)].copy()
    repo = task[cf.index].map(repo_of)
    by_repo = table.drop_duplicates("repo").set_index("repo")["fold"]
    hashed = repo.map(lambda r: int(hashlib.sha1(r.encode()).hexdigest(), 16) % k + 1)
    fold = repo.map(by_repo).fillna(hashed).astype(int)
    cf["source"] = cf["agent"].astype(str)
    cf["agent"] = fold.map(lambda i: FOLD_AGENT.format(i))
    cf["task_id"] = "cf:" + cf["task_id"].astype(str)
    return cf


def check_split(rows: pd.DataFrame, test: set[str]) -> None:
    """No test task in training, every task and every repository in one fold."""
    task = rows["task_id"].astype(str).str.removeprefix("cf:").map(base_task)
    leaked = set(task) & test
    if leaked:
        raise AssertionError(f"{len(leaked)} test tasks in the training rows, e.g. {sorted(leaked)[:3]}")
    per_task = pd.DataFrame({"task": task, "agent": rows["agent"]}).drop_duplicates()
    if per_task["task"].duplicated().any():
        raise AssertionError("a task is in two folds")
    nebius = rows["source"].str.startswith("nebius").to_numpy()
    per_repo = pd.DataFrame({"repo": task[nebius].map(repo_of), "agent": rows["agent"][nebius]}).drop_duplicates()
    if per_repo["repo"].duplicated().any():
        raise AssertionError("a repository is in two folds")


def cmd_folds(args) -> None:
    first = write_eval_runs(args.runs, args.eval_file, args.eval_runs)
    test = test_tasks(first, args.batch, args.batches)
    for b in range(len(test) // args.batch):
        part = test[args.batch * b: args.batch * (b + 1)]
        log.info("test batch %d: %d tasks, first-run solve rate %.3f", b, len(part),
                 np.mean([first[t][1] for t in part]))
    log.info("wrote %s: the first %d runs, %d tasks", args.eval_file, args.eval_runs, len(first))

    feats = pd.read_pickle(args.features)
    log.info("read %s: %d rows", args.features, len(feats))
    rows, table = training_rows(feats, set(test), args.folds)
    del feats
    if args.coderforge:
        cf = coderforge_rows(args.coderforge, set(test), table, args.folds, args.coderforge_frac)
        log.info("CoderForge ablation: %d rows (%d runs) added", len(cf), int((cf["k"] == 0).sum()))
        rows = pd.concat([rows, cf], ignore_index=True)
    check_split(rows, set(test))

    args.out.mkdir(parents=True, exist_ok=True)
    rows.to_pickle(args.out / "features_rich.pkl")
    table.to_csv(args.out / "folds.csv", index=False)
    (args.out / "test_tasks.txt").write_text("\n".join(test) + "\n")
    first_rows = rows[rows["k"] == 0]
    summary = (first_rows.groupby(["agent", "source"])
               .agg(tasks=("task_id", lambda s: s.map(base_task).nunique()), runs=("task_id", "size"),
                    solve_rate=("outcome", "mean")).reset_index())
    summary["repositories"] = summary["agent"].map(table.groupby("fold")["repo"].nunique()
                                                    .rename(lambda i: FOLD_AGENT.format(i)))
    counts = rows.groupby(["agent", "source"]).size().rename("rows").reset_index()
    summary = summary.merge(counts, on=["agent", "source"], how="left")
    test_rows = pd.DataFrame([{"agent": "test (Vedanti's batches)", "source": "nebius", "tasks": len(test),
                               "runs": len(test), "solve_rate": np.mean([first[t][1] for t in test]),
                               "repositories": len({repo_of(t) for t in test}), "rows": np.nan}])
    summary = pd.concat([summary, test_rows], ignore_index=True)
    summary.to_csv(RESULTS / f"{args.name}.csv", index=False)
    log.info("folds:\n%s", summary.round(3).to_string(index=False))
    log.info("wrote %s (%d rows), folds.csv, test_tasks.txt; %s", args.out / "features_rich.pkl", len(rows),
             RESULTS / f"{args.name}.csv")


# --- held-out prediction quality and the proposal's variance-profile test --------------------

def first_runs(pred: pd.DataFrame) -> pd.DataFrame:
    """Each task's first run (lowest run number) per agent, as Vedanti's test keeps."""
    tid = pred["task_id"].astype(str)
    parts = tid.str.split("@", n=1, expand=True)
    run = parts[1] if 1 in parts.columns else pd.Series(np.nan, index=parts.index)
    runs = pd.DataFrame({"agent": pred["agent"].to_numpy(), "task": parts[0].to_numpy(),
                         "run": pd.to_numeric(run, errors="coerce").fillna(0).to_numpy(),
                         "task_id": tid.to_numpy()}).drop_duplicates(["agent", "task_id"])
    keep = runs.sort_values(["run", "task_id"]).drop_duplicates(["agent", "task"])
    return pred[tid.isin(set(keep["task_id"]))]


def variance_profile(pred: pd.DataFrame) -> dict:
    """The proposal's go/no-go test (slide 6). With f_T = Y, the run's increments are
    f_1 - f_0, ..., Y - f_{T-1}; the shares of their total squared size that fall on the last
    step, on the last two, and by normalized position t / T."""
    p = pred.sort_values(["agent", "task_id", "k"]).reset_index(drop=True)
    g = p.groupby(["agent", "task_id"], sort=False)
    nxt = g["f"].shift(-1)
    nxt = nxt.where(nxt.notna(), p["outcome"].astype(float))
    d2 = (nxt - p["f"].astype(float)) ** 2
    from_end = g.cumcount(ascending=False)
    pos = (p["k"] + 1) / g["k"].transform("size")
    total = float(d2.sum())
    out = {"runs": int(g.ngroups), "share_last_1": float(d2[from_end == 0].sum()) / total,
           "share_last_2": float(d2[from_end <= 1].sum()) / total}
    for q in (0.5, 0.75, 0.9):
        out[f"share_before_{q}"] = float(d2[pos <= q].sum()) / total
    return out


def cmd_signal(args) -> None:
    from tool_ab_check import signal

    pred = pd.read_pickle(args.predictions)
    added = pred["task_id"].astype(str).str.startswith("cf:")
    if added.any():  # the CoderForge ablation trains on them; the check scores Nebius runs only
        log.info("scoring Nebius runs only: %d CoderForge rows left out", int(added.sum()))
        pred = pred[~added.to_numpy()]
    first = first_runs(pred)
    log.info("read %s: %d rows, %d runs; %d first runs", args.predictions, len(pred),
             pred.groupby(["agent", "task_id"]).ngroups, first.groupby(["agent", "task_id"]).ngroups)
    sig = signal(first, "as trained")
    sig.to_csv(RESULTS / f"{args.name}_signal.csv", index=False)
    cols = ["solve_rate", "mean_f0", "brier_0.0", "brier_0.25", "brier_0.5", "brier_0.75", "auc_0.0", "auc_0.5"]
    log.info("held-out quality, each fold's first runs:\n%s", sig[["agent", *cols]].round(3).to_string(index=False))
    ref = RESULTS / "openhands_signal.csv"
    if ref.exists():
        r = pd.read_csv(ref)
        r = r[r["calibration"] == "as trained"]
        log.info("Vedanti's test, Verified-trained models as trained:\n%s",
                 r[["agent", *cols]].round(3).to_string(index=False))

    rows = [{"data": "openhands folds, first runs", **variance_profile(first)},
            {"data": "openhands folds, all runs", **variance_profile(pred)}]
    for agent, g in first.groupby("agent"):
        rows.append({"data": f"{agent}, first runs", **variance_profile(g)})
    if args.reference.exists():
        rows.append({"data": "SWE-bench Verified, 37 held-out agents (reference)",
                     **variance_profile(pd.read_pickle(args.reference))})
    prof = pd.DataFrame(rows)
    prof.to_csv(RESULTS / f"{args.name}_variance_profile.csv", index=False)
    log.info("variance profile:\n%s", prof.round(3).to_string(index=False))
    share = prof.loc[0, "share_last_2"]
    log.info("proposal's gate (slide 6): %.1f%% of increment variance in the last two steps -> %s",
             100 * share, "GO (under 70%)" if share < GO_SHARE else "NO-GO (70% or more): expect little saving")


# --- compute and coverage per held-out batch ---------------------------------------------------

def batches_of(pred: pd.DataFrame, batch: int) -> pd.DataFrame:
    """First runs only; each fold's tasks, sorted, cut into whole batches of `batch` tasks,
    each batch relabelled as an agent "<fold>-batch-<j>"."""
    first = first_runs(pred).copy()
    task = first["task_id"].astype(str).map(base_task)
    label = pd.Series(index=first.index, dtype=object)
    for agent in sorted(first["agent"].unique()):
        tasks = sorted(task[first["agent"] == agent].unique())
        for j in range(len(tasks) // batch):
            chosen = set(tasks[batch * j: batch * (j + 1)])
            label[(first["agent"] == agent) & task.isin(chosen)] = f"{agent}-batch-{j}"
    first["fold"] = first["agent"]
    first["agent"] = label
    return first[first["agent"].notna()]


def cmd_designs(args) -> None:
    from balanced import simulate
    from tool_ab_check import calibrate, run_arrays

    inputs = pd.read_pickle(args.inputs)
    tuned = pd.read_csv(args.kappas)
    rule = {"tracking": "tracking", "cost-aware": "+ predicted cost"}
    batches = batches_of(inputs, args.batch)
    labels = sorted(batches["agent"].unique())
    fold = batches.drop_duplicates("agent").set_index("agent")["fold"]
    log.info("%d batches of %d tasks from %d folds", len(labels), args.batch, fold.nunique())
    jobs, keys = [], []
    for c in ["as trained", "cross-fit"]:
        variant = calibrate(batches, c)[0]
        for i, a in enumerate(labels):
            kappas = {p: float(tuned[(tuned["agent"] == fold[a]) & (tuned["rule"] == r)]["kappa"].iloc[0])
                      for p, r in rule.items()}
            jobs.append((a, *run_arrays(variant[variant["agent"] == a]), kappas, args.replicates, [], i, [50]))
            keys.append(c)
    with Pool(args.workers) as pool:
        out = pool.map(simulate, jobs)
    des = pd.DataFrame([{"calibration": c, **row} for c, rows in zip(keys, out) for row in rows])
    des.to_csv(RESULTS / f"{args.name}.csv", index=False)
    geo = lambda s: float(np.exp(np.log(s).mean()))
    s = des.groupby(["calibration", "policy", "design", "interval"], sort=False).agg(
        compute=("relative_compute_reported", geo), worst=("relative_compute_reported", "max"),
        below_full=("relative_compute_reported", lambda r: f"{int((r < 1).sum())}/{len(r)}"),
        coverage=("coverage", "mean"), worst_coverage=("coverage", "min"),
        max_abs_bias=("bias", lambda b: b.abs().max()))
    with pd.option_context("display.width", 200):
        log.info("held-out batches (%d replicates each): compute for the reported width, geometric "
                 "mean over batches\n%s", args.replicates, s.round(3).to_string())
    log.info("wrote %s", RESULTS / f"{args.name}.csv")


def main(argv=None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    sub = parser.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("folds", help="Vedanti's test file and the training folds")
    f.add_argument("--runs", type=Path, default=Path("data/openhands/nebius.jsonl.gz"))
    f.add_argument("--features", type=Path, default=Path("data/openhands/features_rich.pkl"))
    f.add_argument("--eval-file", type=Path, default=Path("data/openhands/nebius_eval12k.jsonl.gz"))
    f.add_argument("--eval-runs", type=int, default=12000, help="the --max-runs of her conversion")
    f.add_argument("--batch", type=int, default=500)
    f.add_argument("--batches", type=int, default=2)
    f.add_argument("--folds", type=int, default=5)
    f.add_argument("--coderforge", type=Path, help="add CoderForge's feature rows (ablation)")
    f.add_argument("--coderforge-frac", type=float, default=1.0, help="share of CoderForge runs to add")
    f.add_argument("--out", type=Path, default=Path("data/openhands_folds"))
    f.add_argument("--name", default="openhands_folds")
    s = sub.add_parser("signal", help="held-out prediction quality and the variance-profile test")
    s.add_argument("--predictions", type=Path,
                   default=Path("data/predictor/openhands/predictions_gold_notask_loao.pkl"))
    s.add_argument("--reference", type=Path, default=Path("data/predictor/predictions_gold_loao.pkl"))
    s.add_argument("--name", default="openhands_cv")
    d = sub.add_parser("designs", help="compute and coverage per held-out batch")
    d.add_argument("--inputs", type=Path, default=Path("data/predictor/openhands_cost_aware_inputs.pkl"))
    d.add_argument("--kappas", type=Path, default=RESULTS / "openhands_cost_aware.csv")
    d.add_argument("--batch", type=int, default=500)
    d.add_argument("--replicates", type=int, default=1000)
    d.add_argument("--workers", type=int, default=6)
    d.add_argument("--name", default="openhands_cv_designs")
    args = parser.parse_args(argv)
    setup_logging(f"openhands_predictor_{args.cmd}")
    {"folds": cmd_folds, "signal": cmd_signal, "designs": cmd_designs}[args.cmd](args)


if __name__ == "__main__":
    main()
