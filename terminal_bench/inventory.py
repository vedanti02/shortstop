"""List every file of the Terminal-Bench 2.0 leaderboard dataset, with sizes, without downloading it.

    .venv/bin/python -I terminal_bench/inventory.py data/tb2_sample            # list (about 2 minutes)
    .venv/bin/python -I terminal_bench/inventory.py data/tb2_sample --summary  # summarize a saved listing

harborframework/terminal-bench-2-leaderboard is a public Apache-2.0 dataset of Harbor job folders:
one folder per leaderboard submission (an agent + model combination), holding one or more job
folders, each with one folder per trial (a task attempt). The listing comes from the Hugging Face
tree API only (paths and sizes); no file content is fetched.

The paths are untrusted strings: they are parsed, never executed or used to build commands.

Output: <out>/tree.parquet (path, size, lfs, branch) and, with --summary, the counts printed and
terminal_bench/results/inventory_by_submission.csv.
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd
from huggingface_hub import HfApi

REPO = "harborframework/terminal-bench-2-leaderboard"
RESULTS = Path(__file__).parent / "results"


def list_tree(revision: str) -> pd.DataFrame:
    api = HfApi()
    rows = []
    for entry in api.list_repo_tree(REPO, repo_type="dataset", revision=revision, recursive=True):
        if type(entry).__name__ != "RepoFile":
            continue
        rows.append({"path": entry.path, "size": int(entry.size or 0), "lfs": entry.lfs is not None})
        if len(rows) % 20000 == 0:
            print(f"  {revision}: {len(rows)} files so far", flush=True)
    df = pd.DataFrame(rows)
    df["branch"] = revision
    return df


def split_path(path: str) -> dict:
    """submissions/<benchmark>/<version>/<submission>/<job>/<trial>/<rest>, as far as present."""
    parts = path.split("/")
    out = {"depth": len(parts), "name": parts[-1]}
    keys = ["root", "benchmark", "version", "submission", "job", "trial"]
    for i, key in enumerate(keys):
        out[key] = parts[i] if i < len(parts) - 1 else None
    out["rest"] = "/".join(parts[len(keys):]) if len(parts) > len(keys) else None
    return out


def summarize(tree: pd.DataFrame) -> None:
    main = tree[tree["branch"] == "main"].copy()
    print(f"main: {len(main)} files, {main['size'].sum() / 1e9:.2f} GB "
          f"({main.loc[main['lfs'], 'size'].sum() / 1e9:.2f} GB in LFS)")
    for branch, g in tree.groupby("branch"):
        print(f"  branch {branch}: {len(g)} files, {g['size'].sum() / 1e9:.2f} GB")
    parts = pd.DataFrame([split_path(p) for p in main["path"]], index=main.index)
    main = pd.concat([main, parts], axis=1)
    print("\npath prefixes (first three levels):")
    print(main.groupby(["root", "benchmark", "version"], dropna=False)["size"]
          .agg(["count", "sum"]).to_string())
    print("\nfile names by count and size (top 40):")
    ext = main["name"].where(~main["name"].str.contains(r"\d{6,}"),
                             main["name"].str.replace(r"\d+", "#", regex=True))
    by_name = main.assign(kind=ext).groupby("kind")["size"].agg(["count", "sum", "median"])
    print(by_name.sort_values("sum", ascending=False).head(40).to_string())

    sub = main[main["submission"].notna()]
    trial_files = sub[sub["name"] == "result.json"]
    trial_results = trial_files[trial_files["trial"].notna() & (trial_files["depth"] >= 7)]
    job_results = trial_files[(trial_files["depth"] == 6)]
    rows = []
    for name, g in sub.groupby("submission"):
        trials = g[g["trial"].notna() & (g["depth"] >= 7)]
        task = trials["trial"].str.replace(r"__[A-Za-z0-9]+$", "", regex=True)
        agent_files = g[g["rest"].fillna("").str.startswith("agent/")]
        rows.append({
            "submission": name,
            "jobs": g["job"].nunique(),
            "trials": trials.groupby(["job", "trial"]).ngroups,
            "trial_results": len(trial_results[trial_results["submission"] == name]),
            "tasks": task.nunique(),
            "files": len(g),
            "mb": g["size"].sum() / 1e6,
            "agent_mb": agent_files["size"].sum() / 1e6,
            "trajectory_json": int((agent_files["name"] == "trajectory.json").sum()),
            "agent_file_kinds": ", ".join(sorted({re.sub(r"\d+", "#", n) for n in agent_files["name"]})[:12]),
            "job_results": len(job_results[job_results["submission"] == name]),
        })
    inv = pd.DataFrame(rows).sort_values("mb", ascending=False)
    RESULTS.mkdir(parents=True, exist_ok=True)
    inv.to_csv(RESULTS / "inventory_by_submission.csv", index=False)
    print(f"\n{len(inv)} submissions, {inv['trials'].sum()} trials, "
          f"tasks per submission: min {inv['tasks'].min()}, median {inv['tasks'].median()}, max {inv['tasks'].max()}")
    print(f"wrote {RESULTS / 'inventory_by_submission.csv'}")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("out", type=Path, help="folder for tree.parquet (data/tb2_sample)")
    parser.add_argument("--summary", action="store_true", help="summarize the saved listing")
    parser.add_argument("--branches", default="main", help="comma-separated revisions to list")
    args = parser.parse_args()
    path = args.out / "tree.parquet"
    if not args.summary:
        frames = [list_tree(b) for b in args.branches.split(",")]
        tree = pd.concat(frames, ignore_index=True)
        args.out.mkdir(parents=True, exist_ok=True)
        tree.to_parquet(path)
        print(f"wrote {path}: {len(tree)} files")
    summarize(pd.read_parquet(path))


if __name__ == "__main__":
    main()
