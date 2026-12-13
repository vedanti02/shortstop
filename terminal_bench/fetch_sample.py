"""Download small samples of the Terminal-Bench 2.0 leaderboard dataset, within a fixed budget.

    .venv/bin/python -I terminal_bench/fetch_sample.py data/tb2_sample meta      # card, metadata, job results
    .venv/bin/python -I terminal_bench/fetch_sample.py data/tb2_sample trials    # 2 trials per submission
    .venv/bin/python -I terminal_bench/fetch_sample.py data/tb2_sample trials --dry-run

Everything is pinned to one revision of harborframework/terminal-bench-2-leaderboard and chosen
from the saved listing (inventory.py), so the planned size is known before anything is fetched.
The script refuses to go past --budget-mb for the whole folder (default 190 MB; the phase-1
limit is 200 MB).

meta    README.md (the dataset card), every submission's metadata.yaml, every job folder's
        config.json and result.json, and the viewer's parquet conversion: a few MB.
trials  for every submission, one passing and one failing trial when the job results say which
        is which (else two trials near the submission's median log size), with the files that
        describe the run: result.json, config.json, exception.txt, trial.log, verifier/reward.txt,
        verifier/ctrf.json, and the agent's own logs. Terminal recordings (recording.cast, *.pane),
        raw LLM request dumps (episode-*/debug.json), tool-result caches, copied task files and
        setup logs are skipped, as is any file over --max-file-mb.

The downloaded files are untrusted data: nothing here executes or imports them.
"""

from __future__ import annotations

import argparse
import json
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pandas as pd
from huggingface_hub import hf_hub_download

REPO = "harborframework/terminal-bench-2-leaderboard"
REVISION = "572b2614be2c0cb2527e14f5b1e4026f1072e6c1"  # main on 2026-05-15, the latest as of 2026-12-12
SKIP = re.compile(r"recording\.cast$|\.pane$|episode-\d+/debug\.json$|/tool-results/|agent/task-meta/"
                  r"|agent/setup/|install\.sh$|\.DS_Store$|subagent-logs/.*debug\.json$")
KEEP_TOP = re.compile(r"^(result\.json|config\.json|exception\.txt|trial\.log|agent_output\.txt"
                      r"|verifier/reward\.txt|verifier/ctrf\.json)$")


def folder_mb(root: Path) -> float:
    return sum(p.stat().st_size for p in root.rglob("*") if p.is_file()) / 1e6


def load_tree(root: Path) -> pd.DataFrame:
    t = pd.read_parquet(root / "tree.parquet")
    t = t[t["branch"] == "main"].copy()
    parts = t["path"].str.split("/")
    return t.assign(depth=parts.str.len(), name=parts.str[-1], submission=parts.str[3],
                    job=parts.str[4], trial=parts.str[5], rest=parts.str[6:].str.join("/"))


def meta_files(t: pd.DataFrame) -> pd.DataFrame:
    top = t["depth"] <= 4
    sub_meta = (t["depth"] == 5) & t["name"].isin(["metadata.yaml", "metadata.yml"])
    job_meta = (t["depth"] == 6) & t["name"].isin(["result.json", "config.json", "metadata.yaml",
                                                   "run-manifest.json", "failure-analysis.md"])
    return t[top | sub_meta | job_meta]


def job_outcomes(root: Path) -> dict[tuple[str, str], float]:
    """(submission, trial) -> reward, from the job-level result.json files already downloaded."""
    out = {}
    base = root / "submissions" / "terminal-bench" / "2.0"
    for path in base.glob("*/*/result.json"):
        submission = path.parts[-3]
        try:
            stats = json.loads(path.read_text(errors="replace")).get("stats", {})
        except (json.JSONDecodeError, OSError):
            continue
        for ev in (stats.get("evals") or {}).values():
            for values in (ev.get("reward_stats") or {}).values():
                for reward, trials in (values or {}).items():
                    for trial in trials or []:
                        try:
                            out[(submission, str(trial))] = float(reward)
                        except ValueError:
                            pass
    return out


def trial_files(t: pd.DataFrame, root: Path, max_file_mb: float) -> pd.DataFrame:
    inside = t[t["depth"] >= 7].copy()
    keep = inside["rest"].str.match(KEEP_TOP) | (
        inside["rest"].str.match(r"^(agent|artifacts)/") & ~inside["rest"].str.contains(SKIP))
    inside = inside[keep & (inside["size"] <= max_file_mb * 1e6)]
    rewards = job_outcomes(root)
    chosen = []
    for sub, g in inside.groupby("submission"):
        size = g.groupby(["job", "trial"])["size"].sum()
        median = size.median()
        order = (size - median).abs().sort_values().index.tolist()  # closest to the median first
        picks = []
        for want in (1.0, 0.0):
            for key in order:
                if rewards.get((sub, key[1])) == want and key not in picks:
                    picks.append(key)
                    break
        for key in order:
            if len(picks) >= 2:
                break
            if key not in picks:
                picks.append(key)
        chosen += [(sub, j, tr) for j, tr in picks]
    chosen = pd.DataFrame(chosen, columns=["submission", "job", "trial"])
    return inside.merge(chosen, on=["submission", "job", "trial"])


def download(paths: list[str], root: Path, workers: int) -> None:
    def one(path: str) -> None:
        hf_hub_download(REPO, path, repo_type="dataset", revision=REVISION, local_dir=root)
    with ThreadPoolExecutor(workers) as pool:
        for i, _ in enumerate(pool.map(one, paths), 1):
            if i % 100 == 0:
                print(f"  {i}/{len(paths)}", flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path, help="data/tb2_sample")
    parser.add_argument("what", choices=["meta", "trials", "parquet"])
    parser.add_argument("--budget-mb", type=float, default=190.0)
    parser.add_argument("--max-file-mb", type=float, default=8.0)
    parser.add_argument("--workers", type=int, default=4, help="parallel HTTP downloads (I/O only)")
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args()
    t = load_tree(args.root)
    if args.what == "parquet":
        if not args.dry_run:
            hf_hub_download(REPO, "default/test/0000.parquet", repo_type="dataset",
                            revision="refs/convert/parquet", local_dir=args.root / "convert_parquet")
        print(f"folder now {folder_mb(args.root):.1f} MB")
        return
    plan = meta_files(t) if args.what == "meta" else trial_files(t, args.root, args.max_file_mb)
    unsafe = plan["path"].map(lambda p: p.startswith("/") or ".." in p.split("/"))
    plan = plan[~unsafe & ~plan["path"].map(lambda p: (args.root / p).exists())]
    have, need = folder_mb(args.root), plan["size"].sum() / 1e6
    print(f"{args.what}: {len(plan)} files, {need:.1f} MB to fetch; folder has {have:.1f} MB; "
          f"budget {args.budget_mb:.0f} MB")
    if args.what == "trials":
        per = plan.groupby("submission").agg(files=("size", "size"), mb=("size", lambda s: s.sum() / 1e6),
                                             trials=("trial", "nunique"))
        print(per.sort_values("mb", ascending=False).head(12).round(2).to_string())
    if have + need > args.budget_mb:
        raise SystemExit("over budget: lower --max-file-mb or pick fewer files")
    if args.dry_run:
        return
    download(plan["path"].tolist(), args.root, args.workers)
    print(f"done; folder now {folder_mb(args.root):.1f} MB")


if __name__ == "__main__":
    main()
