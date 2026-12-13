"""What each submission keeps inside a trial folder, from the saved listing (no downloads).

    .venv/bin/python -I terminal_bench/layout.py data/tb2_sample/tree.parquet

Paths inside a trial are normalized (digits -> #, long hex or UUID names -> <id>) so that, e.g.,
agent/episode-12/response.txt and agent/episode-3/response.txt count as one pattern. For each
submission and pattern: the number of files, how many trials have one, and the total size.
This shows where the per-step logs are (trajectory.json, episode folders, CLI transcripts,
session .jsonl files) and how big they are.

Output: terminal_bench/results/trial_layout.csv
"""

from __future__ import annotations

import argparse
import re
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).parent / "results"
HEX = re.compile(r"[0-9a-f]{8}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{4}-?[0-9a-f]{12}|[0-9a-f]{24,}|call_[A-Za-z0-9]+")
DIGITS = re.compile(r"\d+")


def normalize(rest: str) -> str:
    return DIGITS.sub("#", HEX.sub("<id>", rest))


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("tree", type=Path)
    args = parser.parse_args()
    t = pd.read_parquet(args.tree)
    t = t[t["branch"] == "main"]
    parts = t["path"].str.split("/")
    t = t.assign(submission=parts.str[3], job=parts.str[4], trial=parts.str[5],
                 depth=parts.str.len(), rest=parts.str[6:].str.join("/"))
    trials = t[t["depth"] >= 7].copy()
    trials["pattern"] = trials["rest"].map(normalize)
    n_trials = trials.drop_duplicates(["submission", "job", "trial"]).groupby("submission").size()
    out = (trials.groupby(["submission", "pattern"])
           .agg(files=("size", "size"), mb=("size", lambda s: s.sum() / 1e6),
                trials_with=("trial", lambda s: s.nunique()))
           .reset_index())
    out["trials"] = out["submission"].map(n_trials)
    out = out.sort_values(["submission", "mb"], ascending=[True, False])
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "trial_layout.csv", index=False)
    print(f"wrote {RESULTS / 'trial_layout.csv'}: {len(out)} rows")
    for sub, g in out.groupby("submission"):
        top = g.head(9)
        items = "; ".join(f"{r.pattern} ({r.files}, {r.mb:.0f}MB)" for r in top.itertuples())
        print(f"{sub} [{g['trials'].iloc[0]} trials]: {items}")


if __name__ == "__main__":
    main()
