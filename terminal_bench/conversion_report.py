"""Summary and cross-checks of the phase-2a conversion (convert_tb2.py run), for the record.

    .venv/bin/python -I terminal_bench/conversion_report.py

Reads data/tb2/status.csv (one row per converted submission) and the output files, and checks
that they agree: every trial of the submission is in trials/<name>.parquet, the steps file holds
one run per trial and as many steps as the feature file has rows, and each step's tokens are
non-negative. Split-independent only: no statistic here is broken down by development or test.

Output: terminal_bench/results/tb2_conversion_status.csv and the totals printed.
"""

from __future__ import annotations

import gzip
import json
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "data" / "tb2"
RESULTS = Path(__file__).parent / "results"
COLUMNS = ["submission", "tier", "parser", "tokens", "exit_codes_logged", "trials", "with_log", "parsed",
           "placeholders", "parse_errors", "steps", "steps_median", "steps_max", "outcome_checked",
           "outcome_mismatch", "in_total_known", "ratio_in_median", "ratio_in_within_10pct",
           "tokens_logged_share", "rc_share", "elapsed_known_share", "episodes_match", "zero_cost_steps",
           "tokens_per_trial_median", "raw_mb", "download_s", "convert_s", "flag"]


def cross_check(name: str) -> dict:
    trials = pd.read_parquet(OUT / "trials" / f"{name}.parquet")
    feats = pd.read_pickle(OUT / "features" / f"{name}.pkl")
    runs, steps, negative, bad_order = set(), 0, 0, 0
    last = {}
    with gzip.open(OUT / "steps" / f"{name}.jsonl.gz", "rt") as f:
        for line in f:
            r = json.loads(line)
            runs.add(r["task_id"])
            steps += 1
            negative += r["tokens_in"] < 0 or r["tokens_out"] < 0
            bad_order += r["step"] != last.get(r["task_id"], 0) + 1
            last[r["task_id"]] = r["step"]
    return {"files_trials": len(trials), "files_runs": len(runs), "files_steps": steps,
            "feature_rows": len(feats), "negative_tokens": int(negative), "step_order_errors": int(bad_order),
            "steps_mb": (OUT / "steps" / f"{name}.jsonl.gz").stat().st_size / 1e6,
            "consistent": len(trials) == len(runs) and steps == len(feats) and not negative and not bad_order}


def main() -> None:
    status = pd.read_csv(OUT / "status.csv")
    checks = pd.DataFrame([{"submission": n, **cross_check(n)} for n in status["submission"]])
    out = status[[c for c in COLUMNS if c in status]].merge(checks, on="submission")
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.sort_values(["tier", "submission"]).to_csv(RESULTS / "tb2_conversion_status.csv", index=False)
    pd.set_option("display.width", 250)
    pd.set_option("display.max_rows", 100)
    show = out.assign(submission=out["submission"].str.slice(0, 34))
    print(show[["submission", "parser", "tokens", "trials", "parsed", "placeholders", "parse_errors", "steps",
                "outcome_mismatch", "ratio_in_median", "rc_share", "elapsed_known_share", "consistent"]]
          .round(3).to_string(index=False))
    failures = OUT / "failures.csv"
    if failures.exists():
        print("\nfailures:\n" + pd.read_csv(failures).to_string(index=False))
    size = sum(p.stat().st_size for p in OUT.rglob("*") if p.is_file()) / 1e9
    print(f"\n{len(out)} submissions, {int(out['trials'].sum())} trials, {int(out['parsed'].sum())} parsed, "
          f"{int(out['placeholders'].sum())} placeholders, {int(out['parse_errors'].sum())} parse errors, "
          f"{int(out['steps'].sum())} steps; outcome mismatches {int(out['outcome_mismatch'].sum())} of "
          f"{int(out['outcome_checked'].sum())} checked; all files consistent: {bool(out['consistent'].all())}; "
          f"download {out['download_s'].sum() / 60:.0f} min, conversion {out['convert_s'].sum() / 60:.1f} min, "
          f"raw downloaded {out['raw_mb'].sum() / 1e3:.2f} GB; data/tb2 now {size:.2f} GB")
    print(f"wrote {RESULTS / 'tb2_conversion_status.csv'}")


if __name__ == "__main__":
    main()
