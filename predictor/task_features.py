"""Task-level columns for guessing how hard a SWE-bench Verified task is, from the task alone.

    python -I predictor/task_features.py build     # -> data/predictor/new_tasks/task_features.pkl
    python -I predictor/task_features.py check     # how well each group ranks runs on new tasks

The source is the full SWE-bench Verified table (issue text, hints, reference patch, tests and the
annotators' time-to-fix estimate), read from the local Hugging Face cache that
openhands_plugin/swebench/run_modal.py fills; pass --source for another copy of
princeton-nlp/SWE-bench_Verified's test split. Nothing here uses any agent's run.

Groups (column prefix), as new_tasks.py --task-cols names them:
    patch  (p_)   the reference patch: files, hunks, lines, functions touched, new definitions
    tests  (t_)   the test patch and the tests that must flip or keep passing
    issue  (i_)   the issue text: length, code, tracebacks, a proposed diff, and whether it names
                  the files and functions the reference patch changes (how easy it is to locate)
    hints  (h_)   the length of the hints text (comments on the issue; agents do not see them)
    human  (hd_)  the annotators' time-to-fix bucket. Not available for a new task, so only a
                  ceiling: if even this barely helps, reading the task cannot help much.
    llm    (l_)   every LLM column of llm_difficulty.py, added when
                  data/predictor/new_tasks/llm_ratings.csv exists:
    plain  (l_plain_) an LLM's guess of the chance an agent resolves the task, from the issue alone
                  (l_plain_issue) or with the reference patch (l_plain_patch)
    geval  (l_g_) its G-Eval rubric scores (l_g_<prompt>_<criterion>), from Qwen3-Coder-30B
    geval32 (l_q32_) the same from Qwen3-32B (babel_llm.sh geval32)
    emb    (e_)   principal components of an open model's embedding of the task (llm_embed.py),
                  added for every data/predictor/new_tasks/llm_embed_<tag>.csv
    jev    (j_)   Jev's one-pass decisions (jev_judge.py): P(an agent resolves it) and an expected
                  0-5 difficulty, from the issue or with the reference fix, for every
                  data/predictor/new_tasks/jev_ratings_<tag>.csv

`check` fits a ridge regression of each task's solve-rate logit (among the other agents) on one
group at a time, holding out repositories in the folds of new_tasks.py, and reports the AUC of
the guess for each held-out agent's runs (mean over agents) and its rank correlation with the
solve rate. The reference point is the three task columns the predictor already has (gold patch
lines and files, tests to flip).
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
from scipy.stats import spearmanr
from sklearn.linear_model import RidgeCV
from sklearn.metrics import roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parent))
from new_tasks import REPO_FOLDS, TASK_GROUPS, TASK_TABLE, task_folds

CACHE = "~/.cache/huggingface/hub/datasets--princeton-nlp--SWE-bench_Verified/snapshots/*/data/test-*.parquet"
DIFFICULTY = {"<15 min fix": 0, "15 min - 1 hour": 1, "1-4 hours": 2, ">4 hours": 3}
NAME = re.compile(r"\b(?:def|class)\s+(\w+)")


def diff_stats(patch: str) -> dict:
    files, hunks, contexts, names = [], [], set(), set()
    added = removed = new_defs = 0
    for line in patch.splitlines():
        if line.startswith("diff --git"):
            files.append(line.split(" b/")[-1])
        elif line.startswith("@@"):
            hunks.append(0)
            context = line.split("@@")[-1].strip()
            if context:
                contexts.add(context)
                names.update(NAME.findall(context))
        elif line.startswith("+") and not line.startswith("+++"):
            added += 1
            if hunks:
                hunks[-1] += 1
            if re.match(r"\+\s*(def|class)\s", line):
                new_defs += 1
            names.update(NAME.findall(line))
        elif line.startswith("-") and not line.startswith("---"):
            removed += 1
            if hunks:
                hunks[-1] += 1
            names.update(NAME.findall(line))
    return {"files": files, "hunks": len(hunks), "max_hunk": max(hunks, default=0),
            "contexts": len(contexts), "names": names, "added": added, "removed": removed,
            "new_defs": new_defs}


def mentions(text: str, words) -> float:
    words = [w for w in words if len(w) > 3]
    return float(np.mean([w in text for w in words])) if words else 0.0


def task_row(task: pd.Series) -> dict:
    issue = task["problem_statement"] or ""
    gold, tests = diff_stats(task["patch"]), diff_stats(task["test_patch"])
    lines = issue.splitlines()
    code_lines = sum(ln.startswith(("    ", "\t", ">>>")) for ln in lines)
    return {
        "p_files": len(gold["files"]),
        "p_nonpy_files": sum(not f.endswith(".py") for f in gold["files"]),
        "p_hunks": gold["hunks"],
        "p_max_hunk": np.log1p(gold["max_hunk"]),
        "p_contexts": gold["contexts"],
        "p_added": np.log1p(gold["added"]),
        "p_removed": np.log1p(gold["removed"]),
        "p_new_defs": gold["new_defs"],
        "t_files": len(tests["files"]),
        "t_added": np.log1p(tests["added"]),
        "t_new_tests": tests["new_defs"],
        "t_f2p": np.log1p(len(json.loads(task["FAIL_TO_PASS"]))),
        "t_p2p": np.log1p(len(json.loads(task["PASS_TO_PASS"]))),
        "i_chars": np.log1p(len(issue)),
        "i_lines": np.log1p(len(lines)),
        "i_code_blocks": issue.count("```") // 2,
        "i_code_share": code_lines / max(len(lines), 1),
        "i_traceback": float("Traceback (most recent call last)" in issue),
        "i_error_words": np.log1p(len(re.findall(r"\w*(?:Error|Exception)\b", issue))),
        "i_urls": np.log1p(issue.count("http")),
        "i_has_diff": float("diff --git" in issue or "```diff" in issue or "--- a/" in issue),
        "i_names_file": mentions(issue, [os.path.basename(f) for f in gold["files"]]),
        "i_names_path": mentions(issue, [f.rsplit(".", 1)[0].replace("/", ".") for f in gold["files"]]
                                 + gold["files"]),
        "i_names_function": mentions(issue, gold["names"]),
        "h_chars": np.log1p(len(task["hints_text"] or "")),
        "hd_difficulty": DIFFICULTY[task["difficulty"]],
    }


def build(source: str) -> None:
    paths = glob.glob(os.path.expanduser(source))
    if not paths:
        raise SystemExit(f"no SWE-bench Verified table at {source}; pass --source")
    tasks = pd.read_parquet(paths[0])
    table = pd.DataFrame([task_row(t) for _, t in tasks.iterrows()], index=tasks["instance_id"])
    table["issue_text"] = tasks.set_index("instance_id")["problem_statement"]
    llm = TASK_TABLE.parent / "llm_ratings.csv"
    if llm.exists():  # llm_difficulty.py table
        table = table.join(pd.read_csv(llm, index_col="task").filter(like="l_"))
    for path in sorted(TASK_TABLE.parent.glob("llm_embed_*.csv")):  # llm_embed.py table
        table = table.join(pd.read_csv(path, index_col="task").filter(like="e_"))
    for path in sorted(TASK_TABLE.parent.glob("jev_ratings_*.csv")):  # jev_judge.py table
        table = table.join(pd.read_csv(path, index_col="task").filter(like="j_"))
    for path in sorted(TASK_TABLE.parent.glob("jev_embed_*.csv")):  # jev_judge.py embed-table
        table = table.join(pd.read_csv(path, index_col="task").filter(regex="^je_"))
    TASK_TABLE.parent.mkdir(parents=True, exist_ok=True)
    table.to_pickle(TASK_TABLE)
    print(table.drop(columns="issue_text").describe().T.round(2).to_string())
    print(f"wrote {TASK_TABLE} ({len(table)} tasks)")


def check(data: Path) -> None:
    table = pd.read_pickle(TASK_TABLE)
    features = pd.read_pickle(data / "features_rich.pkl")
    first = features[features["k"] == 0]
    outcomes = first.pivot_table(index="task_id", columns="agent", values="outcome").dropna()
    known = first.groupby("task_id")[["gold_lines", "gold_files_n", "f2p_n"]].first()
    table = table.loc[outcomes.index].join(known)
    folds = task_folds(pd.Series(outcomes.index, index=outcomes.index))
    groups = {"already in the predictor (patch lines, files, tests to flip)": ["gold_lines", "gold_files_n", "f2p_n"]}
    for name, prefix in TASK_GROUPS.items():
        groups[name] = [c for c in table.columns if c.startswith(prefix)]
    groups["patch + tests + issue + hints"] = [c for g in ["patch", "tests", "issue", "hints"] for c in groups[g]]
    groups["all, with the human estimate"] = groups["patch + tests + issue + hints"] + groups["human"]
    if groups.get("llm"):
        for col in groups.get("plain", []):
            groups[f"llm, plain rating: {col}"] = [col]
        for rater, prefix in (("Qwen3-Coder-30B", "l_g"), ("Qwen3-32B", "l_q32")):
            for kind in ("issue", "patch"):
                cols = [c for c in groups["llm"] if c.startswith(f"{prefix}_{kind}_")]
                groups[f"llm, G-Eval rubric, {rater} ({kind})"] = cols
                groups[f"llm, G-Eval overall, {rater} ({kind})"] = [c for c in cols if c.endswith("_overall")]
        groups["patch + tests + issue + hints + llm"] = groups["patch + tests + issue + hints"] + groups["llm"]
        for name in ("geval", "geval32", "plain"):
            groups.pop(name, None)
    if groups.get("emb"):
        for tag in sorted({c.split("_")[1] for c in groups["emb"]}):
            for layer in sorted({int(c.split("_")[2]) for c in groups["emb"] if c.split("_")[1] == tag}):
                groups[f"emb: {tag}, layer {layer}"] = [c for c in groups["emb"] if c.startswith(f"e_{tag}_{layer}_")]
        groups["patch + tests + issue + hints + emb"] = groups["patch + tests + issue + hints"] + groups["emb"]
        groups.pop("emb")
    for single_layer in ("emb8", "emb32"):  # repeated in the per-layer groups above
        groups.pop(single_layer, None)
    if groups.get("jev"):
        for col in groups["jev"]:
            groups[f"jev: {col}"] = [col]
        for name in ("jev27", "jev9"):  # one checkpoint at a time, alone and with the hand-made columns
            if groups.get(name):
                groups[f"patch + tests + issue + hints + {name}"] = groups["patch + tests + issue + hints"] + groups[name]
        groups.pop("jev")
    if groups.get("jevemb"):  # a head of our own on JEV-27B's states, per prompt and layer, then with the rest
        for prompt in ("issue", "patch"):
            for layer in sorted({c.split("_")[2] for c in groups["jevemb"]}):
                cols = [c for c in groups["jevemb"] if c.startswith(f"je_{prompt}_{layer}_")]
                if cols:
                    groups[f"jev states: {prompt}, {layer}"] = cols
        groups["jev27 + jevemb"] = groups.get("jev27", []) + groups["jevemb"]
        groups["patch + tests + issue + hints + jev27 + jevemb"] = (groups["patch + tests + issue + hints"]
                                                                   + groups.get("jev27", []) + groups["jevemb"])
    groups = {name: cols for name, cols in groups.items() if cols}

    rows = []
    for name, cols in groups.items():
        X = table[cols].astype(float)
        aucs, rhos = [], []
        for agent in outcomes.columns:
            others = outcomes.drop(columns=agent)
            n, solved = others.shape[1], others.sum(axis=1)
            target = np.log((solved + 0.5) / (n - solved + 0.5))
            guess = pd.Series(np.nan, index=outcomes.index)
            for j in range(len(REPO_FOLDS)):
                fit_on, held = folds.index[folds != j], folds.index[folds == j]
                mean, sd = X.loc[fit_on].mean(), X.loc[fit_on].std().replace(0, 1).fillna(1)
                model = RidgeCV(alphas=np.logspace(-2, 4, 25)).fit((X.loc[fit_on] - mean) / sd, target[fit_on])
                guess[held] = model.predict((X.loc[held] - mean) / sd)
            aucs.append(roc_auc_score(outcomes[agent], guess))
            rhos.append(spearmanr(guess, target).statistic)
        rows.append({"task columns": name, "n": len(cols), "run AUC (mean over agents)": np.mean(aucs),
                     "rank correlation with solve rate": np.mean(rhos)})
    out = pd.DataFrame(rows)
    print(out.round(3).to_string(index=False))
    out.to_csv(Path(__file__).parent / "results" / "task_features_check.csv", index=False)
    print("each column alone, rank correlation with the 37-agent solve rate:")
    rate = outcomes.mean(axis=1)
    single = {c: spearmanr(table[c].astype(float), rate).statistic for g in groups.values() for c in g}
    print(pd.Series(single).sort_values().round(3).to_string())


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["build", "check"])
    parser.add_argument("--source", default=CACHE, help="SWE-bench Verified test split as parquet")
    parser.add_argument("--data", type=Path, default=Path("data/swebench_verified"))
    args = parser.parse_args()
    build(args.source) if args.command == "build" else check(args.data)


if __name__ == "__main__":
    main()
