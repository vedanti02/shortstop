"""Export the predictor for the rest of the project.

    python predictor/export.py coverage --split loao        # predictions for coverage/*.py
    python predictor/export.py runtime                      # models for a live harness
    python predictor/export.py runtime --exclude <agent>    # the same without one agent (demo)
    python predictor/export.py runtime --seeds 3            # 3 success models, averaged -> all_ens3/
    python predictor/export.py runtime --features data/openhands_folds/features_rich.pkl --name openhands \\
        --all-tasks --no-task-features --kappas predictor/results/openhands_cost_aware.csv \\
        --gold-meta data/meta/swebench_verified.parquet data/meta/swerebench_gold.parquet  # OpenHands
    python predictor/export.py runtime --from data/predictor/runtime/all --floor 0.1
                                        # the same models at reach floor 0.1 -> all_floor0.1/, no training

coverage
    Copies data/predictor/predictions_gold_<split>.pkl (made by train_lgbm.py, gold features,
    the scored agent never seen) to data/predictor/for_coverage/predictions_<split>.pkl, the file
    name Vedanti's scripts read with --data. Columns are hers: agent, task_id, k, f, next_cost,
    outcome. Run, for example:
        python coverage/experiments.py --data data/predictor/for_coverage --split loao
    (her scripts write to coverage/results/, so this overwrites the stand-in's results there).

runtime
    Trains the two models a harness needs on the SWE-bench Verified agents (all, or all but one):
        success   gold LightGBM: P(success | steps so far)
        cost      LightGBM on log(1 + tokens still to be spent)
    Both use cross-fitted task features in training (predictor/README.md), the full tables at
    run time. Saved to data/predictor/runtime/<name>/ with meta.json: feature lists, the task
    solve-rate and task-cost tables, and the policy settings (kappa tuned on held-out agents in
    cost_aware.py, the 0.05 floor, strata of 50). Load with predictor/runtime.py.

    --seeds N trains N success models (seeds 0 to N-1, each with its own cross-fit halves) and
    the runtime averages their predictions; they go to <name>_ens<N>/, next to the single-seed
    models, and load the same way. The remaining-cost model stays a single seed.

    --floor F sets the reach floor p_min to F, with the kappa tuned for that floor:
    predictor/results/small_batch_kappas.csv (small_batch.py: the learned-remaining-cost policy,
    tuned on the held-out Verified agents; 0.387 at 0.05, 0.600 at 0.1, 1.078 at 0.2), the usual
    value, or with --exclude that agent's own row, tuned without it. meta.json also gets that
    table as kappa_by_floor, so Runtime.plan(floor=...) can pick another floor for one batch.
    --floor-rule "50:0.2,150:0.1" adds meta["floor_rule"]: Runtime.plan(floor="auto") then uses
    floor 0.2 up to 50 tasks, 0.1 up to 150, and meta["floor"] above. The table is for the
    Verified predictor; another one needs its own (--floor-kappas).
    --from <runtime folder> copies that folder's models and meta.json instead of training (the
    models do not depend on the floor). With --floor, --floor-rule or --from, the output is
    always a new folder (default <name>_floor<F>, or <source>_floor<F>); an existing folder is
    never written over.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))

FEATURES = Path("data/swebench_verified/features_rich.pkl")
FLOOR, BLOCK = 0.05, 50
RUNTIMES = Path("data/predictor/runtime")
FLOOR_KAPPAS = Path(__file__).parent / "results" / "small_batch_kappas.csv"


def export_coverage(split: str) -> None:
    src = Path(f"data/predictor/predictions_gold_{split}.pkl")
    if not src.exists():
        raise SystemExit(f"{src} is missing: run python predictor/train_lgbm.py --features gold --split {split}")
    dst = Path("data/predictor/for_coverage") / f"predictions_{split}.pkl"
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(src, dst)
    print(f"wrote {dst}; run: python coverage/experiments.py --data {dst.parent} --split {split}")


def export_runtime(exclude: str | None, seeds: int = 1, seed: int = 0, features: Path = FEATURES,
                   name: str | None = None, gold_meta: list[str] | None = None, kappas: Path | None = None,
                   task_features: bool = True, all_tasks: bool = False, floor_meta: dict | None = None) -> None:
    """The defaults export the SWE-bench Verified models, as before. For OpenHands runs, where the
    "agents" are folds of tasks from one model (openhands_predictor.py): all_tasks keeps tasks
    that only one fold ran, and task_features=False leaves out the task's solve rate and cost
    among other agents, which are undefined there. floor_meta (floor_settings) overrides the
    floor, kappa and floor rule in meta.json, and then the folder must be new."""
    from cost_aware import fit_reg, task_cost  # here: deriving a runtime (--from) needs neither
    from train_lgbm import GROUPS, crossfit_task_rate, fit
    d = pd.read_pickle(features).sort_values(["agent", "task_id", "k"]).reset_index(drop=True)
    if all_tasks:  # repeated runs share a task; a task need not be run by every agent
        d["task"] = d["task_id"].str.split("@").str[0]
        outcomes = d[d["k"] == 0].pivot_table(index="task", columns="agent", values="outcome", aggfunc="mean")
    else:
        d["task"] = d["task_id"]
        outcomes = d[d["k"] == 0].pivot(index="task_id", columns="agent", values="outcome").dropna()
    agents = [a for a in sorted(outcomes.columns) if a != exclude]
    d = d[d["agent"].isin(agents) & d["task"].isin(outcomes.index)].copy()
    run = d.groupby(["agent", "task_id"], sort=False)["next_cost"]
    d["log_remaining"] = np.log1p(run.transform(lambda s: s[::-1].cumsum()[::-1]))

    if task_features:
        run_cost = d.groupby(["agent", "task_id"])["next_cost"].sum().unstack("agent").clip(lower=1)
        rel_log_cost = np.log(run_cost)
        rel_log_cost = rel_log_cost - rel_log_cost.mean()
        d["task_rate"] = crossfit_task_rate(d, outcomes, agents, seed)
        d["task_cost"] = task_cost(d, rel_log_cost, agents, crossfit=True, seed=seed)
        success_cols = GROUPS["gold"]
        cost_cols = GROUPS["gold"] + ["task_cost"]
    else:
        success_cols = GROUPS["gold_notask"]
        cost_cols = list(GROUPS["gold_notask"])
    train = d.sample(min(len(d), 400_000), random_state=seed)
    cost = fit_reg(train, cost_cols, "log_remaining", seed)
    successes = []
    for s in range(seed, seed + seeds):  # each seed with its own cross-fit halves, as in train_lgbm.py
        if task_features:
            d["task_rate"] = crossfit_task_rate(d, outcomes, agents, s)
        successes.append(fit(d, success_cols, None, s))

    tuned = pd.read_csv(kappas or Path(__file__).parent / "results" / "cost_aware.csv")
    tuned = tuned[tuned["rule"] == "+ predicted cost"]
    kappa = float(tuned.loc[tuned["agent"] == exclude, "kappa"].iloc[0]) if exclude else \
        float(tuned["kappa"].mode().iloc[0])  # tuned without the excluded agent / the usual value

    name = (name or ("all" if exclude is None else f"without_{exclude}")) + (f"_ens{seeds}" if seeds > 1 else "")
    if floor_meta:
        name = floor_folder_name(name, floor_meta)
    out = RUNTIMES / name
    if floor_meta and out.exists():
        raise SystemExit(f"{out} exists; a runtime with other floor settings goes to a new folder (--name)")
    out.mkdir(parents=True, exist_ok=True)
    files = ["success.txt" if i == 0 else f"success_seed{seed + i}.txt" for i in range(seeds)]
    for file, model in zip(files, successes):
        model.save_model(str(out / file), num_iteration=model.best_iteration)
    cost.save_model(str(out / "cost.txt"), num_iteration=cost.best_iteration)
    meta = {"success_features": success_cols, "cost_features": cost_cols, "success_models": files,
            **task_tables(outcomes, agents, rel_log_cost if task_features else None, d),
            "kappa": kappa, "floor": FLOOR, "block": BLOCK, "training_agents": agents,
            "gold_meta": gold_meta or ["data/meta/swebench_verified.parquet"], **(floor_meta or {})}
    if features != FEATURES:
        meta["training_data"] = str(features)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}: {len(agents)} training agents, {len(d)} rows, kappa {meta['kappa']}, "
          f"floor {meta['floor']}, "
          f"trees {'/'.join(str(m.best_iteration) for m in successes)} (success) / "
          f"{cost.best_iteration} (cost)")


def floor_kappas(path: Path = FLOOR_KAPPAS, exclude: str | None = None) -> dict[float, float]:
    """kappa for each reach floor of small_batch.py's table: the usual value over the held-out
    agents (they all agree), or the excluded agent's own, tuned on the other agents."""
    table = pd.read_csv(path)
    out = {}
    for floor, rows in table.groupby("floor"):
        if exclude:
            mine = rows.loc[rows["agent"] == exclude, "kappa"]
            if mine.empty:
                raise SystemExit(f"{path} has no kappa for {exclude} at floor {floor}")
            out[float(floor)] = float(mine.iloc[0])
        else:
            out[float(floor)] = float(rows["kappa"].mode().iloc[0])
    return out


def floor_settings(floor: float | None = None, rule: str | None = None, path: Path = FLOOR_KAPPAS,
                   exclude: str | None = None) -> dict:
    """The meta.json entries for another reach floor: kappa_by_floor (the whole table), and floor
    and kappa for --floor, floor_rule ([[most tasks, floor], ...]) for --floor-rule."""
    table = floor_kappas(path, exclude)

    def kappa_at(f: float) -> float:
        for key, kappa in table.items():
            if abs(key - f) < 1e-12:
                return kappa
        raise SystemExit(f"no kappa for floor {f} in {path} (floors {sorted(table)})")

    out = {"kappa_by_floor": {f"{f:g}": k for f, k in sorted(table.items())}, "kappa_by_floor_from": str(path)}
    if floor is not None:
        out["floor"], out["kappa"] = float(floor), kappa_at(float(floor))
    if rule:
        pairs = sorted((int(n), float(f)) for n, f in (item.split(":") for item in rule.split(",")))
        for _, f in pairs:
            kappa_at(f)
        out["floor_rule"] = [[n, f] for n, f in pairs]
    return out


def floor_folder_name(name: str, settings: dict) -> str:
    """A runtime folder name that says its floor settings: all -> all_floor0.1 (or all_floorrule)."""
    return f"{name}_floor{settings['floor']:g}" if "floor" in settings else f"{name}_floorrule"


def derive_runtime(source: Path, out: Path, settings: dict) -> Path:
    """A new runtime folder with source's models and meta.json, and the floor settings changed
    (the models do not depend on the floor, so nothing is trained). Never writes over a folder."""
    if out.exists():
        raise SystemExit(f"{out} exists: choose another --name; existing runtime folders are never written over")
    meta = json.loads((source / "meta.json").read_text())
    files = [*meta.get("success_models", ["success.txt"]), "cost.txt"]
    missing = [f for f in files if not (source / f).exists()]
    if missing:
        raise SystemExit(f"{source} lacks {missing}: not a runtime folder made by export.py")
    out.mkdir(parents=True)
    for f in files:
        shutil.copyfile(source / f, out / f)
    meta.update(settings)
    meta["derived_from"] = str(source)
    (out / "meta.json").write_text(json.dumps(meta, indent=1))
    print(f"wrote {out}: {source}'s models, floor {meta['floor']}, kappa {meta['kappa']}"
          + (f", floor rule {meta['floor_rule']}" if "floor_rule" in meta else ""))
    return out


def task_tables(outcomes: pd.DataFrame, agents: list[str], rel_log_cost: pd.DataFrame | None,
                d: pd.DataFrame) -> dict:
    """The meta.json tables of each task's solve rate and relative cost among the training agents.
    Without task features (rel_log_cost None) the tables are empty: the models do not read them,
    and the defaults only record the training data's solve rate."""
    if rel_log_cost is None:
        return {"task_rate": {}, "default_task_rate": float(d.loc[d["k"] == 0, "outcome"].mean()),
                "task_cost": {}, "default_task_cost": 0.0, "task_features": False}
    task_rate = outcomes[agents].mean(axis=1)
    return {"task_rate": task_rate.round(6).to_dict(), "default_task_rate": float(task_rate.mean()),
            "task_cost": rel_log_cost[agents].mean(axis=1).round(6).to_dict(), "default_task_cost": 0.0}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("what", choices=["coverage", "runtime"])
    parser.add_argument("--split", default="loao", help="coverage: loao, lofo or temporal")
    parser.add_argument("--exclude", help="runtime: an agent to leave out of training")
    parser.add_argument("--seeds", type=int, default=1, help="runtime: success models to train and average")
    parser.add_argument("--features", type=Path, default=FEATURES, help="runtime: the feature rows to train on")
    parser.add_argument("--name", help="runtime: the folder under data/predictor/runtime (default: all)")
    parser.add_argument("--gold-meta", nargs="+", help="runtime: gold patch tables the runtime loads "
                        "(default: data/meta/swebench_verified.parquet)")
    parser.add_argument("--kappas", type=Path, help="runtime: tuned kappas (default: results/cost_aware.csv)")
    parser.add_argument("--no-task-features", action="store_true",
                        help="runtime: leave out the task's solve rate and cost among other agents")
    parser.add_argument("--all-tasks", action="store_true",
                        help="runtime: keep tasks that not every agent ran (agents that are folds of tasks)")
    parser.add_argument("--floor", type=float, help="runtime: the reach floor p_min, with its tuned kappa")
    parser.add_argument("--floor-rule", help='runtime: floors by batch size for plan(floor="auto"), '
                        'e.g. "50:0.2,150:0.1" (most tasks:floor)')
    parser.add_argument("--floor-kappas", type=Path, default=FLOOR_KAPPAS,
                        help="runtime: kappa per floor (default: results/small_batch_kappas.csv, Verified)")
    parser.add_argument("--from", dest="source", type=Path,
                        help="runtime: copy this runtime folder's models instead of training")
    args = parser.parse_args()
    if args.what == "coverage":
        export_coverage(args.split)
        return
    settings = floor_settings(args.floor, args.floor_rule, args.floor_kappas, args.exclude) \
        if args.floor is not None or args.floor_rule else None
    if args.source:
        if not settings:
            raise SystemExit("--from derives a runtime with other floor settings: give --floor or --floor-rule")
        derive_runtime(args.source, RUNTIMES / (args.name or floor_folder_name(args.source.name, settings)),
                       settings)
    else:
        export_runtime(args.exclude, args.seeds, features=args.features, name=args.name,
                       gold_meta=args.gold_meta, kappas=args.kappas, task_features=not args.no_task_features,
                       all_tasks=args.all_tasks, floor_meta=settings)


if __name__ == "__main__":
    main()
