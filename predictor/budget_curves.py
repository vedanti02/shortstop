"""Budget curves: coverage and compute against the share of tokens spent, for every method.

    python predictor/budget_curves.py                      # the runs of results/robustness.md
    python predictor/budget_curves.py --run baselines_seed1 "Gold features, seed 1"

For a run of baselines.py, each method's kappa grid (<name>_tuning.csv: 300 replicates per agent
and kappa) is summarized per setting over the agents scored in <name>.csv: the mean share of
full-run tokens spent (cost_fraction), the geometric-mean compute for the reported interval
width and for the actual spread of the estimates, and the mean coverage. For PPI, PPI++ and
stratified PPI++ the setting is the share q = clip(kappa, 0.05, 1), so the kappas that give the
same q are pooled. An open ring marks each method's held-out choice (<name>.csv, 1,000
replicates per agent).

Output, per run: predictor/results/<name>_budget.png and <name>_budget.csv (the plotted numbers).
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

sys.path.insert(0, str(Path(__file__).resolve().parent))
from baselines import FLOOR, RESULTS, geo

RUNS = [("baselines_v2", "Gold features, leave one agent out"),
        ("baselines_process", "No gold features, leave one agent out"),
        ("baselines_temporal", "Gold features, earlier agents only (temporal split)")]
SHARE = {"PPI", "PPI++", "stratified PPI++"}  # kappa sets the share q of runs finished
# The reference categorical palette of the dataviz guidance, in its fixed order, with a marker
# shape per method as a second cue; checked with its validator (light surface).
STYLE = {"in-run, stratified": ("#257de0", "o"), "in-run": ("#f47230", "D"),
         "stratified active PPI": ("#00b894", "s"), "active PPI": ("#f2a600", "^"),
         "PPI": ("#ee7fac", "v"), "PPI++": ("#008a17", "P"), "stratified PPI++": ("#6a4ce2", "X")}
INK, MUTED, HAIRLINE = "#191919", "#666666", "#e3e3e3"
TOP = 0.8  # compute axes stop here: past it, every method is far worse than at its best


def curves(tuning: pd.DataFrame, agents=None) -> pd.DataFrame:
    """Per method and setting, over agents: mean token share, geometric-mean compute (reported
    width and actual spread), mean and worst coverage."""
    if agents is not None:
        tuning = tuning[tuning["agent"].isin(agents)]
    parts = []
    for method, g in tuning.groupby("method", sort=False):
        setting = g["kappa"].clip(FLOOR, 1.0) if method in SHARE else g["kappa"]
        t = g.assign(setting=setting).groupby("setting").agg(
            agents=("agent", "nunique"), tokens=("cost_fraction", "mean"),
            reported=("relative_compute", geo), actual=("relative_compute_actual", geo),
            coverage=("coverage", "mean"), worst_coverage=("coverage", "min"))
        parts.append(t.reset_index().assign(method=method))
    cols = ["method", "setting", "agents", "tokens", "reported", "actual", "coverage", "worst_coverage"]
    return pd.concat(parts, ignore_index=True)[cols]


def choices(res: pd.DataFrame) -> pd.DataFrame:
    """Each method at its held-out kappa: the same summaries over agents."""
    return res.groupby("method", sort=False).agg(
        tokens=("cost_fraction", "mean"), reported=("relative_compute", geo),
        actual=("relative_compute_actual", geo), coverage=("coverage", "mean"))


def plot(curve: pd.DataFrame, chosen: pd.DataFrame, title: str, out: Path) -> None:
    plt.rcParams.update({"font.size": 10, "text.color": INK, "axes.labelcolor": INK,
                         "xtick.color": MUTED, "ytick.color": MUTED})
    fig, axes = plt.subplots(1, 3, figsize=(13.5, 4.6))
    panels = [("reported", "Compute, reported interval width"),
              ("actual", "Compute, actual spread of the estimates"),
              ("coverage", "Coverage of the 95% interval")]
    order = [m for m in reversed(list(STYLE)) if m in set(curve["method"])]  # ours drawn last, on top
    compute = curve[["reported", "actual"]].to_numpy()
    lo, hi = np.nanmin(compute), np.nanmax(compute)
    for ax, (col, label) in zip(axes, panels):
        for m in order:
            c = curve[curve["method"] == m].sort_values("tokens")
            color, marker = STYLE[m]
            ax.plot(c["tokens"], c[col], color=color, lw=2, marker=marker, ms=6, mec="white", mew=1,
                    solid_capstyle="round", solid_joinstyle="round", zorder=3)
            if m in chosen.index:
                ax.plot(chosen.loc[m, "tokens"], chosen.loc[m, col], marker="o", ms=13, mfc="none",
                        mec=color, mew=1.8, zorder=4)
        ax.set_xscale("log")
        ax.xaxis.set_major_locator(FixedLocator([0.05, 0.1, 0.2, 0.5, 1.0]))
        ax.xaxis.set_minor_locator(NullLocator())
        ax.xaxis.set_major_formatter(FuncFormatter(lambda x, _: f"{100 * x:g}%"))
        ax.set_xlabel("Share of full-run tokens spent")
        ax.set_title(label, loc="left", fontsize=10.5, color=INK)
        ax.grid(True, color=HAIRLINE, lw=0.8)
        ax.set_axisbelow(True)
        for side in ["top", "right"]:
            ax.spines[side].set_visible(False)
        for side in ["left", "bottom"]:
            ax.spines[side].set_color("#bdbdbd")
        if col == "coverage":
            ax.axhline(0.95, color=MUTED, lw=1, zorder=2)
            ax.set_ylim(min(0.88, curve["coverage"].min() - 0.005), 0.975)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:.0f}%"))
        else:  # zoomed on the operating range; the CSV has every point
            ax.set_ylim(max(0.0, lo - 0.02), min(hi + 0.03, TOP))
            ax.yaxis.set_major_formatter(FuncFormatter(lambda y, _: f"{100 * y:.0f}%"))
            ax.set_ylabel("Compute relative to full runs (geo. mean)")
    handles = [Line2D([], [], color=color, marker=marker, lw=2, ms=6, mec="white", label=m)
               for m, (color, marker) in STYLE.items() if m in set(curve["method"])]
    handles.append(Line2D([], [], color=MUTED, marker="o", ms=11, mfc="none", lw=0, mew=1.6,
                          label="held-out choice"))
    fig.legend(handles=handles, loc="upper left", ncol=8, frameon=False, fontsize=9,
               bbox_to_anchor=(0.045, 0.915), handlelength=2.2, columnspacing=1.2)
    agents = int(curve["agents"].max())
    fig.suptitle(f"{title}: every setting of the tuning grid, {agents} agents", x=0.05, y=0.985,
                 ha="left", fontsize=12, color=INK)
    fig.subplots_adjust(left=0.06, right=0.99, bottom=0.12, top=0.78, wspace=0.22)
    fig.savefig(out, dpi=150, facecolor="white")
    plt.close(fig)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--run", nargs=2, action="append", metavar=("NAME", "TITLE"),
                        help="a baselines.py run and its title; repeatable (default: RUNS)")
    args = parser.parse_args()
    for name, title in args.run or RUNS:
        tuning_file, res_file = RESULTS / f"{name}_tuning.csv", RESULTS / f"{name}.csv"
        if not tuning_file.exists():
            print(f"skip {name}: no {tuning_file}")
            continue
        tuning = pd.read_csv(tuning_file)
        if "relative_compute_actual" not in tuning:
            print(f"skip {name}: its tuning file predates relative_compute_actual")
            continue
        res = pd.read_csv(res_file) if res_file.exists() else None
        curve = curves(tuning, None if res is None else set(res["agent"]))
        curve.to_csv(RESULTS / f"{name}_budget.csv", index=False)
        chosen = choices(res) if res is not None else pd.DataFrame()
        plot(curve, chosen, title, RESULTS / f"{name}_budget.png")
        print(f"wrote {RESULTS / (name + '_budget.png')} and {name}_budget.csv")


if __name__ == "__main__":
    main()
