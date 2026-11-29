"""How often a stopping method puts two close agents in the wrong order.

    python coverage/rank_swaps.py                 # reads results/results_loao.csv
    python coverage/rank_swaps.py --split temporal --tag _lgbm

A method's expected score for an agent is its true resolve rate plus the method's bias
(experiments.py). For every pair of agents whose true rates are within --gap of each other, the
pair is swapped if the expected scores order them the other way. An unbiased method swaps none
in expectation; the few it shows are noise in the simulated bias. Only these systematic swaps
are counted: in any one evaluation, noise can still reorder close agents under every method.
"""

from __future__ import annotations

import argparse
from itertools import combinations
from pathlib import Path

import pandas as pd


def swapped_pairs(results: pd.DataFrame, method: str, gap: float) -> tuple[int, int]:
    """(pairs in the wrong order, pairs within gap) for one method."""
    rows = results[results["method"] == method].set_index("agent")
    true, expected = rows["true_rate"], rows["true_rate"] + rows["bias"]
    # Rates are multiples of 1/500, so a gap of exactly 3 points must not hinge on float rounding;
    # pairs with identical rates have no right order and are left out.
    close = [(a, b) for a, b in combinations(rows.index, 2) if 0 < abs(true[a] - true[b]) <= gap + 1e-9]
    return sum((true[a] - true[b]) * (expected[a] - expected[b]) < 0 for a, b in close), len(close)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--split", choices=["loao", "temporal", "lofo"], default="loao")
    parser.add_argument("--tag", default="", help="reads results_<split><tag>.csv, e.g. _lgbm")
    parser.add_argument("--gap", type=float, default=0.03, help="pairs whose true rates differ by at most this")
    args = parser.parse_args()
    results = pd.read_csv(Path(__file__).parent / "results" / f"results_{args.split}{args.tag}.csv")
    print(f"{'method':40s} swapped pairs   median |bias|, points")
    for method in results["method"].unique():
        swapped, pairs = swapped_pairs(results, method, args.gap)
        bias = 100 * results.loc[results["method"] == method, "bias"].abs().median()
        print(f"{method:40s} {swapped:3d} of {pairs}      {bias:5.2f}")


if __name__ == "__main__":
    main()
