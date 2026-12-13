# The final recipe, and calibration on both sides (Dec 12)

Two experiments that close the Dec 12 round of work (`predictor/results/robustness.md`,
`worst_case.md`, `small_batch.md`, `irt_baselines.md`, `paired_ab.md`). Every number is a replay of
logged runs: SWE-bench Verified (37 agents, leave-one-agent-out), the temporal split (25 agents
scored, κ tuned only on earlier agents) and the SWE-rebench leaderboard (36 configurations).
"Compute" is compute for an interval as narrow as full runs', relative to full runs, as a geometric
mean over agents. "Actual" uses the real spread of the estimates over replicates; "reported" uses the
interval's width. An interval that is too narrow lowers the reported number but not the actual one,
so the actual column is the fair comparison.

## 1. With the agent calibrated on both sides, does stopping inside a run still win?

**Question.** Steps 1–3 found that stopping inside a run beats the best step-0 design (stratified
active PPI) by about 5% on Verified, but not on the temporal split (0.997) or SWE-rebench (0.994).
Step 6 found a calibration that helps a lot: a logit shift fitted after the batch, each stratum's
from the other strata's finished runs (`worst_case.py`). Is the earlier comparison unfair to one
side, and does calibration change the verdict?

**What was done.** The same cross-fitted shift was applied to both designs, with and without the
scaled model floor on the interval. Batches of 500 tasks (all of an agent's tasks), κ tuned on the
other agents, 1,000 replicates. Files: `combined_calibration_{verified,temporal,rebench}.csv`,
`combined_calibration_comparisons.csv` (ratios with 95% bootstrap intervals over agents) and
`combined_calibration_summary.csv`.

**Result.** Ratio of in-run stratified to stratified active PPI, both calibrated, proven interval:

| Testbed | Reported width | Actual spread | Cheaper for | Without calibration (actual) |
| --- | --- | --- | --- | --- |
| Verified, 37 agents | 0.929 [0.893, 0.962] | 0.936 [0.899, 0.969] | 26 of 37 | 0.944 |
| Temporal, 25 agents | 0.974 [0.952, 0.998] | 0.975 [0.948, 1.003] | 16 of 25 | 0.980 |
| SWE-rebench, 36 configurations | 0.978 [0.960, 1.000] | 0.957 [0.942, 0.974] | 30 of 36 | 0.989 |

With the scaled model floor on both sides, the actual ratios are 0.947 [0.904, 0.987] on Verified,
0.952 [0.929, 0.974] on temporal and 0.998 [0.982, 1.014] on SWE-rebench.

Against PPI++ the calibrated in-run design needs 0.851 [0.804, 0.894] (Verified), 0.882
[0.848, 0.920] (temporal) and 0.778 [0.752, 0.807] (SWE-rebench) of its compute at the actual
spread. At the reported width they look level (0.947, 1.010, 0.914), because PPI++'s interval is
too narrow: it covers 92.8%, 92.5% and 91.1% on average, and 19.0% for the worst SWE-rebench
configuration.

**What it means.**
- With calibration on both sides, stopping inside a run is cheaper than deciding before the run on
  all three testbeds: by about 6% on Verified, 2.5% on the temporal split and 4% on SWE-rebench at
  the actual spread. The gain is real but small, as before.
- Calibration helps both designs by a similar amount, so the earlier comparison was not unfair to
  one side. It does bring back a small in-run gain on the temporal split, where the uncalibrated
  predictor under-predicts newer agents.
- Against PPI++, the in-run design is 12–22% cheaper at equal actual precision, and its interval
  covers; PPI++'s does not.

## 2. The final recipe, end to end

**Question.** Steps 5 and 6 were tuned separately: a higher reach floor p_min for small batches
(Step 5) and the cross-fitted shift with a scaled model floor on the variance (Step 6). How do they
work together, and which setting should a user pick for a batch of a given size?

**What was done.** `final_recipe.py sweep` simulated four variants at n = 50, 100, 200 and 500 tasks
per batch, p_min 0.05, 0.1 and 0.2 (κ retuned for each), on all three testbeds:
`balanced` (the balanced design and its proven interval), `balanced + floor` (with the scaled model
floor, c ≈ 0.61, tuned on the other agents), `cross-fit` (with the cross-fitted shift) and `recipe`
(both). Files: `final_recipe_{verified,temporal,rebench}.csv` and their `_tuning.csv`.

**Result.** The recipe at p_min 0.05 (coverage, mean and worst agent; actual compute; the most
expensive agent's actual compute relative to full runs):

| Batch | Verified | Temporal | SWE-rebench |
| --- | --- | --- | --- |
| 100 tasks, `balanced + floor` | 95.7% / 94.7%; 49.1%; 1.11× | 95.7% / 94.9%; 55.7%; 0.75× | 95.8% / 95.1%; 53.5%; 18.6× |
| 100 tasks, `recipe` | 94.8% / 93.9%; 48.3%; 0.69× | 94.8% / 94.2%; 55.3%; 0.74× | 95.4% / 92.9%; 50.3%; 2.79× |
| 200 tasks, `recipe` | 95.5% / 94.3%; 44.4%; 0.65× | 95.6% / 94.8%; 50.4%; 0.70× | 95.9% / 93.8%; 46.6%; 1.71× |
| 500 tasks, `recipe` | 95.8% / 94.7%; 43.4%; 0.59× | 96.0% / 94.4%; 48.8%; 0.63× | 96.1% / 94.9%; 44.1%; 1.06× |

At 50 tasks the batch is a single stratum, so the cross-fit has nothing to fit on and the recipe
equals `balanced + floor` (Verified: 96.0% / 94.7%, 49.0%).

- **The scaled model floor makes a higher p_min unnecessary.** With the floor, p_min 0.05 keeps
  every agent at or above about 94.5% at 100 tasks and is the cheapest. Step 5's advice (p_min 0.1
  for about 100 tasks) was for the interval without the floor.
- **The cross-fitted shift needs about 200 tasks.** At 100 tasks each stratum's shift rests on about
  10 finished runs, and coverage drops (Verified worst agent 93.9% at p_min 0.05, down to 92.6% at
  higher floors). From 200 tasks it covers, and it removes the expensive agents.
- **One exception.** On SWE-rebench at 100 tasks, the cross-fit cuts the most expensive
  configuration (4 of 546 solved) from 18.6× to 2.8× of full runs at the price of a slightly low
  worst-agent coverage (92.9%). No cheap design handles that configuration well (`worst_case.md`).

**The rule.**
- Always: the balanced design, its proven interval with the scaled model floor (c = 0.61), and the
  learned-remaining-cost policy at p_min 0.05.
- From 200 tasks per batch: also the cross-fitted shift.
- Below 200 tasks: no cross-fit, unless an agent far weaker than the training agents is expected.
- If an earlier full run of the agent exists, calibrating on it before the batch is still the
  better choice for small batches (`worst_case.md`).
- For an A/B difference at about 100 tasks per arm: p_min 0.1, not 0.05 (section 4).
- κ: 0.866 below 200 tasks and 0.570 from 200 (the median of the agents' tuned κ,
  `final_recipe.rule_kappa`).

**The κ grid (checked Dec 13).** Until Dec 13 the grid for p_min 0.05 stopped at 0.866, and at 50
and 100 tasks every agent's tuned κ (with the model floor) was that top value. The grid now runs to
2.0, the top of `baselines.py`'s grid. Pooled reported compute on Verified, p_min 0.05 (geometric
mean over the 37 agents, on the tuning draws; the chosen κ in bold; 0.70 and 1.07 are half steps run
once as a check, not part of the grid):

| Batch, variant | κ 0.375 | 0.57 | 0.70 | 0.866 | 1.07 | 1.32 | 2.0 |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 50 tasks, `balanced + floor` | 0.680 | 0.579 | 0.562 | **0.557** | 0.563 | 0.578 | 0.638 |
| 100 tasks, `balanced + floor` | 0.575 | 0.529 | 0.523 | **0.527** | 0.540 | 0.560 | 0.624 |
| 200 tasks, `recipe` | 0.518 | **0.496** | 0.495 | 0.505 | 0.520 | 0.540 | 0.606 |
| 500 tasks, `recipe` | 0.490 | **0.484** | 0.489 | 0.500 | 0.518 | 0.541 | 0.612 |

- **The grid was not holding κ back.** Compute rises past 0.866. On Verified and SWE-rebench every
  agent keeps its κ, and their results are unchanged (the rerun reproduces each row exactly).
- **On the temporal split the wider grid costs a little.** Several early agents, tuned on only a few
  earlier agents, now pick κ 1.32, and it is worse for each of them: 7 of 25 at 50 tasks, 2 at 100,
  1 at 200. The recipe's compute there rises from 55.5% to 57.2% at 50 tasks and by at most half a
  point at 100 and 200 tasks; 500 tasks is unchanged. The results table at the start of this
  section has the new values. This is tuning noise from small tuning pools, not a better κ.
- **A finer grid would gain at most 0.7%** (100 tasks, κ 0.70 instead of 0.866), too little to
  change the recipe or redo the live run.
- **κ is tuned on the interval's width**, which is what a user gets. On the true spread alone the
  best κ would be lower (about 0.37 at every size): with few runs started, the scaled model floor
  widens the interval more than the spread needs.

`predictor/runtime.py` supports all of this (`plan(..., design="balanced", floor=..., crossfit=True,
model_floor=True)`; `export.py runtime --floor` and `--floor-rule`). The OpenHands live plug-in runs
it with `openhands_plugin/swebench/run_modal.py --design balanced`, which plans the batch before any
run starts; [live_recipe.md](live_recipe.md) has a live check on 100 SWE-bench Verified tasks, and
[live_recipe_200.md](live_recipe_200.md) one on 200 tasks with the cross-fitted shift.

## 3. The main table

SWE-bench Verified, 37 held-out agents, the same draws for every method (`final_recipe_main_verified.csv`
for the other methods; the recipe rows are from the sweep above; every row is in
`final_recipe_main_summary.csv`). Coverage is the mean and the worst agent; "worst" is the most
expensive agent's actual compute.

| Method | 500 tasks: coverage | Reported | Actual | Worst | 100 tasks: coverage | Actual |
| --- | --- | --- | --- | --- | --- | --- |
| **Final recipe** | **95.8% / 94.7%** | 48.2% | **43.4%** | **0.59×** | **95.7% / 94.7%** | 49.1% |
| Balanced design as in the paper (p_min 0.05, no floor) | 95.0% / 93.6% | 45.2% | 43.8% | 1.09× | 95.3% / 93.7% | 45.9% |
| Old default (standard, tracking, p_min 0.05) | 94.7% / 93.5% | 47.8% | 49.0% | 2.97× | 93.7% / 89.7% | 49.1% |
| Stratified active PPI | 94.8% / 93.8% | 47.7% | 46.0% | 1.34× | 95.1% / 93.1% | 51.9% |
| PPI++ | 92.7% / 89.4% | 45.8% | 50.4% | 0.94× | 77.8% / 34.3% | 73.6% |
| Stratified PPI++ | 94.5% / 93.0% | 51.5% | 49.6% | 0.89× | 82.0% / 50.1% | 51.5% |

The recipe is the only method whose worst agent covers at least 94.5% at both sizes. At 500 tasks
it is also the cheapest at the actual spread (level with the paper's balanced design) and the best
in the worst case. At 100 tasks its row is `balanced + floor` (no cross-fit, per the rule): there the
floor costs about 3 points of compute against the paper's balanced design (49.1% against 45.9%) and
lifts the worst agent's coverage from 93.7% to 94.7%.

## 4. A/B differences under the recipe (spot check)

**Question.** Does the recipe change Step 7's A/B results (`paired_ab.md`)? `final_recipe.py paired`
ran `paired_ab.py`'s worlds (the Qwen tool A/B arms and 72 pairs of Verified agents, as they are and
with a known difference) with the balanced design and shared draws in both arms: as in Step 7
("before", p_min 0.05), with the recipe's floor and plain estimate, and with the cross-fitted shift
shared between the arms or fitted per arm. This run used the earlier floor rule (p_min 0.1 at 100
tasks, 0.05 at 500). Files: `final_recipe_paired.csv` and its `_summary`, `_bins` and `_started`
tables. (The save step dropped each world's label; it is fixed, and the labels were restored from
`paired_ab.py`'s world list.)

**Result.** Normal interval for the difference: coverage averaged over world groups / the worst
world; actual compute relative to running both arms in full.

| Worlds, tasks per arm | Before (p_min 0.05) | Recipe floor, plain | Shared shift | Shift per arm |
| --- | --- | --- | --- | --- |
| Verified pairs, 100 | 90.6% / 69.2%; 0.87 | 94.3% / 84.6%; 0.86 | 94.4% / 86.2%; 0.86 | 93.4% / 85.8%; 0.87 |
| Verified pairs, 500 | 95.4% / 92.4%; 0.86 | 95.1% / 91.4%; 0.86 | 95.1% / 91.8%; 0.86 | 94.5% / 91.6%; 0.86 |
| Qwen tool A/B, 100 | 92.4% / 85.6%; 0.85 | 94.8% / 94.0%; 0.84 | 94.9% / 93.6%; 0.85 | 94.1% / 92.6%; 0.86 |
| Qwen tool A/B, 500 | 95.8% / 94.2%; 0.81 | 95.7% / 94.4%; 0.78 | 95.7% / 94.3%; 0.78 | 95.4% / 94.1%; 0.78 |

- A difference still costs 78–87% of running both arms in full: the recipe does not change the A/B
  economics of Step 7.
- At 100 tasks the higher floor matters: it starts more tasks in both arms and lifts the normal
  interval's average coverage from 91–92% to 94–95% at the same compute. One Verified world still
  covers only 85%; the pseudo-pair interval covers 96–98% on average (worst world 93–96%), at a
  wider interval.
- The cross-fitted shift adds nothing for differences: shared between the arms it matches the plain
  estimate, and fitted per arm it covers about 1 point less.
- Against tasks started in both arms (shared shift, Verified): 92.6% with 20–30 started, 94.2% with
  30–40, 94.6–95.0% from 50, so Step 7's warning threshold (50) holds.

So for A/B tests, Step 7's advice stands (stop only the variant where possible; the pseudo-pair
interval, or at least 50 tasks started in both arms), with p_min 0.1 for batches of about 100
tasks. The final rule's p_min 0.05 relies on the scaled model floor, which widens single-agent
intervals, not intervals for a difference.

## Caveats

- The tables are replays of logged runs; the live check is in [live_recipe.md](live_recipe.md).
- κ is tuned for the interval's width, not the true spread ("The κ grid", section 2).
- The scaled model floor's constant was settled on Verified (`worst_case.md`) and checked on
  SWE-rebench and the temporal split, not derived. The interval is asymptotic.
- The temporal split is a mild shift: one scaffold, newest agents close to the best earlier ones
  (`irt_baselines.md`).
- The A/B spot check (section 4) ran at p_min 0.1 for 100 tasks, the earlier rule, not at the final
  rule's 0.05; its "before" column is the 0.05 case.

## Reproduce

```bash
python -I predictor/worst_case.py                                   # Step 6, and the cross-fit code
python -I predictor/combined_calibration.py                         # section 1, all three inputs
python -I predictor/final_recipe.py sweep --testbed verified temporal rebench --workers 4
python -I predictor/final_recipe.py main --testbed verified --workers 4
python -I predictor/final_recipe.py paired --rule 50:0.2,100:0.1,500:0.05 --workers 4   # section 4, as run
python -I predictor/final_recipe.py summary                         # every summary table from the saved rows
```

`combined_calibration.py` has no test file of its own; it reuses `worst_case.py`'s tested
cross-fit and `baselines.py`'s protocol. The half steps in "The κ grid" (κ 0.70 and 1.07) were run
once with `final_recipe.recipe_job` on the sweep's tuning seeds ([agent index, n, 2] and
[agent index, n, 3]), p_min 0.05, every Verified agent and size.
