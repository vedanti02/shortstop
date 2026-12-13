# Terminal-Bench 2.0: a second benchmark outside SWE-bench (Steps 8b and 8c, Dec 12)

The question: do the SWE-bench results hold on a benchmark of a different kind, with many scaffolds?
EarlyEval (arXiv 2609.02783) and TITRATE both report on Terminal-Bench. The data, the frozen split
and the plan are in [FEASIBILITY.md](FEASIBILITY.md).

## Data and protocol

- `harborframework/terminal-bench-2-leaderboard` (Apache-2.0): 75 submissions on 89 tasks, 32,803
  trials, mostly 5 per task. A missing reward counts as a failure, as on the leaderboard.
- Converted to the shared trajectory format (`convert_tb2.py`) for the 42 submissions in the
  development and test sets; tokens are logged per step for some and estimated as characters / 4
  for the others. Step features (`step_features_tb2.py`) use no reference-solution input.
- Split, drawn before any fitting and frozen (`split.csv`, seed 20261212): 33 development agents
  (32 used: Wecode GPT-5.5 is left out entirely because its trial folders contain copies of the
  task's tests), 10 test agents, and 32 history-only agents that supply outcomes for the task
  history. Test agents were scored once, after the predictor, cost model and κ were frozen
  (`replay_tb2.py freeze`, `frozen.json`).

## Step 8b: is there early signal in a run?

`early_signal.py`, development agents only, with the decision rule fixed in FEASIBILITY.md before
the run ("like SWE-bench" if at least 80% of the step-0 uncertainty is unresolved one step before
the end and the Brier skill at 50% of the run is at most 10%).

| Variant | Step-0 AUC | Skill at 10% | 25% | 50% | 75% | Unresolved one step before the end | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- |
| All 32 development agents | 0.868 | −2.8% | −5.1% | −4.3% | −4.1% | 105% | like SWE-bench |
| Without time features | 0.868 | −2.5% | −1.7% | −1.2% | −3.3% | 105% | like SWE-bench |
| Agents that log exit codes | 0.862 | −3.6% | −7.7% | −7.2% | −7.0% | 107% | like SWE-bench |
| Agents that do not | 0.881 | −0.9% | 0.4% | 1.9% | 2.4% | 100% | like SWE-bench |

- The step-0 prediction is good (AUC 0.87, mostly from the task history: other agents' solve
  rates). During a run, the prediction does not get better than it was before the first step;
  slightly negative skill means the in-run model adds noise.
- 13% of trials hit the time limit, but that is only known at the end of a run, so it is not an
  early signal.
- So no richer trajectory predictor was built (Step 8d was conditional on early signal).

## Step 8c: stopping inside a run against deciding before it

`replay_tb2.py`, the extended `predictor/baselines.py` protocol: κ tuned on development agents,
then one evaluation of the 10 test agents (1,000 replicates). The primary resampling unit is the
trial (each run is a unit; the target is the mean over all of an agent's trials, as the leaderboard
scores). As a check, whole tasks were resampled with their trials and a cluster-robust interval.

Test agents, trial unit (compute at the reported width and at the actual spread; coverage mean and
worst agent):

| Method | Reported | Actual | Coverage | Tokens |
| --- | --- | --- | --- | --- |
| In-run, stratified (ours) | 68.5% | 62.4% | 95.1% / 93.8% | 7.1% |
| Stratified active PPI | 63.8% | 62.2% | 94.1% / 92.4% | 10.4% |
| In-run | 74.4% | 76.0% | 94.2% / 90.4% | 7.1% |
| Active PPI | 72.8% | 74.6% | 94.3% / 91.0% | 7.1% |
| PPI | 82.1% | 83.7% | 93.9% / 86.2% | 5.0% |
| PPI++ | 65.5% | 73.6% | 91.1% / 85.9% | 4.9% |
| Stratified PPI++ | 68.4% | 66.7% | 92.9% / 81.5% | 10.1% |

Ratio of in-run stratified to the step-0 methods at the actual spread (95% bootstrap over agents):

| Agents, unit | vs stratified active PPI | vs stratified PPI++ |
| --- | --- | --- |
| Test (10), trial | 1.003 [0.953, 1.065] | 0.936 [0.863, 1.012] |
| Test (10), task | 0.988 [0.944, 1.033] | vs PPI++: 0.887 [0.830, 0.948] |
| Development (32), trial | 1.010 [0.973, 1.060] | 0.916 [0.872, 0.963] |
| Development (32), task | 0.982 [0.959, 1.010] | vs PPI++: 0.873 [0.836, 0.913] |

- **Stopping inside a run ties the best step-0 design here**, as Step 8b predicts: there is no
  in-run signal to use.
- **PPI++ and stratified PPI++ under-cover again** (89–93% on average, 82–86% for the worst agent),
  and at the actual spread they cost 6–13% more than ours.
- **The resampling unit changes the level, not the ranking.** Resampling tasks with their 5 trials
  gives compute of about 26% instead of 62%: the task's mean over 5 trials is much easier to predict
  from the task history than one trial, whose luck is 37% of the variance.

## The IRT shift test

Step 4 found that on SWE-bench Verified (one scaffold) IRT fill-in is as accurate as our estimator
at equal tokens and not biased for newer agents. Terminal-Bench's submissions span many scaffolds,
the shift that hurt TITRATE in its own evaluation. IRT was fitted on development and history agents'
outcomes and evaluated on the 10 test agents (`replay_tb2.py irt`, `predictor/irt_baselines.py`).
Error in points against each agent's true mean, ours at the same token share for each agent:

| Tasks run (of 89) | TITRATE-style: RMSE (bias) | Ours | p-IRT, random tasks | Ours |
| --- | --- | --- | --- | --- |
| 5 (6–7% of tokens) | 7.5 (+1.9) | 8.4 (0.0) | 10.0 (+0.4) | 8.2 |
| 10 (11–16%) | 4.9 (+1.0) | 4.5 (0.0) | 7.1 (+0.5) | 5.5 |
| 20 (23–31%) | 3.4 (+0.6) | 2.8 (0.0) | 4.7 (+0.5) | 3.7 |
| 30 (34–49%) | 2.8 (+0.9) | 1.8 (0.0) | 3.6 (+0.4) | 2.7 |
| TITRATE's ε = 4 stop (61%) | 2.1 (+0.6) | 1.4 (0.0) | | |

- **Here ours is more accurate than both IRT methods from about 10% of tokens**, and unbiased; the
  TITRATE-style method runs 0.6–1.9 points high on these agents. Only at the smallest budget is it
  ahead.
- The worst agent's error is also smaller for ours from 10 tasks on (8.3 against 9.8 points at 10
  tasks, 4.9 against 8.6 at 20).
- Our cross-fitted shift and scaled model floor change the error by at most 0.1 points here; every
  variant of ours covers 95–99% on average (93.2% for the worst agent).
- Only 10 test agents: these differences carry real sampling noise.

## What it means

1. The SWE-bench pattern holds on Terminal-Bench: almost all the saving comes from knowing each
   task's difficulty, outcomes become predictable only at the end of a run, and stopping inside a
   run adds nothing over the best step-0 design.
2. Against model-based compression the picture differs from Verified: across scaffolds the IRT
   methods pick up a small bias and lose their accuracy edge, while ours stays unbiased with valid
   intervals.

## Reproduce

```bash
.venv/bin/python -I terminal_bench/convert_tb2.py run          # download + convert (see FEASIBILITY.md)
.venv/bin/python -I terminal_bench/early_signal.py             # Step 8b
.venv/bin/python -I terminal_bench/replay_tb2.py inputs        # then tune, freeze, test, irt, report
```

Outputs: `results/early_signal_*.csv`, `results/tb2_8c_test_{trial,task}.csv`,
`results/tb2_8c_irt*.csv`; run data in `data/tb2/` (not committed).
