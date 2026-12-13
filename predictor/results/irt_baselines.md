# IRT baselines: tinyBenchmarks and TITRATE against in-run stopping

Script: `predictor/irt_baselines.py`. Results: `irt_baselines.csv` (one row per split, agent,
method and budget), `irt_baselines_summary.csv` (one row per split, method and budget) and
`irt_baselines_ours.csv` (our estimator per agent and token share). Tests:
`tests/test_irt_baselines.py`.

## In short

- **At the same tokens, IRT fill-in is as accurate as ours or more accurate, up to about 30% of
  tokens.**
  - At TITRATE's budget (112 tasks, 29% of tokens), the TITRATE-style method's RMSE is 1.9 points on
    both splits. Ours at the same tokens is 2.1 (leave one agent out) and 2.2 (temporal).
  - tinyBenchmarks' estimators on random tasks tie with ours: 2.5 against 2.3, and 2.6 against 2.5,
    at 22% of tokens.
  - All of them beat the plain mean of random tasks (3.8 to 3.9).
- **Ours pulls ahead only with more tokens.** At 200 tasks it ties the TITRATE-style method on
  leave one agent out (1.3 against 1.3) and beats it on temporal (1.4 against 1.9). The IRT errors
  stop shrinking; ours keeps falling.
- **No average bias for newer or stronger agents appeared.**
  - On the temporal split, the IRT estimators' mean error stays within ±1 point for the 11 newest
    agents, the strongest quarter, and the 7 agents stronger than every agent they were fitted on.
  - The exception is the anchor weighted mean, which is +15 points off for the strongest agent on
    leave one agent out.
  - The shift here is mild: one scaffold, and the frontier agents beat the best earlier agent by
    only 0.2 to 3.6 points.
- **The IRT methods fail on single agents, and nothing flags it.**
  - kimi-k2-instruct fails easy tasks far more often than its ability implies. The TITRATE-style
    method overestimates it by 4.4 to 6.4 points at 100 to 200 tasks, and by 9.4 points when it
    stops by its own rule. Its bound excludes the truth.
  - Running more tasks does not fix it.
  - At TITRATE's tokens, our worst agent has an RMSE of 3.2 (leave one out) and 3.4 (temporal)
    points, against 5.7 and 5.1 for the TITRATE-style method.
- **Intervals.**
  - tinyBenchmarks gives none.
  - The TITRATE-style bound covers 95% of agents on leave one agent out but 90% on temporal at 112
    and 200 tasks.
  - Ours covers the realized 500-task score 94.7 to 95.3% of the time on average from 10% of tokens
    on, and 93.4 to 94.4% at 5%. Its largest bias for any agent is 0.43 points, which is Monte Carlo
    noise.

## The question

tinyBenchmarks and TITRATE (an ICLR 2027 submission, under review) estimate an agent's benchmark
score from a subset of tasks. They fit item response theory (IRT) to earlier agents, run some tasks,
and fill in the rest with the model's predicted probabilities. Reviewers will want them compared
with ours on the same runs, so we asked two questions:

1. At the same tokens, how does their error compare with ours?
2. Are they biased for newer or stronger agents? Ours is unbiased by construction.

Before this, the repository had run only tinyBenchmarks' anchor selection
(`coverage/literature_baselines.py`) and IRT as a predictor (`irt_check.py`).

## What we did

**Data.** The 37 mini-swe-agent agents on the 500 SWE-bench Verified tasks: each run's outcome
and its tokens. Tokens are tokens in plus tokens out, summed over the run; for the 13 agents from
before mini-swe-agent 1.13 they are estimated as characters / 4.

**Held-out agents.** Every agent is scored by a model fitted without it.
- **Leave one agent out** (37 agents): the IRT model is fitted on the other 36.
- **Temporal** (31 agents): it is fitted only on agents submitted earlier, as in
  `coverage/standin_predictor.py`. Agents with fewer than 5 earlier ones are skipped. The 11
  newest agents (17 Feb 2026, mini-swe-agent 2.0) are fitted on the 26 before them.

**Methods.** Each is our implementation of the published idea, not the authors' code.

| Family | Method | Tasks run | Score | Interval |
| --- | --- | --- | --- | --- |
| Reference | random: mean | n drawn uniformly | plain mean | normal, finite-population |
| tinyBenchmarks | random: IRT, p-IRT, gp-IRT | n drawn uniformly | see below | none |
| tinyBenchmarks | anchor: weighted mean, IRT, p-IRT, gp-IRT | one per k-means cluster of the tasks' outcomes over the training agents | see below | none |
| tinyBenchmarks | anchor-IRT: the same four | one per k-means cluster of the tasks' IRT parameters | see below | none |
| TITRATE | TITRATE-style | one at a time, the most informative at the current ability | fill-in minus the bias seen in replay | its error bound |
| TITRATE | TITRATE-style, stop at 4 points | the same, until the bound is at most 4 points | the same | its error bound |
| Our addition | random: IRT + correction | n drawn uniformly | IRT prediction plus the mean residual | normal, finite-population |

- **The IRT model** is a 2PL: P(agent solves task j) = sigmoid(a_j (θ − b_j)). It is fitted by joint
  MAP on the training agents, with θ ~ N(0, 1) and b ~ N(0, 3²).
  - tinyBenchmarks-style: log a ~ N(0, 0.5²), as in `irt_check.py`. The paper fits a
    multidimensional model to hundreds of models. With 36 agents a 2PL already adds next to nothing
    over the solve rate (`irt_check.py`), so we use one dimension.
  - TITRATE-style: the discriminations are pulled toward 1 (penalty (a − 1)² / (2 · 0.5²)) and
    clipped to [0.4, 2.5].
- **tinyBenchmarks' estimators.** The agent's ability θ is fitted on the tasks it ran (near-MLE,
  prior N(0, 3²)).
  - IRT: the mean predicted probability over all 500 tasks.
  - p-IRT: the outcomes of the tasks run plus the predicted probabilities of the others.
  - gp-IRT: λ · mean + (1 − λ) · p-IRT. We set λ to minimize the squared error in replay. The paper
    sets it from p-IRT's estimated bias and the mean's variance, with the same aim. The fitted λ is
    0.02 to 0.15, and up to 0.42 for anchors on the temporal split.
- **TITRATE-style.**
  - The ability is a MAP estimate with prior N(0, 1).
  - The estimate is p-IRT's fill-in minus the mean error seen in replay after the same number of
    tasks.
  - The error bound is c · se, where se is the fill-in's standard error: the unrun tasks' Bernoulli
    noise plus the ability's uncertainty.
  - At a fixed budget, c is the replay's 95% conformal quantile of |error| / se (median 2.1 to 4.4
    across budgets).
  - The stopping version stops at the first n ≥ 10 with c · se ≤ 4 points. Here c is the smallest
    value that keeps 95% of the replayed agents within 4 points (median 2.8 on leave one out, 2.4
    on temporal).
- **Replay.** Anything a method tunes, it tunes on the training agents alone: each is left out of
  the IRT fit in turn and scored like a new agent. That covers gp-IRT's λ and TITRATE's bias,
  multipliers and stopping rule.
- **IRT + correction** is in neither paper. It is prediction-powered inference with the IRT
  predictor: the AIPW estimator that Zhang, Dorner & Hardt (2025) found to beat random sampling for
  targets stronger than the calibration models.

**Budgets.** 25, 50, 100, 112 (TITRATE's number at ε = 4) and 200 tasks.
- Random selection is repeated over 1,000 draws per agent and budget, and the anchors over 10
  k-means seeds.
- The TITRATE-style method is deterministic, so there is one evaluation per agent. Its "within ±4"
  and coverage are shares of agents: one agent is 3 points of percentage.

**Ours** is the headline "in-run, stratified" design of `baselines.py`: in-run stopping with
equal-chance strata of 50 runs and the proven interval (`balanced.py`), on the held-out gold
LightGBM predictions.
- It is simulated on each agent's fixed 500 tasks, with 2,000 stopping draws per point. The token
  shares run from its lowest (about 5%, set by the 0.05 floor) to 75%.
- It is then interpolated to each method's token share for that agent, so every comparison is at
  the same tokens, agent by agent.
- It uses the learned-remaining-cost policy on both splits, as the headline does.
  - Leave one agent out: `cost_aware_inputs.pkl`.
  - Temporal: `cost_aware_temporal_inputs.pkl`, written by `cost_aware.py --split temporal`. Its
    predictor and its remaining-cost model saw only earlier agents.
- The tracking policy, which needs no cost model, is in the CSVs too (`ours_tracking_*`).

**Metrics.** All errors are against the agent's score on all 500 tasks, in points.
- MAE and RMSE, over agents and draws.
- Mean signed bias: overall; for the 11 newest agents; for the strongest quarter (9 of 37, 8 of
  31); and for the "frontier", the agents stronger than every agent their model was fitted on (1
  of 37, 7 of 31).
- The worst agent's RMSE, and the share of evaluations within ±4 points.
- Coverage of the 95% interval where a method has one. Ours is given two ways:
  - **as in the paper**: it also covers the agent's expected score, so here it is cautious;
  - **for the realized score**: the design part of `proven_variance`, without the task-sampling
    term θ(1 − θ)/n. This is the like-for-like one.

## Results

### At TITRATE's budget: 112 tasks

Errors are in points. "Ours" is our estimator at the same tokens as that row's method, agent by
agent. The pure IRT estimator is within 0.1 points of p-IRT everywhere, so it is left out here (it
is in the CSVs).

**Leave one agent out (37 agents)**

| Method | Tokens | MAE | RMSE | Worst agent | Within ±4 | Interval covers | Ours: MAE | Ours: RMSE | Ours: worst | Ours: within ±4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random: mean | 22% | 3.1 | 3.9 | 4.3 | 70% | 95% | 1.8 | 2.3 | 3.0 | 91% |
| random: p-IRT | 22% | 2.0 | 2.5 | 3.5 | 89% | none | 1.8 | 2.3 | 3.0 | 91% |
| random: gp-IRT | 22% | 2.0 | 2.5 | 3.5 | 90% | none | 1.8 | 2.3 | 3.0 | 91% |
| anchor: weighted mean | 27% | 3.0 | 4.2 | 15.1 | 80% | none | 1.6 | 2.1 | 2.7 | 94% |
| anchor: p-IRT | 27% | 1.6 | 2.1 | 4.5 | 94% | none | 1.6 | 2.1 | 2.7 | 94% |
| anchor-IRT: gp-IRT | 25% | 1.8 | 2.3 | 5.5 | 91% | none | 1.7 | 2.2 | 2.9 | 93% |
| **TITRATE-style** | 29% | **1.5** | **1.9** | 5.7 | **97%** | 95% | 1.6 | 2.1 | 3.2 | 94% |
| random: IRT + correction | 22% | 2.0 | 2.6 | 3.4 | 88% | 95% | 1.8 | 2.3 | 3.0 | 91% |

**Temporal (31 agents)**

| Method | Tokens | MAE | RMSE | Worst agent | Within ±4 | Interval covers | Ours: MAE | Ours: RMSE | Ours: worst | Ours: within ±4 |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| random: mean | 22% | 3.1 | 3.8 | 4.3 | 71% | 94% | 2.0 | 2.5 | 3.3 | 89% |
| random: p-IRT | 22% | 2.0 | 2.6 | 3.5 | 88% | none | 2.0 | 2.5 | 3.3 | 89% |
| random: gp-IRT | 22% | 2.0 | 2.6 | 3.5 | 88% | none | 2.0 | 2.5 | 3.3 | 89% |
| anchor: weighted mean | 22% | 3.6 | 5.2 | 16.0 | 74% | none | 2.2 | 2.9 | 5.4 | 85% |
| anchor: p-IRT | 22% | 1.7 | 2.3 | 5.9 | 92% | none | 2.2 | 2.9 | 5.4 | 85% |
| anchor-IRT: gp-IRT | 20% | 2.1 | 2.7 | 7.7 | 90% | none | 2.3 | 3.0 | 5.4 | 84% |
| **TITRATE-style** | 29% | **1.5** | **1.9** | 5.1 | **97%** | 90% | 1.7 | 2.2 | 3.4 | 92% |
| random: IRT + correction | 22% | 2.1 | 2.6 | 3.5 | 87% | 94% | 2.0 | 2.5 | 3.3 | 89% |

- **The TITRATE-style method is the most accurate on average.** Agent by agent, ours has the lower
  RMSE for only 12 of 37 agents (leave one out) and 9 of 31 (temporal).
- **tinyBenchmarks with random tasks ties with ours.** Ours is better for 25 of 37 and 15 of 31
  agents. The anchor selections beat ours for most agents: against anchor p-IRT, ours is better for
  only 10 of 37 and 4 of 31.
- **IRT + correction** is unbiased and has an honest interval, and it is close to ours at these
  tokens (2.6 against 2.3 and 2.5).
- **Adaptive selection costs more tokens per task.** 22% of the tasks cost 29% of the tokens,
  because tasks near the agent's own level are long. TITRATE reports the same effect (18% of
  tasks, 22% of the cost).
- **On the temporal split, the anchors run fewer tasks than the budget for the 6 earliest agents**
  (48 to 55). With 6 or 7 training agents the tasks have few distinct outcome patterns. This makes
  their average 101 tasks.

### Across budgets

RMSE in points, theirs / ours at the same tokens, with the tokens in brackets. A star marks budgets
where some agents' token share is below our lowest (about 5%), so ours spends a little more there.

**Leave one agent out**

| Method | 25 tasks | 50 | 100 | 112 | 200 |
| --- | --- | --- | --- | --- | --- |
| random: mean | 9.1 / 6.1* (5%) | 6.2 / 3.9 (10%) | 4.2 / 2.5 (20%) | 3.9 / 2.3 (22%) | 2.5 / 1.5 (40%) |
| random: p-IRT | 5.8 / 6.1* (5%) | 4.0 / 3.9 (10%) | 2.7 / 2.5 (20%) | 2.5 / 2.3 (22%) | 1.7 / 1.5 (40%) |
| anchor: p-IRT | 4.8 / 5.6* (6%) | 3.1 / 3.6 (12%) | 2.3 / 2.3 (24%) | 2.1 / 2.1 (27%) | 1.6 / 1.3 (47%) |
| anchor-IRT: gp-IRT | 5.5 / 5.7* (6%) | 3.5 / 3.7 (11%) | 2.4 / 2.3 (23%) | 2.3 / 2.2 (25%) | 1.7 / 1.3 (45%) |
| TITRATE-style | 4.2 / 5.2* (7%) | 2.9 / 3.6 (14%) | 2.1 / 2.2 (26%) | 1.9 / 2.1 (29%) | 1.3 / 1.3 (48%) |
| random: IRT + correction | 6.1 / 6.1* (5%) | 4.2 / 3.9 (10%) | 2.8 / 2.5 (20%) | 2.6 / 2.3 (22%) | 1.7 / 1.5 (40%) |

**Temporal**

| Method | 25 tasks | 50 | 100 | 112 | 200 |
| --- | --- | --- | --- | --- | --- |
| random: mean | 9.0 / 6.3* (5%) | 6.2 / 4.1 (10%) | 4.1 / 2.7 (20%) | 3.8 / 2.5 (22%) | 2.5 / 1.6 (40%) |
| random: p-IRT | 6.0 / 6.3* (5%) | 4.1 / 4.1 (10%) | 2.8 / 2.7 (20%) | 2.6 / 2.5 (22%) | 1.7 / 1.6 (40%) |
| anchor: p-IRT | 4.4 / 6.1* (5%) | 3.5 / 4.1 (10%) | 2.4 / 3.0 (20%) | 2.3 / 2.9 (22%) | 1.8 / 2.4 (36%) |
| anchor-IRT: gp-IRT | 5.3 / 6.1* (5%) | 3.7 / 4.2 (10%) | 3.0 / 3.1 (18%) | 2.7 / 3.0 (20%) | 2.1 / 2.4 (36%) |
| TITRATE-style | 3.5 / 5.5* (7%) | 2.3 / 3.6 (14%) | 1.9 / 2.4 (26%) | 1.9 / 2.2 (29%) | 1.9 / 1.4 (50%) |
| random: IRT + correction | 6.3 / 6.3* (5%) | 4.3 / 4.1 (10%) | 2.8 / 2.7 (20%) | 2.6 / 2.5 (22%) | 1.7 / 1.6 (40%) |

- **Up to 112 tasks, the TITRATE-style RMSE is lower than ours by 4 to 20% on leave one out and by
  14 to 36% on temporal.** The gap is widest at small budgets, where learning the agent's ability
  from its own results matters most.
- **At 200 tasks ours ties (1.3 against 1.3) or wins (1.4 against 1.9).** On temporal the
  TITRATE-style RMSE does not move from 112 to 200 tasks.
- **Worst agent, theirs / ours.** For the TITRATE-style method at 25, 50, 100, 112 and 200 tasks:
  - leave one out: 11.3 / 8.1, 7.6 / 6.3, 6.4 / 3.3, 5.7 / 3.2 and 4.8 / 2.0;
  - temporal: 7.6 / 8.1, 5.9 / 5.3, 4.4 / 3.6, 5.1 / 3.4 and 5.9 / 1.9.

### Bias for newer and stronger agents

Mean signed error in points: at 112 tasks, and at the TITRATE-style method's own stop.

| Split | Method | All agents | Newest (11) | Strongest quarter | Frontier |
| --- | --- | --- | --- | --- | --- |
| leave one out | random: p-IRT | 0.0 | +0.1 | +0.1 | +0.1 |
| leave one out | anchor: weighted mean | +0.8 | +0.2 | 0.0 | **+15.0** |
| leave one out | anchor: p-IRT | +0.4 | −0.3 | −0.2 | +0.2 |
| leave one out | anchor-IRT: gp-IRT | 0.0 | +0.2 | +0.9 | +3.0 |
| leave one out | TITRATE-style | −0.1 | +0.2 | +0.6 | +0.3 |
| leave one out | TITRATE-style, stop at 4 points | +0.1 | +0.1 | +0.2 | −1.3 |
| leave one out | ours, at TITRATE's tokens | 0.0 | 0.0 | 0.0 | 0.0 |
| temporal | random: p-IRT | 0.0 | 0.0 | +0.1 | 0.0 |
| temporal | anchor: weighted mean | −1.0 | +0.5 | +0.4 | +0.3 |
| temporal | anchor: p-IRT | +0.1 | −0.5 | −0.7 | −0.8 |
| temporal | anchor-IRT: gp-IRT | +0.2 | 0.0 | +0.3 | +0.3 |
| temporal | TITRATE-style | −0.4 | −0.6 | 0.0 | −0.6 |
| temporal | TITRATE-style, stop at 4 points | +0.3 | 0.0 | +0.2 | −0.7 |
| temporal | ours, at TITRATE's tokens | 0.0 | 0.0 | 0.0 | 0.0 |

The frontier is 1 agent on leave one out and 7 on temporal.

- **The expected drift did not appear on the temporal split.** Every IRT estimator stays within
  ±1 point for the newest, strongest and frontier agents. On leave one agent out, the one frontier
  agent is off by +15.0 (anchor weighted mean), +3.0 (anchor-IRT gp-IRT) and −1.3 (TITRATE's stop).
- **The anchor weighted mean (Anchor Points) is far off for single agents.** It is +15 points for
  the strongest agent on leave one out, and its worst agent is off by 16 points on temporal. Its
  clusters come from other agents, and a strong agent solves most of the anchors, each of which
  stands for a whole cluster.
- **The temporal split here is a mild shift.** All 37 agents use one scaffold, mini-swe-agent. The
  7 frontier agents beat the best earlier agent by only 0.2 to 3.6 points. TITRATE's drop (85%
  within ±4 on later Verified submissions) came from a leaderboard of many scaffolds.

### Where IRT goes wrong: one agent the model misreads

kimi-k2-instruct (43.8% solved) is the worst agent for the TITRATE-style method on both splits,
and for tinyBenchmarks on random tasks.
- **It fails easy tasks.** Of the 122 tasks that at least 90% of the other agents solve, it fails
  27%. o4-mini, with the same score (45%), fails 7%.
- **It does better on middling tasks.** It solves 66% of those that 70 to 90% of agents solve,
  against 57% for o4-mini.
- **The 2PL cannot fit that shape.** Even at the ability fitted on all 500 of its tasks, it expects
  the agent to solve 88% of those easy tasks; it solves 73%.
- **Adaptive selection makes it worse.** It runs only tasks near the agent's level, where the agent
  does better than its ability implies. So the ability comes out too high, and the unrun easy tasks
  are filled in too high.

| kimi-k2-instruct, TITRATE-style | 25 tasks | 50 | 100 | 112 | 200 | own stop |
| --- | --- | --- | --- | --- | --- | --- |
| Error, leave one out | +11.3 | +7.6 | +6.4 | +5.7 | +4.8 | +5.8 (117 tasks) |
| Its bound, ± | 9.7 | 6.9 | 5.3 | 5.5 | 2.9 | 4.0 |
| Error, temporal | +6.0 | +5.9 | +4.4 | +5.1 | +5.9 | +9.4 (32 tasks) |
| Its bound, ± | 6.1 | 2.5 | 3.1 | 2.0 | 2.3 | 4.0 |
| Ours at the same tokens, RMSE, temporal | 7.0 | 4.5 | 3.4 | 3.2 | 1.8 | 5.7 |

- **The bound misses at every budget but one** (temporal, 25 tasks), and the error does not shrink
  with more tasks. This is the bias that tinyBenchmarks' authors warn "does not vanish with sample
  size" under misspecification.
- **The same fill-in on random tasks is fooled much less.** Random p-IRT is off by +0.1 to +1.4
  points on average for this agent, because random tasks include the easy ones.
- **Ours has no such failure mode.** A wrong prediction for this agent costs it a wider interval,
  not a biased score.

### Intervals

Coverage of the realized 500-task score. For ours, the budgets are random sampling's token shares
(5%, 22% and 40%).

| Interval | Leave one out: 25 / 112 / 200 tasks | Temporal: 25 / 112 / 200 tasks | Half-width at 112, points |
| --- | --- | --- | --- |
| random: mean, finite-population | 93.8 / 94.5 / 94.8% | 93.4 / 94.5 / 94.6% | 7.6 / 7.5 |
| random: IRT + correction | 90.7 / 94.6 / 94.5% | 90.9 / 94.3 / 94.5% | 4.9 / 5.1 |
| TITRATE-style bound (share of agents) | 97.3 / 94.6 / 97.3% | 93.5 / 90.3 / 90.3% | 4.6 / 3.4 |
| Ours, as in the paper | 95.3 / 99.3 / 99.9% | 95.6 / 99.0 / 99.8% | 6.2 / 6.5 |
| Ours, realized score | 93.4 / 95.3 / 95.1% | 94.1 / 95.0 / 95.0% | 4.6 / 5.0 |

- **tinyBenchmarks' IRT, p-IRT and gp-IRT, and the anchor weighted mean, give no interval.**
- **The TITRATE-style bound is calibrated on earlier agents.** It holds for agents like them (leave
  one out) and runs short under the temporal shift: it misses 3 of 31 agents at 112 and 200 tasks.
- **Ours covers the realized score 95% on average from 10% of tokens on** (94.7 to 95.3%). At the
  points compared here, its worst single agent is 89.8% at 5 to 9% of tokens, where few runs
  finish, 93.1% at 10 to 19%, and 91.2% at 20 to 67%. The paper's interval covers at least 93.3%
  for every agent.
- **Near the top of our grid (60 to 75% of tokens) nearly every run finishes.** The realized-score
  interval then rests on a handful of stopped runs and can run far too narrow for single agents:
  36% for gpt-5-nano at 75% on temporal, where its error is 0.3 points and its half-width 0.4. The
  comparisons reach those shares only for some agents at 200 tasks. The paper's interval covers
  100% there.

### TITRATE's stopping rule at ε = 4 points

| | Leave one out | Temporal |
| --- | --- | --- |
| Tasks run, mean (range) | 93 (40 to 160) | 91 (24 to 204) |
| Tokens | 23.6% | 24.7% |
| Within ±4 points | 35 of 37 (95%) | 30 of 31 (97%) |
| Its bound covers | 35 of 37 (95%) | 29 of 31 (94%) |
| RMSE / worst agent, points | 2.2 / 5.8 | 2.5 / 9.4 |
| Ours at the same tokens: RMSE / worst / within ±4 | 2.3 / 3.7 / 91% | 3.3 / 6.6 / 84% |

- **The replica lands where TITRATE reports**: TITRATE ran 112 tasks at ε = 4 with 94% of agents
  within ±4.
- **The rule stops early for some agents**: 24 to 47 tasks for several on temporal. There ours is
  noisy too (an RMSE of up to 6 points for those agents), but the rule also stops kimi-k2-instruct
  after 32 tasks at +9.4 points.

## What it means

1. **We cannot claim lower error than IRT-based compression at equal tokens on these data.** On
   average, the TITRATE-style method is more accurate up to about 30% of tokens. tinyBenchmarks on
   random tasks ties with ours. Ours wins only with more tokens and in the worst case.
2. **What ours offers instead is a guarantee for each agent.** There is no bias whatever the
   predictor, and the interval covers. The fill-in methods win by betting that the unrun tasks'
   surprises cancel for this agent, so they are not charged for them. Here the bet pays for most
   agents: at 112 tasks the TITRATE-style method is within 4 points for 36 of 37. For the agent it
   misreads, nothing flags the failure.
3. **IRT's edge at small budgets comes from learning the agent's ability from its own results.**
   Ours fixes its first guess from other agents only. Recalibration (C1 in EXPERIMENTS.md) and
   strength learned during the batch (C2) are the unbiased ways to borrow that. An IRT prediction at
   the agent's learned ability could be our first guess: "let IRT guess, let randomization certify".
4. **IRT + correction is the bridge.** It uses the same IRT predictions but corrects them with a
   random sample. It stays unbiased, covers 94 to 95% from 100 tasks on, and comes within 0.3
   points of ours at 20 to 40% of tokens. This agrees with the earlier finding that the step-0
   prediction carries most of our saving.
5. **This split does not test the shift that hurt TITRATE.** A leaderboard of mixed scaffolds, or a
   split that holds out a scaffold, would.

## Caveats

- **These are our implementations, not the authors' code.** The choices are ours: a one-dimensional
  2PL, the priors and the 0.5 penalty, λ tuned in replay, and TITRATE's bound, conformal multipliers,
  replay protocol (each training agent left out in turn) and n ≥ 10 before stopping. TITRATE
  calibrates on random 75/25 splits of 22 to 174 agents; we have 36 or fewer training agents.
- **37 agents with one scaffold.** Task difficulty transfers well between them, which favours IRT.
  Our results say little about leaderboards that mix scaffolds.
- **Deterministic methods are counted per agent.** For the TITRATE-style method, one agent is about
  3 points of percentage in "within ±4" and coverage.
- **Ours on temporal needs `cost_aware_temporal_inputs.pkl`.** It comes from the `--split temporal`
  option of `cost_aware.py`, added in parallel to this work and not yet merged. With
  `--temporal-inputs data/predictor/predictions_gold_temporal.pkl` the script falls back to the
  tracking policy.
- **Ours cannot go below about 5% of tokens** with its 0.05 floor. At 25 tasks some agents' matched
  share is below that (starred), so ours spends slightly more there.
- **The target is the realized 500-task score.** Our paper interval also covers the expected score,
  so it is wider than needed here. The realized-score interval is the like-for-like one; Theorem B4
  (a) in THEORY_BALANCED.md covers it asymptotically.
- **Monte Carlo noise.** Ours uses 2,000 stopping draws per point and 1,000 random draws per agent
  and budget. Its largest bias for any agent (0.43 points) is consistent with that noise.
- **Tokens for the 13 earliest agents are estimates** (characters / 4).

## Reproduce

```bash
# the temporal inputs, if missing (cost_aware.py's --split temporal)
python predictor/cost_aware.py --predictions data/predictor/predictions_gold_temporal.pkl \
    --split temporal --name cost_aware_temporal --threads 4
python -I predictor/irt_baselines.py --replicates 2000 --tracking   # 13 to 27 minutes, 2 workers
pytest tests/test_irt_baselines.py
```

- **Inputs.** `data/predictor/cost_aware_inputs.pkl` has the outcomes, run tokens, held-out gold
  LightGBM predictions and learned remaining cost; `cost_aware_temporal_inputs.pkl` has the same
  for the temporal split.
- **Shared code.** The script uses `balanced.py`, `coverage/stopping.py` and
  `coverage/literature_baselines.py` (`anchor_tasks`) without changing them.
- **Threads.** It pins each worker to one thread.
