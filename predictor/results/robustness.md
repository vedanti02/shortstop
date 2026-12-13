# Is the headline comparison robust?

The paper compares stopping inside a run with designs that decide before step 1
(`baselines.py`). Stratified in-run stopping needs 45.3% of full-run compute and the best step-0
design, stratified active PPI, 47.8%. Per agent the ratio is 0.947, cheaper for 29 of 37 agents
(sign test p = 0.0008). The paper calls this a further 5% saving.

This note checks that claim four ways:

1. two methods from the literature, PPI++ and stratified PPI++, under the same protocol;
2. other training seeds of the predictor;
3. a pipeline with no input from the reference solution ("gold" features);
4. a temporal split, where everything about an agent comes from agents submitted earlier.

## Verdict

- **Against stratified active PPI, the gap survives training seeds and the loss of gold
  features, but not the temporal split.**
  - Seeds: 0.939 to 0.952 for every seed, each 95% interval below 1. Pooled over three seeds
    it is 0.946 [0.917, 0.972].
  - Without gold features: 0.957 [0.929, 0.983], so about 4% instead of 5%.
  - Temporal split: 0.997 [0.968, 1.028], cheaper for 13 of 25 agents. With κ tuned on all
    other agents instead of earlier ones it is 0.982 [0.954, 1.009]. Neither is a saving we can
    claim.
- **Against PPI++, it depends on which interval you trust.**
  - On the reported width PPI++ ties with stratified in-run stopping in every leave-one-agent-out
    run (0.968 to 0.995, no interval clearly below 1). On the temporal split PPI++ is cheaper
    (our ratio 1.051 [1.007, 1.099]).
  - But PPI++ gets there by finishing only 5% of runs, where its interval is too narrow. It
    covers 92.4 to 92.8% on average, and under 93% for half the agents or more. Ours covers
    95.1 to 95.3%.
  - At equal real precision, measured by the actual spread of the estimates, stopping inside a
    run is cheaper than the better PPI++ variant: 0.857 to 0.907 on leave-one-agent-out, and
    0.926 [0.884, 0.971] on the temporal split.
- **So the claim needs two qualifiers.** It holds on leave-one-agent-out with honest intervals.
  On the temporal split the extra saving from stopping inside a run is 0 to 4%, and no interval
  excludes 1. Against PPI++ it holds only at equal actual precision.

## How it is scored

Everything uses `baselines.py` and its protocol:

- **Agents.** Each of the 37 SWE-bench Verified agents is scored by models that never saw it
  (25 or 31 on the temporal split).
- **Replicates.** A replicate resamples the agent's 500 tasks with replacement and runs the
  method. Each method's budget parameter (κ, or the share q of runs finished) is tuned on 300
  replicates of the other agents. The scored row uses 1,000 new replicates.
- **Compute.** Variance × expected tokens, relative to finishing every run, for an interval as
  narrow as full runs'. "Reported" uses the width the method reports. "Actual" uses the real
  spread of the estimates over the replicates. A too-narrow interval lowers the first, not the
  second.
- **Ratio.** Per agent, the compute of `in-run, stratified` divided by the other method's. The
  tables give its geometric mean, a 95% bootstrap interval over agents (20,000 resamples), the
  agents where ours is cheaper, and a two-sided sign test.
- **Code changes.** `baselines.py` gained PPI++ and stratified PPI++, the actual compute
  (`relative_compute_actual`) in both CSVs, and the options `--split temporal`,
  `--tune-on actual`, `--tuning` and `--summarize` (with `--pool` and `--agents-of`).
  `cost_aware.py` gained `--cost-features process`, `--split temporal` and `--threads`. The
  defaults are unchanged. Tests: `tests/test_baselines_extended.py`.

## 1. The extended script reproduces the old numbers

`baselines_v2` reruns the default command with the extended script. All 185 old rows (37 agents
× 5 methods) pick the same κ, with identical coverage and token share. The largest compute
difference is 3 × 10⁻¹¹ relative: floating-point rounding, not Monte Carlo noise. The same holds
for all 2,220 rows of the tuning grid. The new methods draw their own random numbers, so the old
rows do not move.

## 2. PPI++ and stratified PPI++ under the same protocol

- **What they are.** Both are `coverage/literature_baselines.py`'s implementations, with its
  variances. PPI++ finishes exactly q n runs chosen at random and weights the step-0 prediction
  by a factor λ fitted on them (Angelopoulos et al., 2023). Stratified PPI++ does the same within
  five strata of the prediction, with one λ per stratum and the residual variance divided by
  m − 2 (Fisch et al., 2024). Like PPI, they tune q on the other agents, between 5% and 100%.
- **Result** (gold features, leave one agent out, training seed 0, 37 agents):

  | Method | Compute, reported | Compute, actual | Worst agent | Coverage, mean (worst) | Tokens | Tuned setting |
  | --- | --- | --- | --- | --- | --- | --- |
  | in-run, stratified | **45.3%** | **43.4%** | 1.40x | 95.2% (93.7%) | 8.3% | κ median 0.37 |
  | in-run | 47.7% | 48.0% | 3.09x | 94.9% (92.9%) | 8.3% | κ median 0.37 |
  | stratified active PPI | 47.8% | 45.9% | 1.41x | 94.9% (93.3%) | 8.8% | κ median 0.25 |
  | active PPI | 51.1% | 51.4% | 4.85x | 94.8% (92.9%) | 8.6% | κ median 0.25 |
  | PPI | 54.6% | 55.5% | 5.25x | 94.3% (92.2%) | 5.0% | q = 5% for 37 of 37 |
  | PPI++ | 45.8% | 49.5% | **0.80x** | 92.8% (89.6%) | 5.0% | q = 5% for 37 of 37 |
  | stratified PPI++ | 51.8% | 47.8% | 0.99x | 93.9% (88.8%) | 7.0% | q = 7% for 36 of 37 |

  "Worst agent" is the costliest agent's compute for the reported width. "Tokens" is the median
  share of full-run tokens spent.

- **On the reported width, PPI++ ties with stopping inside a run.** Tuning picks the smallest
  share allowed, q = 5%: 25 finished runs out of 500. There PPI++ reports 45.8% against our
  45.3%. The per-agent ratio is 0.988 [0.947, 1.034], cheaper for 21 of 37 agents (p = 0.51).
- **But its interval is too narrow there.** It covers 92.8% on average and under 93% for 19 of
  37 agents; ours covers at least 93.7% for every agent. Its plug-in variance treats λ, fitted
  on the same 25 runs, as known. By the real spread of its estimates, PPI++ needs 49.5%.
- **At equal real precision, stopping inside a run beats both variants.** On the actual spread
  the better one is stratified PPI++ (47.8%). Against it our ratio is 0.907 [0.860, 0.952],
  cheaper for 32 of 37 agents. Against stratified active PPI it is 0.944 [0.911, 0.973].
- **PPI++ is the safest in the worst case.** Its fitted weight shrinks a predictor that
  misjudges the agent, so no agent costs more than full runs (worst 0.80x). Stratified in-run
  stopping costs 1.40x for the weakest agent (9% resolved, predicted 63% on average). This
  matches the earlier comparison under the other protocol (`coverage/README.md`).

## 3. Training seeds

- **Question.** The paper says training seeds move compute by up to 3.4% and treats smaller
  differences between single training runs as noise. Is the 5% gap a lucky seed?
- **What we did.** We reran the comparison on the predictor trained with seeds 1 and 2, and on
  the 3-seed average. Their inputs already existed (`cost_aware_seed1_inputs.pkl`,
  `cost_aware_seed2_inputs.pkl`, `cost_aware_ens3_inputs.pkl`). Each holds exactly the
  predictions of `predictions_gold_loao_{seed1,seed2,ens3}.pkl`: the gold leave-one-agent-out
  LightGBM, retrained with `--seed 1`, `--seed 2` or `--seeds 0,1,2`. Their remaining cost is
  identical to seed 0's, because the cost model never sees the prediction and always uses seed
  0. So only the success predictor's seed changes.
- **Result.** Each cell is compute for the reported width / the actual spread (mean coverage):

  | Predictor | in-run, stratified | stratified active PPI | PPI++ | stratified PPI++ |
  | --- | --- | --- | --- | --- |
  | Seed 0 (the paper's) | 45.3% / 43.4% (95.2%) | 47.8% / 45.9% (94.9%) | 45.8% / 49.5% (92.8%) | 51.8% / 47.8% (93.9%) |
  | Seed 1 | 44.3% / 42.4% (95.3%) | 47.2% / 45.3% (94.8%) | 45.8% / 49.6% (92.7%) | 51.3% / 47.8% (93.6%) |
  | Seed 2 | 45.8% / 43.3% (95.3%) | 48.1% / 45.9% (94.9%) | 46.2% / 49.9% (92.8%) | 52.8% / 51.4% (94.2%) |
  | 3-seed average | 44.7% / 42.3% (95.3%) | 47.4% / 45.5% (94.9%) | 45.7% / 49.3% (92.8%) | 51.8% / 50.1% (94.5%) |

  Ratio of `in-run, stratified` to each method: geometric mean [95% interval]; agents cheaper;
  sign test.

  | Predictor | vs stratified active PPI, reported | vs PPI++, reported | vs stratified active PPI, actual | vs better PPI++, actual |
  | --- | --- | --- | --- | --- |
  | Seed 0 | 0.947 [0.919, 0.974]; 29/37; p = 0.0008 | 0.988 [0.947, 1.034]; 21/37; p = 0.51 | 0.944 [0.911, 0.973]; 26/37; p = 0.02 | 0.907 [0.860, 0.952]; 32/37 |
  | Seed 1 | 0.939 [0.911, 0.965]; 30/37; p = 0.0002 | 0.968 [0.930, 1.004]; 25/37; p = 0.047 | 0.935 [0.906, 0.964]; 28/37; p = 0.003 | 0.887 [0.856, 0.916]; 34/37 |
  | Seed 2 | 0.952 [0.921, 0.978]; 25/37; p = 0.047 | 0.991 [0.944, 1.044]; 20/37; p = 0.74 | 0.943 [0.914, 0.970]; 28/37; p = 0.003 | 0.869 [0.827, 0.908]; 34/37 * |
  | Seeds 0 to 2 pooled | 0.946 [0.917, 0.972]; 29/37; p = 0.0008 | 0.982 [0.941, 1.026]; 23/37; p = 0.19 | 0.941 [0.911, 0.968]; 28/37; p = 0.003 | 0.878 [0.842, 0.914]; 35/37 |
  | 3-seed average | 0.943 [0.914, 0.968]; 29/37; p = 0.0008 | 0.977 [0.937, 1.020]; 24/37; p = 0.099 | 0.929 [0.898, 0.957]; 30/37; p = 0.0002 | 0.857 [0.819, 0.891]; 35/37 * |

  "Pooled" takes each agent's geometric mean over the three seeds first. "Better PPI++" is the
  variant with the lower actual compute: stratified PPI++, except where marked * (PPI++).

- **The gap to stratified active PPI holds at every seed.** The ratio stays between 0.939 and
  0.952, and every interval is below 1.
- **Seeds move both methods together.** Reported levels move by up to 3.3% across seeds
  (in-run, stratified: 44.3% to 45.8%), close to the paper's 3.4%. But per agent, the log ratios of two
  seeds correlate 0.95 to 0.98. 24 agents are cheaper under every seed, and 6 under none. The 3%
  rule is for levels from different training runs; a paired ratio on the same predictions moves
  by only 1.3 points.
- **Agent by agent, seed 2 is weaker.** It is cheaper for 25 of 37 agents (p = 0.047), so "most
  agents" is less firm than the geometric mean.
- **PPI++ ties on the reported width at every seed** and loses by 9 to 14% on the actual spread.

## 4. Without gold features

- **Question.** Gold features compare the agent's work with the reference fix. They sharpen the
  prediction mid-run more than at step 0 (`predictor/README.md`, Check 2), so they might favour
  stopping inside a run. Does the gap survive without them?
- **What we did.** The predictor is `predictions_process_loao.pkl` (`train_lgbm.py --features
  process`). `cost_aware.py`'s two regressions also used gold features: the nine reference-fix
  checks, and three static task columns taken from the fix (`gold_lines`, `gold_files_n`,
  `f2p_n`). The new `--cost-features process` drops all twelve (`repo_code` was never a
  feature), so no input of the pipeline uses the fix. The remaining-cost model does not suffer:
  its median correlation with the true remaining cost is 0.62 with or without them.
- **Result** (37 agents; compute for the reported width / actual spread):

  | Method | Gold features (seed 0) | No gold features |
  | --- | --- | --- |
  | in-run, stratified | 45.3% / 43.4% | 45.5% / 43.5% |
  | in-run | 47.7% / 48.0% | 48.2% / 48.4% |
  | stratified active PPI | 47.8% / 45.9% | 47.6% / 45.5% |
  | active PPI | 51.1% / 51.4% | 51.0% / 51.2% |
  | PPI++ | 45.8% / 49.5% | 45.8% / 49.3% |
  | stratified PPI++ | 51.8% / 47.8% | 51.8% / 50.2% |

  Ratio against stratified active PPI: 0.957 [0.929, 0.983], cheaper for 27 of 37 (p = 0.008),
  on the reported width; 0.956 [0.928, 0.983], 23 of 37 (p = 0.19), on the actual spread.
  Against PPI++: 0.995 [0.954, 1.046] on the reported width; 0.883 [0.846, 0.920] on the actual
  spread.
- **The gap survives, slightly smaller: about 4% instead of 5%.** Gold features help only the
  in-run designs a little. The step-0 designs do not change, because the step-0 prediction is
  as good without gold features.
- **Agent by agent it is less clear.** On the actual spread it is cheaper for only 23 of 37
  agents, which a sign test cannot tell from chance.

## 5. Temporal split

- **Question.** Leave-one-agent-out trains on agents submitted after the scored one. On the
  temporal split everything about an agent comes from earlier agents. Does the gap survive?
- **What we did.**
  - The predictor is `predictions_gold_temporal.pkl`: gold LightGBM trained on agents
    submitted strictly earlier. That covers the 31 agents with at least 5 earlier agents, as
    in `coverage/README.md`.
  - `cost_aware.py --split temporal` trains each agent's remaining-cost model, task solve
    rate and task cost on earlier agents only (6 to 26 of them). The six earliest agents have no
    temporal predictions; the cost model still learns from them, since it needs no prediction.
  - `baselines.py --split temporal` tunes each agent's κ (or q) on the earlier agents among the
    31 only. An agent with fewer than 5 of them is left out, which leaves 25 agents, from Aug 22,
    2025 on. The six left out are qwen2.5-coder-32b (no earlier scored agent) and the five
    agents of Aug 7, 2025 (one).
- **Result** (compute for the reported width / actual spread; PPI++ with its mean coverage):

  | Method | Leave one agent out, same 25 agents | Temporal, κ from earlier agents |
  | --- | --- | --- |
  | in-run, stratified | 42.0% / 40.7% | 49.4% / 47.2% |
  | in-run | 42.8% / 42.7% | 53.9% / 56.0% |
  | stratified active PPI | 44.3% / 42.9% | 49.6% / 48.2% |
  | active PPI | 45.4% / 45.3% | 56.2% / 58.5% |
  | PPI | 48.0% / 48.4% | 58.9% / 60.8% |
  | PPI++ | 42.5% / 46.0% (92.9%) | 47.1% / 52.2% (92.5%) |
  | stratified PPI++ | 47.9% / 44.8% | 52.2% / 51.0% |

  | Run | vs stratified active PPI, reported | vs PPI++, reported | vs stratified active PPI, actual | vs stratified PPI++, actual |
  | --- | --- | --- | --- | --- |
  | Leave one agent out, same 25 agents | 0.948 [0.919, 0.977]; 19/25 | 0.988 [0.959, 1.017]; 13/25 | 0.950 [0.922, 0.978]; 19/25 | 0.909 [0.880, 0.938]; 22/25 |
  | Temporal, κ from all other agents, same 25 | 0.989 [0.966, 1.012]; 13/25 | 1.042 [1.008, 1.079]; 8/25 | 0.960 [0.933, 0.986]; 15/25 | 0.907 [0.872, 0.945]; 19/25 |
  | **Temporal, κ from earlier agents** | **0.997 [0.968, 1.028]; 13/25** | 1.051 [1.007, 1.099]; 11/25 | 0.980 [0.949, 1.011]; 13/25 | 0.926 [0.884, 0.971]; 19/25 |
  | Temporal, κ from all other agents, all 31 | 0.982 [0.954, 1.009]; 18/31 | 1.016 [0.965, 1.070]; 13/31 | 0.952 [0.924, 0.978]; 20/31 | 0.886 [0.842, 0.930]; 24/31 |

- **The gap does not survive the temporal split.** On the same 25 agents it falls from 5.2% to
  0.3%, and the interval includes 1. On the actual spread it is 2.0%, also not significant.
- **Most of the loss comes from the predictor and cost model, not from tuning on fewer
  agents.** With κ tuned on all other agents, the same 25 agents give 0.989 (actual 0.960).
- **Why, most likely.** Two things change on the temporal split:
  - The predictor is worse and more miscalibrated for newer agents. On these 25 agents the
    step-0 Brier score is 0.126 instead of 0.103, and the mean step-0 prediction is 0.127 below
    the true rate instead of 0.064. Stratifying removes an agent's mean miscalibration, and
    that helps the step-0 design more: 56.2% → 49.6% (12%) against 53.9% → 49.4% (8%) for
    in-run stopping.
  - The learned remaining cost helps less: 0.973x tracking, against 0.950x for the same 25 agents
    under leave-one-agent-out (`cost_aware_temporal.csv`, `cost_aware.csv`).
- **Unstratified, stopping inside a run still helps.** In-run against active PPI is 0.957
  [0.926, 0.990] on the temporal split (0.933 on leave-one-agent-out).
- **PPI++ is cheapest on the reported width here (47.1%), but covers 92.5%.** On the actual
  spread it needs 52.2%, and stratified in-run stopping is 0.926x the better variant.

## 6. Tuning κ on the actual spread

- **Question.** The protocol picks κ by the reported width, which rewards a too-narrow interval
  (Section 2). Does picking κ by the actual spread change the picture?
- **What we did.** The same tuning grids, with κ picked by `relative_compute_actual`
  (`--tune-on actual`; final runs only). Ratios on the actual spread:

  | Run | vs stratified active PPI | vs better PPI++ variant |
  | --- | --- | --- |
  | Gold, seed 0 | 0.944 [0.911, 0.973]; 26/37 | 0.924 [0.877, 0.970]; 29/37 |
  | Gold, seed 1 | 0.931 [0.902, 0.958]; 30/37 | 0.887 [0.856, 0.916]; 34/37 |
  | Gold, seed 2 | 0.943 [0.914, 0.970]; 28/37 | 0.891 [0.848, 0.936]; 33/37 |
  | Gold, 3-seed average | 0.929 [0.898, 0.957]; 30/37 | 0.899 [0.861, 0.935]; 31/37 |
  | No gold features | 0.940 [0.916, 0.963]; 30/37 | 0.920 [0.884, 0.964]; 34/37 |
  | Temporal, κ from earlier agents | 0.971 [0.930, 1.016]; 18/25 | 0.957 [0.911, 1.007]; 18/25 |

- **Nothing changes in kind.** On gold features, seed 0, the two stratified designs pick the same
  κ for every agent. Stratified PPI++ moves to q = 5%, which narrows our lead over it to 0.924.
- **Without gold features the gap grows to 0.940,** but partly for the wrong reason: stratified
  active PPI's new κ is worse on new replicates (45.5% → 47.0% actual). The actual spread from
  300 tuning replicates is a noisier target than the reported width.
- **The temporal split stays inconclusive** (0.971 [0.930, 1.016]).

## 7. Budget curves

`budget_curves.py` plots every setting of each method's tuning grid: compute and coverage
against the share of full-run tokens spent, averaged over the scored agents. Open rings mark
the held-out choices. The plotted numbers are in `baselines_<run>_budget.csv`.

![Gold features, leave one agent out](baselines_v2_budget.png)
![No gold features, leave one agent out](baselines_process_budget.png)
![Gold features, temporal split](baselines_temporal_budget.png)

- **Gold, leave one agent out.** On the actual spread, stratified in-run stopping is the lowest
  curve at almost every budget up to 40% of tokens; only at the 5% floor do its settings
  scatter around stratified PPI++'s. At each method's best setting: 43.4% (in-run,
  stratified), 44.9% (stratified active PPI), 47.4% (stratified PPI++), 49.5% (PPI++).
- **Both PPI++ variants trade coverage for width.** PPI++'s reported compute keeps falling down
  to the 5% floor (45.7%), while its coverage falls to 92.6%. It covers about 95% only from a
  quarter of the tokens on, where it needs 58% or more. Stratified PPI++ also covers 92.6% at
  the floor. Every method without a fitted λ covers at least 93.1% at every setting.
- **Without gold features** the curves barely move.
- **On the temporal split** the two stratified designs overlap on the reported width. On the
  actual spread, stratified in-run stopping is 1 to 3 points lower up to about 20% of the
  tokens, and higher from 30% on. At their best settings: 45.2% against 46.2%.

## Caveats

- The bootstrap intervals are over agents. They include each agent's Monte Carlo noise, but not
  training noise (Section 3 measures it) or tuning noise.
- The actual compute comes from 1,000 replicates per agent: about ±4.5% per agent and ±0.7% for
  a geometric mean over 37 agents.
- PPI, PPI++ and stratified PPI++ are held at q ≥ 5%, the reach floor of the other methods. On
  the reported width PPI++ would pick even less, with worse coverage.
- The PPI++ variants are the literature versions: not cost-aware, with normal intervals from a
  plug-in variance. A cost-aware PPI++ (active sampling plus a fitted λ) was not tried.
  Stratified active PPI is the closest thing here.
- The temporal split scores only the 25 agents with at least 5 earlier agents to tune on. For
  its six earliest scored agents, the error model falls back to f (1 − f); the comparison does
  not use it.
- The gold-free and temporal cost models ran with 4 LightGBM threads instead of 12. That can
  change the trees slightly; there is no older run of these to match.
- All of this is on SWE-bench Verified. It was not repeated on SWE-rebench.

## What this means for the paper

These are decisions for the authors:

1. "Stopping inside a run saves a further 5%" holds on leave-one-agent-out, at every training
   seed and, at about 4%, without gold features. On the temporal split it is 0 to 4%, and no
   interval excludes 1. The text should say which split the 5% comes from and report the
   temporal result.
2. PPI++ belongs in the baselines figure, with its coverage. On the reported width it matches
   stratified in-run stopping (45.8% against 45.3%), but only with intervals that cover 92.8%.
   At equal actual precision it needs 9 to 14% more. PPI++ also has the best worst case (0.80x).
3. Consider reporting compute from the actual spread next to the reported width, as the
   literature appendix already does. It is the like-for-like measure when intervals differ in
   honesty.

## Reproduce

From the repository root, with `.venv` active. Each comparison takes about 5 minutes with 4
workers on an idle machine (10 to 14 minutes on a busy one); each `--tuning` rerun takes 1 to 2.

```bash
# inputs: the gold seed variants already exist (data/predictor/cost_aware_{seed1_,seed2_,ens3_}inputs.pkl)
python predictor/cost_aware.py --predictions data/predictor/predictions_process_loao.pkl \
    --cost-features process --name cost_aware_process --threads 4
python predictor/cost_aware.py --predictions data/predictor/predictions_gold_temporal.pkl \
    --split temporal --name cost_aware_temporal --threads 4

# the comparison, one run per input set
python predictor/baselines.py --name baselines_v2 --workers 4
for s in seed1 seed2 ens3 process; do
  python predictor/baselines.py --inputs data/predictor/cost_aware_${s}_inputs.pkl \
      --name baselines_${s} --workers 4
done
python predictor/baselines.py --inputs data/predictor/cost_aware_temporal_inputs.pkl \
    --split temporal --name baselines_temporal --workers 4
python predictor/baselines.py --inputs data/predictor/cost_aware_temporal_inputs.pkl \
    --tuning predictor/results/baselines_temporal_tuning.csv --name baselines_temporal_alltune --workers 4

# kappa picked by the actual spread (Section 6); add --split temporal for the temporal run
python predictor/baselines.py --inputs data/predictor/cost_aware_inputs.pkl \
    --tuning predictor/results/baselines_v2_tuning.csv --tune-on actual \
    --name baselines_v2_tuneactual --workers 4

# tables and figures
python predictor/baselines.py --name baselines_v2 --summarize
python predictor/baselines.py --name baselines_v2 --pool baselines_seed1 baselines_seed2 --summarize
python predictor/baselines.py --name baselines_v2 --agents-of baselines_temporal --summarize
python predictor/budget_curves.py
```

Results: `baselines_<run>.csv` (one row per agent and method at its held-out κ),
`baselines_<run>_tuning.csv` (every κ), `baselines_<run>_tuneactual.csv`,
`baselines_<run>_budget.{png,csv}`, and the cost models' policy tables
`cost_aware_process.csv` and `cost_aware_temporal.csv`, all in `predictor/results/`.
