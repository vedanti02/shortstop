# A worst-case guarantee: calibrating the predictor to the agent, without bias

Step 6 of the predictor slice (Dec 12). Code: [`../worst_case.py`](../worst_case.py). Tests:
`tests/test_worst_case.py`. Numbers: the `worst_case*.csv` files next to this note.

## The question

On the 37 held-out SWE-bench Verified agents, the stratified in-run design (`baselines.py`'s
"in-run, stratified", the runtime's `balanced` design) needs 45.3% of full-run compute on average.
Its most expensive agent costs 1.40× full runs, and the unstratified design's costs 3.09×. In both
cases it is qwen2.5-coder-32b, which solves 9% of the tasks. PPI++ never costs much more than full
runs (0.97× at worst), because its fitted weight shrinks a predictor that misjudges the agent.

Can a variant keep the worst agent at about 1× or less, with the average near 45%, the estimate
unbiased and coverage near 95%?

## In short

- **Yes.** The fix is to calibrate the predictor to the agent with one logit shift, learned from
  the agent's own finished runs in a way that keeps every estimate exactly unbiased.
- **The simplest version changes only the estimate, after the batch.** Runs stop exactly as they
  do now. Afterwards, each stratum's runs are re-scored with the predictor shifted by the
  agent's strength, fitted on the *other* strata's finished runs. On Verified this brings:

  | | Baseline | Cross-fitted shift | + scaled model floor |
  | --- | --- | --- | --- |
  | Compute, reported (actual) | 45.3% (43.4%) | **43.4%** (42.1%) | 48.4% (43.5%) |
  | Worst agent | 1.40× | **0.65×** | 0.65× |
  | Agents above full runs | 1 | **0** | 0 |
  | Coverage (worst agent) | 95.2% (93.7%) | 94.5% (91.4%) | **95.9% (94.5%)** |

  The worst agent costs less than half of what it did. Weak agents (under 45% solved) cost 26%
  less, and the typical agent about the same (19 of 37 agents get cheaper).
- **Calibration costs a little coverage, and here is why.** A calibrated predictor is confident,
  so runs it is sure about stop at the 5% floor. The variance then sits in the few runs with the
  rarer outcome: successes of a weak agent, failures of a strong one. When fewer of them finish
  than usual, both the estimate and its interval come out too small. A perfect shift shows the
  same effect, at 88.6% coverage for the weakest agent. The online calibration's dip (C2, 90–93%)
  is mainly this effect: in C2's own runs a fixed oracle shift dips too (88% for that agent),
  and learning adds about a point on average.
- **A model floor fixes the coverage.** Each stratum's variance estimate is kept at least at what
  the calibrated predictions imply, scaled by how over-cautious the predictor proved on the other
  agents. Coverage is then 95.9%, and no agent is under 94.5%. The interval is wider: it needs
  48.4% for the same width, although the estimate's actual spread is 43.5%.
- **Learning the shift between balanced phases works as well** (44.5%, worst 0.64×, coverage
  94.0%). It needs the batch to run in phases, so the cross-fitted version is simpler.
- **What does not work:**
  - a higher floor: 49–57% on average, and the worst agent still costs 1.5–1.6×;
  - PPI++'s weight λ·f: 58.3%. It can only scale predictions down. That helps weak agents (11%
    cheaper), but the κ that suits it (0.25) makes the others 33–42% more expensive;
  - a safe first phase (subsampling): 49.5%;
  - a stronger prior, warm-up tasks or a per-run variance for C2: they do not lift its coverage
    above 94%, and the stronger prior brings the worst agent back above full runs (1.16×).
- **SWE-rebench agrees on 35 of its 36 configurations.** The worst of them goes from 1.16× to
  0.73×. The 36th solves 0.7% of its tasks. Cross-fitting cuts its cost from 14.3× to
  1.15×, but no cheap design gives it a reliable interval; even full runs' own covers 91%.

## Why the worst agent costs more than full runs

The predictor learned from the other 36 agents, so it guesses about the same for every agent:
its mean step-0 prediction is 0.60 to 0.63 for all 37. For qwen2.5-coder-32b, which solves 9% of
the tasks, the mean is 0.63:
- its squared error at step 0 is 0.445, 5.4 times the variance of the outcome itself (0.082), so
  for this agent the predictor is far worse than a constant;
- its uncertainty f (1 − f) sends the reach probabilities to tasks the agent cannot solve.

`--diagnose` computes the compute exactly, with no simulation (independent draws, κ = 0.37):

| | As trained | Oracle shift | Oracle shift, in the estimate only | Oracle shift and slope |
| --- | --- | --- | --- | --- |
| Verified, average of 37 | 49.0% | 41.8% | 42.7% | 41.8% |
| Verified, worst agent | 3.07× | 0.59× | 0.65× | 0.59× |
| SWE-rebench, average of 36 | 53.3% | 42.8% | 44.1% | 42.7% |
| SWE-rebench, worst agent | 41.1× | 0.92× | 1.00× | 1.01× |

- **One number per agent is enough.** The best-fitting slope is 1 for 36 of 37 Verified agents
  (0.96 for gpt-oss-120b). The predictor ranks every agent's tasks well; only the agent's
  strength is wrong. A logit shift fixes the worst case and also helps the average.
- **The shift matters in the estimate more than in the stopping decisions.** Suppose runs still
  stop as the trained predictor says, and only the estimate uses the shift. Most of the gain
  remains: 42.7% instead of 41.8%. This is what makes the cross-fitted variant possible.

## What was tried

Every variant uses the same held-out gold LightGBM predictions and learned remaining cost
(`data/predictor/cost_aware_inputs.pkl`). The policy is P = κ √(g (1 − g) / r), as a running
minimum with floor 0.05 unless stated. Here g is the prediction the stopping decisions use.

| Variant | What it does |
| --- | --- |
| in-run, stratified | The baseline: `baselines.py`'s design, with equal-chance strata of 50 and the proven interval. Reproduced draw for draw. |
| in-run, stratified, floor 0.1 / 0.2 | The same with a higher reach floor (candidate c). |
| in-run | Independent draws (`baselines.py`'s "in-run"), for reference. |
| sequential, shift | The existing online calibration (candidate b, C2) with the cost-aware policy: independent draws, with the shift refitted after every 10 tasks. Fixes tried: a stronger prior, a 50-task warm-up, a per-run (design) variance, and the model floor. |
| phased, shift | Tasks run in random order, in phases of 50, 50, 100 and the rest. Each phase is its own balanced batch, whose predictor is shifted by the agent's strength fitted on the runs finished in earlier phases. The first phase uses the predictor as trained. Also: phases of 100/100/300, a slope, λ·f, a safe first phase, and a floor of 0.1. |
| **in-run, stratified, cross-fitted shift** | The baseline batch, unchanged. Afterwards each stratum's runs are re-scored with the predictor shifted by the agent's strength, fitted on the other strata's finished runs (10 folds: one stratum each). Also tried with a slope, and with independent draws. |
| oracle shift, stratified | The baseline with the shift fitted on the agent's own outcomes on all its tasks. This is a bound, not a method. |

**How the strength is learned.** Every finished run is weighted by one over its chance of
finishing, because the runs that finish are not a random sample: uncertain runs continue more
often. The weights are scaled to sum to the number of finished runs. The shift is the maximum a
posteriori Rasch ability: a logistic fit of the outcomes on the step-0 logits, with a N(0, 2²)
prior, as in `online_calibration.py`. Three calibrations were compared (candidate a):
- *shift*: g = expit(logit f + a);
- *shift + slope*: a slope b ∈ [0, 1] on the logit, turning around logit 0.6 with a N(1, 0.25²)
  prior. This is power tuning in logit form: b = 0 makes the prediction a constant, and the policy
  then decides from the remaining cost alone;
- *scale*: g = λ f with λ ∈ [0, 1], PPI++'s weight, fitted by weighted least squares.

**Intervals.** Every variant gets its own interval, and some get two or three:
- *proven*: `balanced.proven_variance`, summed over phases;
- *naive*: mean ± 1.96 sd/√n, for independent draws;
- *design*: θ(1 − θ)/n plus each run's own unbiased estimate of its stopping variance;
- *+ model floor*: each stratum's variance estimate is at least c Σ (1/P₁ − 1) g₀ (1 − g₀). That is
  the step-0 variance the calibrated predictions imply, and it is known for every run, whether or
  not its rare outcome was seen. With c = 1 the predictor's caution counts in full. The *scaled*
  floor uses the median, over the other agents, of how cautious the calibrated predictor is where
  it is confident: Σ (Y − g₀)² / Σ g₀ (1 − g₀) over runs with g₀ outside [0.2, 0.8]. That is
  c = 0.61, the same for every held-out agent to ±0.004. Like κ, c is fixed before the batch.

**Protocol** (`baselines.py`'s, unchanged).
- Each replicate resamples the agent's tasks with replacement, and they run in that order.
- κ is tuned for each variant and interval on the other 36 agents. It minimizes the geometric
  mean of the reported compute, with 300 replicates per κ and seeds [agent, κ index, 0], over
  κ = 0.16, 0.25, 0.37, 0.57 and 0.87.
- The final run uses 1,000 replicates with seed [agent, 1], so every variant sees the same
  resampled tasks as `baselines.py`. The baseline and the unstratified design reproduce
  `baselines.csv` exactly.
- Compute is given for the reported width, with the actual spread of the estimates over replicates
  in brackets.

## Results on SWE-bench Verified

**Every variant** (37 held-out agents; geometric mean; worst agent; coverage of the 95% interval;
tokens as a share of full runs, median over agents):

| Variant | Compute | Worst agent | Over 1× | Coverage (worst) | Under 93% | Tokens |
| --- | --- | --- | --- | --- | --- | --- |
| in-run, stratified (the baseline) | 45.3% (43.4%) | 1.40× (1.23×) | 1 | 95.2% (93.7%) | 0 | 8.3% |
| &nbsp;&nbsp;+ scaled model floor | 50.1% (44.8%) | 1.22× (1.05×) | 1 | 96.3% (94.8%) | 0 | 11.9% |
| in-run (independent draws) | 47.7% (48.0%) | 3.09× (3.22×) | 2 | 94.9% (92.9%) | 1 | 8.3% |
| in-run, stratified, floor 0.1 | 49.4% (47.6%) | 1.51× (1.30×) | 1 | 95.2% (93.4%) | 0 | 13.3% |
| in-run, stratified, floor 0.2 | 56.8% (55.1%) | 1.58× (1.23×) | 1 | 95.0% (93.3%) | 0 | 20.0% |
| sequential, shift | 43.6% (45.8%) | 0.72× (0.74×) | 0 | 92.5% (90.3%) | 20 | 8.2% |
| &nbsp;&nbsp;design variance | 43.5% (45.8%) | 0.72× (0.74×) | 0 | 92.6% (90.3%) | 18 | 8.2% |
| &nbsp;&nbsp;design variance + scaled model floor | 44.0% (45.8%) | 0.72× (0.74×) | 0 | 93.0% (90.9%) | 15 | 8.2% |
| &nbsp;&nbsp;prior sd 0.5 | 43.6% (45.2%) | 1.16× (1.11×) | 1 | 93.9% (91.5%) | 6 | 8.3% |
| &nbsp;&nbsp;warm-up 50 tasks | 43.6% (46.1%) | 0.85× (0.96×) | 0 | 92.6% (90.1%) | 24 | 8.2% |
| phased, shift | 44.5% (42.9%) | 0.64× (0.60×) | 0 | 94.0% (92.2%) | 2 | 8.0% |
| &nbsp;&nbsp;+ scaled model floor | 48.6% (43.3%) | 0.64× (0.64×) | 0 | 95.6% (93.6%) | 0 | 11.4% |
| &nbsp;&nbsp;+ model floor (c = 1) | 53.1% (45.9%) | 0.66× (0.63×) | 0 | 96.0% (94.1%) | 0 | 17.1% |
| phased, shift, phases 100/100/300 | 44.5% (42.9%) | 0.69× (0.67×) | 0 | 94.0% (92.5%) | 3 | 8.1% |
| phased, shift+slope | 44.6% (42.8%) | 0.64× (0.61×) | 0 | 94.1% (92.7%) | 2 | 8.1% |
| phased, scale (lambda f) | 58.3% (52.2%) | 0.70× (0.64×) | 0 | 94.1% (91.9%) | 2 | 6.2% |
| phased, shift, safe first phase | 49.5% (47.2%) | 0.65× (0.65×) | 0 | 93.8% (90.4%) | 5 | 8.3% |
| phased, shift, floor 0.1 | 48.0% (46.0%) | 0.67× (0.65×) | 0 | 94.7% (93.3%) | 0 | 13.4% |
| **in-run, stratified, cross-fitted shift** | 43.4% (42.1%) | 0.65× (0.58×) | 0 | 94.5% (91.4%) | 2 | 8.3% |
| &nbsp;&nbsp;**+ scaled model floor** | 48.4% (43.5%) | 0.65× (0.59×) | 0 | 95.9% (94.5%) | 0 | 11.9% |
| in-run, stratified, cross-fitted shift+slope | 43.5% (42.2%) | 0.64× (0.58×) | 0 | 94.5% (91.3%) | 2 | 8.3% |
| in-run, cross-fitted shift | 42.4% (43.1%) | 0.65× (0.69×) | 0 | 93.4% (90.2%) | 10 | 8.3% |
| &nbsp;&nbsp;design variance + scaled model floor | 42.8% (43.1%) | 0.65× (0.69×) | 0 | 93.8% (90.4%) | 7 | 8.3% |
| oracle shift, stratified | 41.9% (40.7%) | 0.58× (0.55×) | 0 | 94.4% (88.6%) | 5 | 8.3% |
| &nbsp;&nbsp;+ scaled model floor | 46.9% (41.7%) | 0.61× (0.59×) | 0 | 96.0% (93.5%) | 0 | 11.6% |

The estimate is unbiased everywhere: the largest |bias| is 0.006, and the largest bias divided by
its Monte Carlo standard error is 3.0 over all 1,147 agent-and-method rows, which is what chance
gives for that many.

**The five most expensive agents under the baseline** (reported compute, actual in brackets, and
coverage):

| Agent (resolved) | Baseline | In-run | Floor 0.2 | Sequential (C2) | Phased | Cross-fitted | Cross-fitted + floor | Oracle |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| qwen2-5-coder-32b-instruct (9%) | 1.40× (1.23×), 95.8% | 3.09× (3.22×), 93.8% | 1.58× (1.23×), 97.1% | 0.72× (0.74×), 91.6% | 0.61× (0.57×), 94.3% | 0.51× (0.56×), 91.4% | 0.53× (0.47×), 94.8% | 0.44× (0.45×), 88.6% |
| gpt-oss-120b (26%) | 0.81× (0.71×), 95.2% | 1.24× (1.24×), 94.2% | 0.83× (0.79×), 95.5% | 0.63× (0.63×), 93.9% | 0.64× (0.60×), 94.4% | 0.65× (0.58×), 95.1% | 0.65× (0.58×), 96.0% | 0.56× (0.53×), 93.8% |
| gpt-5-mini (56%) | 0.60× (0.56×), 94.6% | 0.58× (0.57×), 92.9% | 0.63× (0.63×), 94.9% | 0.60× (0.61×), 94.6% | 0.59× (0.59×), 93.7% | 0.59× (0.56×), 94.6% | 0.63× (0.59×), 94.5% | 0.56× (0.55×), 95.5% |
| o4-mini-2025-04-16 (45%) | 0.59× (0.56×), 95.1% | 0.65× (0.66×), 94.0% | 0.66× (0.68×), 95.0% | 0.56× (0.63×), 92.7% | 0.56× (0.53×), 95.0% | 0.56× (0.52×), 95.1% | 0.58× (0.57×), 95.0% | 0.53× (0.52×), 95.3% |
| deepseek-v3.2-reasoner (60%) | 0.55× (0.54×), 93.9% | 0.53× (0.51×), 95.1% | 0.63× (0.60×), 95.7% | 0.58× (0.59×), 92.9% | 0.57× (0.60×), 92.3% | 0.55× (0.54×), 93.9% | 0.58× (0.56×), 95.1% | 0.56× (0.53×), 94.3% |

The weakest agent goes from 1.40× to 0.51× when cross-fitted (0.53× with the floor). No agent
costs more than full runs under the phased or cross-fitted variants. The one calibrated variant
with an agent above full runs is C2 with a strong prior (1.16×).

**Coverage by agent strength** (coverage, then the share missed below / above, in %):

| Variant | weak (< 45%) | middle | strong (> 70%) |
| --- | --- | --- | --- |
| Baseline | 95.9% (1.6 / 2.4) | 94.9% (1.6 / 3.5) | 95.3% (2.3 / 2.4) |
| Oracle shift | 93.7% (5.0 / 1.3) | 94.6% (1.7 / 3.7) | 94.3% (0.8 / 4.9) |
| Sequential (C2) | 93.2% (4.2 / 2.6) | 92.9% (2.5 / 4.7) | 91.7% (2.4 / 5.9) |
| Phased | 94.4% (3.7 / 1.9) | 94.1% (2.0 / 3.9) | 93.7% (1.8 / 4.6) |
| Cross-fitted | 94.8% (3.0 / 2.2) | 94.6% (1.7 / 3.7) | 94.3% (1.8 / 3.9) |
| Cross-fitted + floor | 95.2% (2.5 / 2.3) | 95.8% (1.7 / 2.5) | 96.4% (1.4 / 2.3) |

The baseline misses about evenly on both sides. Under any calibration, weak agents miss below and
strong agents miss above: their rare outcome went unseen. The scaled floor restores the balance.

## Why calibration costs coverage, and what it means for C2

`--mechanism` runs one balanced batch 2,000 times, with the predictor as trained and with the
oracle shift. It sorts the replicates by how many runs with the agent's rarer outcome finished:

| Agent | Predictor | Rare outcome finished | Share of replicates | Coverage | Missed below / above |
| --- | --- | --- | --- | --- | --- |
| qwen2.5-coder-32b (9%) | as trained | 0–2 / 3–5 / 6–9 / 10+ | 6% / 39% / 49% / 7% | 89% / 98% / 98% / 89% | balanced |
| qwen2.5-coder-32b (9%) | oracle shift | 0–2 / 3–5 / 6–9 / 10+ | 1% / 20% / 58% / 20% | **19% / 52%** / 97% / 99% | almost all below |
| claude-4-5-opus-high (77%) | as trained | 3–5 / 6–9 / 10+ | 8% / 59% / 33% | 87% / 99% / 92% | balanced |
| claude-4-5-opus-high (77%) | oracle shift | 3–5 / 6–9 / 10+ | 5% / 44% / 51% | **57%** / 94% / 98% | almost all above |

- **The trained predictor spreads the variance.** For the weak agent it is wrong about every
  failure, so many runs carry a bit of the error. Coverage hardly depends on how many successes
  finished.
- **The calibrated predictor concentrates it.** It is right about the failures, so their runs
  stop early and say little. The variance sits in the 7 or so successes that finish. When only
  0–5 of them do (a fifth of the replicates), the estimate is low *and* so is the interval's
  width, because both come from the same few runs: coverage is 19–52%.
- **What this means for C2.** Its dip (90–93%) is this effect plus independent draws. Fixes that
  slow the learning help only by keeping the predictor less sure:
  - prior sd 0.5: 93.9%, but the weak agent costs 1.16× again;
  - warm-up: 92.6%, no help.

  A per-run variance estimate cannot help either (92.6%), because it, too, waits for the rare
  outcome to be seen. Two things work:
  - balanced phases (94.0%) or strata (cross-fitted, 94.5%), which take each stratum's average
    error out of the variance;
  - a floor from the model (95.6–95.9%), which does not wait for the rare outcome.

## Stress test: SWE-rebench

The same protocol on SWE-rebench's 36 configurations (`--testbed rebench`), with 220 to 550 tasks
each. κ and the floor's scale (c = 0.64) are tuned on the other configurations. One
configuration, deepseek-v32-tools-no-demo, solves 4 of its 546 tasks (0.7%), so it is shown
apart.

| Variant | Other 35: compute | Other 35: worst | Other 35: coverage (worst) | The 0.7% configuration: compute | Its coverage |
| --- | --- | --- | --- | --- | --- |
| in-run, stratified (the baseline) | 44.9% (42.5%) | 1.16× | 95.4% (94.3%) | 18.7× (14.3×) | 96.6% |
| in-run (independent draws) | 46.0% (46.2%) | 1.41× | 95.0% (93.4%) | 39.7× (41.9×) | 93.9% |
| in-run, stratified, floor 0.2 | 57.1% (55.1%) | 1.12× | 95.2% (93.2%) | 14.8× (10.4×) | 98.1% |
| sequential, shift (C2) | 43.7% (43.9%) | 0.72× | 93.7% (91.2%) | 2.08× (2.36×) | 95.7% |
| phased, shift | 44.9% (43.4%) | 0.74× | 94.4% (93.1%) | 2.83× (2.58×) | 97.0% |
| phased, shift, safe first phase | 51.0% (48.8%) | 0.74× | 94.3% (92.1%) | 1.25× (1.61×) | 93.6% |
| **in-run, stratified, cross-fitted shift** | 43.8% (42.0%) | 0.73× | 94.9% (92.5%) | 0.93× (1.15×) | 83.4% |
| &nbsp;&nbsp;**+ scaled model floor** | 48.3% (43.8%) | 0.72× | 95.8% (94.1%) | 2.03× (1.13×) | 99.8% |
| in-run, stratified, cross-fitted shift+slope | 44.0% (42.1%) | 0.72× | 94.9% (92.1%) | 0.83× (1.09×) | 78.4% |
| oracle shift, stratified (bound) | 42.0% (40.4%) | 0.66× | 95.3% (92.5%) | 0.27× (0.89×) | 21.0% |

All 36 configurations together, as in the Verified table, are in `worst_case_rebench_summary.csv`.
The estimate is unbiased there too: the largest |bias| / SE is 3.0 over 720 rows.

- **On the other 35 configurations the result holds.** The cross-fitted shift needs 43.8%,
  against 44.9% for the baseline. The most expensive configuration, gemma-4-31B (17% solved),
  goes from 1.16× to 0.73×. With the floor, coverage is 95.8%, and no configuration is below
  94.1%.
- **The 0.7% configuration is beyond any cheap design.** With 4 successes, even the full runs'
  own interval covers only 91.2% under this protocol.
  - Cross-fitting cuts its cost from 14.3× to 1.15× of full runs at the actual spread, but its
    plain interval covers 83%.
  - With the floor it covers 99.8%, at 2.03× for the reported width.
  - A perfect shift makes its interval collapse to 21% coverage. Its few successes carry all the
    variance, and most replicates see none of them.

  An agent like this is easy to spot after the batch, because almost none of its finished runs
  succeed. For it, full runs or plain subsampling are the honest choice.
- **The slope adds little here too** (44.0% against 43.8%), although 6 of the 36 configurations
  have a best-fitting slope below 1.

## Recommendation

1. **Adopt the cross-fitted shift on the existing balanced design.** It changes only how
   `result()` scores the batch, not how runs stop.
   - It is exactly unbiased.
   - On Verified it lowers the average from 45.3% to 43.4% and the worst agent from 1.40× to
     0.65×. At the actual spread it needs 42.1%, against 51.5% for PPI++ and 49.7% for
     stratified PPI++ (`coverage/README.md`, 10% of tasks). Its worst agent is 0.58×, against
     their 0.97× and 0.84×.
   - It needs no earlier run of the agent: the batch calibrates itself.
2. **A decision to make: report the interval with or without the scaled model floor.**
   - *Without*: the narrowest interval (43.4%). Coverage is 94.5% on average, but two agents at
     the extremes are at 91–92%: the 9% agent and kimi-k2-5-high, which solves 71%.
   - *With*: 95.9% coverage and none below 94.5%. The interval is wider (48.4% for the reported
     width), although the estimate itself is as precise (43.5% at the actual spread).

   For a paper claim of 95% coverage, use the floor. For screening agents, the plain interval is
   fine.
3. **Phased learning is not needed.** It lets the stopping decisions use the calibration, but here
   that gains nothing over the cross-fitted estimate (44.5% against 43.4%), and the batch would
   have to run in phases.
4. **Drop** the higher floor, λ·f and the safe first phase. Their effect is shown above.

## Why the estimate stays unbiased, and why the interval holds

**Every estimate is exactly unbiased.** Lemma 1 of `coverage/THEORY.md` needs two things for a
run:
- its predictions are fixed before each step, given the run;
- it reaches step k exactly when its lottery number U is below P_k, with U uniform and
  independent of the run and of its predictions.

Each design here learns only from information that does not depend on a run's own U:
- *Phased.* The task order is drawn before the batch, and phase p's shift is fitted on the
  earlier phases only. Given those, phase p is an ordinary balanced batch (THEORY_BALANCED.md,
  Section 1). Its strata use its own step-0 predictions under a shift that is already fixed. Each
  run's later reach probabilities use only its own steps, and its lottery numbers are fresh.
- *Cross-fitted.* The batch runs with the trained predictor, as now. A stratum's shift is fitted
  on the other strata's runs, and each stratum's lottery numbers are dealt independently of the
  others' (the design assumptions of THEORY_BALANCED.md). Each run keeps its stop step and the
  reach probabilities it was stopped with; only its predictions change.
- *Sequential.* Theorem 2b of THEORY.md: the shift for task i depends on the tasks before it.

So E[Ŷ_j] = Y_j for every task, however good or bad the shift is. The prior, the weights and the
fitting method only change the variance. The tests check this by simulation with learning
switched on, including for the cross-fitted estimate.

**The interval.**
- *Phased.* Each phase's error has mean zero given the earlier phases. The phases' errors are
  therefore martingale differences, and their variances add. Proposition B3, applied to each
  phase given the earlier ones, says the phase's proven variance estimate is at least its true
  variance in expectation, for any runs. So

  V = θ(1 − θ)/n + (1/n²) Σ over phases and their strata of V_g, with t on Σ (m_g − 1) degrees
  of freedom,

  is conservative in expectation, as for one batch. As the tasks grow, with each phase keeping
  its share, every phase gets more and more strata and the learned shift settles. A martingale
  central limit theorem then joins the phases, and coverage is at least 95% − o(1), as in
  Theorem B4.
- *Cross-fitted.* Given the other strata, each stratum is a proven design with a fixed
  predictor, so Proposition B3 holds stratum by stratum. What the interval ignores is the
  covariance created by the shared shift. It is second order: one stratum moves another's shift
  by about 1/H of its effect, with H strata. As H grows, the fitted shifts converge, the estimate
  behaves like one with a fixed shift, and Theorem B4 applies. Coverage is asymptotic, as for
  PPI++'s fitted weight.
- *Model floor.* It only replaces a stratum's variance estimate by something larger. It keeps
  both guarantees and never changes the score.

**Not proven.** Coverage at 500 tasks is simulated, and the worst case is an empirical finding.

## Caveats

- **Simulation, not live runs.** The numbers replay the 37 agents' recorded runs. The live
  harness would need the integration below.
- **The worst case is empirical.** It is not a theorem. An agent whose tasks the predictor ranks
  badly would need the slope too; the slope is in `shift+slope`, and on Verified it changes
  nothing (36 of 37 agents have slope 1).
- **The model floor is a heuristic.** It only widens the interval, so it keeps the asymptotic
  guarantee. Its scale c = 0.61 is computed from the other agents' outcomes, so it is pre-batch
  information. But the idea of scaling it came from prototype coverage on a few of these agents:
  mild tuning on this benchmark.
- **The cross-fitted interval ignores the strata's shared shift.** This is the second-order effect
  above. The simulated coverage includes it.
- **κ at the edge.** Some secondary variants picked κ at an end of the grid (0.16 or 0.87):
  - the c = 1 floor;
  - phases with floor 0.1 plus the scaled floor;
  - on SWE-rebench, floor 0.2 for 8 of 36 configurations.

  Their compute may be overstated slightly. Every recommended variant picked an interior κ.
- **Small batches.** With 100 tasks there are only 2 strata, so each stratum's shift comes from
  about 10 finished runs. On the Qwen runs (C2), an earlier run's calibration was much better
  than learning, and it should stay the first choice when one exists.
- **SWE-rebench's weakest configuration** (0.7% solved) is outside what any cheap design can do
  (section above).

## For the runtime (a proposal; `runtime.py` is not mine to change)

- **Cross-fitted estimate**, about 25 lines in `BalancedPlan.result()`:
  - for each stratum, fit the shift on the other strata's finished runs with
    `worst_case.fit_calibration`. The inputs are each run's f₀ and outcome, with weight one over
    its last reach probability;
  - re-score its runs with `worst_case.move` applied to their own predictions, keeping their
    reach probabilities;
  - recompute ω̂, and call `proven_variance`. For the floor, also take each stratum's term at
    least 0.61 Σ (1/P₁ − 1) g₀ (1 − g₀).
- **Phased**: `rt.plan_phased(task_ids, phases=(50, 50, 100))` would run a balanced plan per
  phase. After each phase it fits the shift on the finished runs and builds the next plan from
  `Runtime(..., shift=a)`. `result()` sums each phase's design terms and adds θ(1 − θ)/n once.

## Reproduce

```bash
# about 30 min with 2 workers on a shared machine (everything below writes predictor/results/)
python -I predictor/worst_case.py                      # every Verified variant
python -I predictor/worst_case.py --testbed rebench --methods "in-run, stratified" "in-run" \
  "in-run, stratified, floor 0.2" "sequential, shift" "phased, shift" "phased, shift+slope" \
  "phased, shift, safe first phase" "in-run, stratified, cross-fitted shift" \
  "in-run, stratified, cross-fitted shift+slope" "oracle shift, stratified"
python -I predictor/worst_case.py --diagnose           # exact per-agent numbers (and --testbed rebench)
python -I predictor/worst_case.py --mechanism          # coverage by finished rare outcomes
pytest tests/test_worst_case.py
```

The first command takes the default `--workers 2`. Running a subset with `--methods` keeps the
other variants' rows in the CSVs and re-tunes κ for the subset only.
