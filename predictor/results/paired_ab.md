# Can early stopping support A/B decisions? (replay study, Dec 12)

**The question.** One reason to stop runs early is a cheap tool A/B test: does a change (a tool, a
prompt, a scaffold version) help an agent? The live run of Nov 29 (`tool_ab/README.md`, "Live
result") gave every arm a valid interval for 7–10% of the tokens, but no tool change was
detectable. The arms shared their stop draws, so the same 16 tasks ran past step 1 in every arm,
85 of 100 paired differences were exactly 0, and compressed's interval (−0.050 to +0.009) missed
its full-run difference (−0.070). This note replays logged full runs to answer:

- How often does each design's 95% interval for the difference contain the true difference?
- How often does it claim a difference when there is none (false positives)?
- How often does it detect a difference of 2, 5 or 10 points (power), and at what token cost?
- Is the usual normal interval reliable when most paired differences are exactly 0?
- Which A/B claims can the method support at 100 and at 500 tasks?

## The answers in short

- **A difference costs almost as much as full runs.** With shared draws, an interval for the
  difference needs 84–88% of full-run compute on the Qwen runs, against 48–60% for each arm
  alone on the same draws. Independent draws need 103–125%. The reason: both arms get the same
  step-0 prediction, so a task that does not start adds exactly 0 to the difference. The noise
  left is which tasks happen to start, (1 − P₁)/P₁ × (Y_B − Y_A)² per task. It depends on how
  often the arms disagree, not on how good the predictor is, so the predictor's main lever for
  one arm cancels in the difference.
- **At 100 tasks no realistic tool effect is detectable.** With about 10% of the tokens, a
  10-point change is detected 2–10% of the time (full runs: 58%). That is the live result: "no
  detectable difference" for all three changes.
- **At 500 tasks only large effects are.** A 10-point change is detected 38% of the time with
  shared draws, against 100% for full runs and 30% for a subset of full runs with the same tokens.
  A 5-point change: 13% (full runs 70%). The smallest effect found 80% of the time is about
  17 points (full runs: about 6).
- **False positives stay under 5%.** With shared draws and the normal interval they are 2.4% at
  100 tasks and 4.9% at 500. Verdicts with the wrong sign occur under 1% of the time.
- **At 100 tasks the normal interval misses real differences too often.** When the arms differ,
  it covers 91% of the time on average and 85% in the worst world. In batches where no
  disagreeing task starts, the estimate falls toward 0 and the interval shrinks at the same time.
  The live compressed interval was such a batch. t intervals and bootstraps do not fix this, and
  the bootstraps raise false positives to 11–17%. **Adding one pseudo-win and one pseudo-loss**,
  each the size of a started task, restores coverage to 97–100% at 100 tasks. At 500 tasks it
  costs little (half-width 0.119 against 0.115). On the live numbers it gives −0.176 to +0.136
  for compressed, which contains the full-run −0.070.
- **PPI does not help a paired difference.** Both arms share the prediction, so the PPI
  correction cancels, and paired PPI++ is just a subset of full paired runs. Stratified PPI++'s
  interval covers only 78–93% at 100 tasks.
- **Balanced draws help a little; independent draws hurt.** Balanced with shared draws needs 84%
  of full-run compute, standard 88%. Its design-based interval for a difference (new here) covers
  95% at 500 tasks.
- **The 37 Verified agents agree.** Over 72 pairs (pairs of different models whose solve rates
  differ by about 0, 2, 5 or 10 points, and eight same-model pairs), the difference needs 86–90% of
  full-run compute with shared draws, against 39–42% for each agent alone. At 500 tasks a
  10-point difference is found 38–41% of the time and a 5-point one 13–14% (full runs: 100% and
  77–84%). The normal interval fails harder here at 100 tasks: 87% coverage on average and 66% for
  the worst pair, two close Claude models of which only one or two disagreeing tasks start per
  batch. The pseudo-pair interval covers 96–100%.
- **If the baseline's full run already exists, stop only the variant** (section 5). The difference
  then needs 60–90% of the compute of running the variant in full, about half the new compute of
  stopping both arms (31–46% against 83–98% of both arms' full runs). If the baseline still has to
  run, running it in full is the most expensive design (3.8–5.4 times full runs). On these tasks the
  gain comes from the full baseline, not from warm-starting the variant's predictor: the plain
  predictor, which knows the tasks from 37 agents, did better (60–67% against 78–90%).
- **A reach set from the predicted chance that the arms disagree helps a little.** Stopping both
  arms together once they are predicted to end alike needs 5–6% less compute (83% against 88% on
  Qwen, 92% against 98% on Verified). In the warm design it changes nothing.
- **`live_monitor.py` now warns** when fewer than 50 tasks started in both arms (section 6), and
  `--pseudo-pair` adds the pseudo-pair interval, labelled as a rule of thumb.

**Which A/B claims the method supports, with about 10% of the tokens:**

| Claim | 100 tasks | 500 tasks |
| --- | --- | --- |
| Each arm's own score, with its interval | Yes | Yes |
| "The change matters" (interval excludes 0) | Only for effects above about 35–40 points | For effects of about 17 points or more (80% of the time); 10 points: 38–41%; 5 points: 13–14% |
| "No detectable difference" | Always the verdict; says nothing about 5–15-point effects | Rules out only effects of about ±12 points or more |
| "The change costs at most X points" (an interval bound) | Only with the pseudo-pair interval; the normal one misses 9–13% of real differences on average, up to a third for close pairs | Yes; the pseudo-pair is a little safer for close pairs (worst pair 93% against 90%) |
| False alarms | Under 2.5% (normal), under 1% (pseudo-pair) | About 5% |
| "The change matters", the baseline's full run already done (about 5% new tokens) | +10 points found 9–28% of the time | +10 points 38–62%, +5 points 13–26% |

When the arms disagree on about 20% of tasks, detecting a 5-point change 80% of the time needs
about 630 tasks per arm with full runs, or about 5,700 tasks at 10% of the tokens, which spends as
much as about 550 full-run tasks. For a
difference, early stopping saves 10–16% of the compute, not the 40–60% it saves for one arm.

## 1. The tool A/B as it ran live (Qwen, 100 tasks)

Simulated A/B tests on 100 tasks drawn from the logged runs, 2,000 per pair. Each cell is
coverage / power (the share of intervals that exclude 0 on the correct side). The true
differences are the full runs': descriptions −13, search −5.1, compressed −7, and a second full
run of the baseline −5 points.

| Design (interval) | descriptions | search | compressed | baseline rerun | Tokens |
| --- | --- | --- | --- | --- | --- |
| full runs (Bonett–Price) | 96% / 80% | 96% / 20% | 96% / 42% | 96% / 15% | 100% |
| subset at the same tokens (Bonett–Price) | 99% / 2% | 100% / 0% | 100% / 0% | 99% / 1% | 10% |
| stratified PPI++ (design-based) | 93% / 18% | 82% / 7% | 78% / 8% | 88% / 8% | 10% |
| standard, shared (normal; live) | 90% / 10% | 91% / 4% | 86% / 2% | 93% / 4% | 10% |
| standard, shared (pseudo-pair) | 97% / 5% | 100% / 1% | 100% / 1% | 99% / 2% | 10% |
| standard, independent (normal) | 95% / 12% | 95% / 6% | 96% / 7% | 96% / 4% | 10% |
| balanced, shared (design-based) | 92% / 7% | 92% / 2% | 88% / 2% | 96% / 3% | 10% |
| balanced, shared (pseudo-pair) | 97% / 3% | 100% / 1% | 100% / 1% | 99% / 1% | 10% |
| balanced, independent (design-based) | 96% / 9% | 97% / 3% | 97% / 4% | 96% / 4% | 10% |

- **The live run was typical.** With shared draws, 82% of the per-task differences are exactly 0
  (live: 85 of 100), and about 18 tasks start in both arms (live: 16).
- **The compressed miss was bad luck of a known kind.** Against the full-run difference of the
  same 100 tasks, the live design's interval covers 88% of the time for compressed (91% for
  descriptions, 93% for search). In the live run the 16 started tasks left a spread of only 2.3
  (the sum of squared deviations of the per-task differences), so the interval was ±0.03.
- **The pseudo-pair interval on the live numbers.** From the live report alone (half-widths and
  the mean step-1 chance of 0.18):

  | Change | Live interval | Pseudo-pair interval | Full-run difference |
  | --- | --- | --- | --- |
  | descriptions | −0.130 (−0.297 to +0.038) | −0.355 to +0.096 | −0.130 |
  | search | +0.056 (−0.091 to +0.203) | −0.155 to +0.268 | −0.051 |
  | compressed | −0.020 (−0.050 to +0.009) | −0.176 to +0.136 | −0.070 |

- **A rerun of the same baseline differs by 5 points.** The second full run of the baseline
  solves 34 tasks against 39, as far apart as search. They disagree on 23 tasks, as often as
  descriptions does. Luck alone moves a 100-task comparison by several points.

## 2. Why a difference saves so little

Compute (variance × tokens, relative to full runs of both arms on all tasks; geometric mean over
the 20 Qwen worlds). "Alone" is each arm's own score on the same draws.

| Design | Difference, 100 tasks | Difference, 500 tasks | Baseline alone | Variant alone |
| --- | --- | --- | --- | --- |
| standard, shared | 89% | 88% | 59–60% | 59% |
| standard, independent | 126% | 125% | | |
| balanced, shared | 87% | 84% | 48–53% | 50–53% |
| balanced, independent | 112% | 103% | | |
| subset of full runs | 100% | 98% | | |
| stratified PPI++ | 98% | 98% | | |

On the four logged pairs alone, the baseline needs 47–53% and the variants 62–87% (standard,
shared), while their difference needs 84–102%.

- **Shared draws.** A task that does not start has the same step-0 value in both arms, so its
  difference is exactly 0, whatever the prediction. The first-stage noise is
  (1 − P₁)/P₁ × (Y_B − Y_A)², which no step-0 prediction can shrink: it can only choose which
  tasks to start. P₁ already favours uncertain, cheap tasks, where the arms disagree most (mean P₁
  0.21–0.23 on tasks where they disagree, 0.17 where they agree), and started runs that agree can
  stop early. That is the 12–16% saving left.
- **Independent draws.** Each arm adds its own first-stage noise, (1 − P₁)/P₁ × (Y − f₀)², and
  the two do not cancel. Shared draws win when the arms disagree less often than the two arms'
  step-0 errors add up to. Here they disagree on 15–23% of tasks, while the step-0 Brier scores
  (0.12 for the baseline, 0.14–0.17 for the variants) add up to 0.26–0.29.
- **Balanced draws** fix how many tasks start in each stratum. For one arm that cancels the
  stratum's average miscalibration. For a difference the matching term is the stratum's mean
  difference, which is small, so the gain is small (88% → 84%).

## 3. False positives and power

**Qwen pairs with a known effect** (the four pairs with every task swapped, for a true difference
of 0, and reweighted to +2, +5 and +10 points; 2,000 tests each). Each cell is coverage / the
share of intervals that exclude 0: false positives in the first column, power in the others.

100 tasks:

| Design (interval) | 0 | +2 points | +5 points | +10 points | Tokens |
| --- | --- | --- | --- | --- | --- |
| full runs (Bonett–Price) | 96% / 4% | 96% / 6% | 96% / 18% | 96% / 58% | 100% |
| subset (Bonett–Price) | 100% / 0% | 99% / 0% | 99% / 0% | 99% / 1% | 10% |
| stratified PPI++ (design-based) | 81% / 7% | 82% / 7% | 85% / 9% | 90% / 13% | 10% |
| standard, shared (normal) | 98% / 2% | 96% / 2% | 91% / 3% | 88% / 7% | 10% |
| standard, shared (pseudo-pair) | 99% / 1% | 99% / 1% | 99% / 1% | 98% / 3% | 10% |
| standard, independent (normal) | 95% / 5% | 95% / 5% | 95% / 6% | 95% / 10% | 10% |
| balanced, shared (design-based) | 98% / 2% | 97% / 2% | 94% / 3% | 91% / 6% | 10% |
| balanced, shared (pseudo-pair) | 99% / 1% | 99% / 1% | 99% / 1% | 99% / 2% | 10% |
| balanced, independent (design-based) | 96% / 4% | 97% / 3% | 97% / 4% | 96% / 7% | 10% |

500 tasks:

| Design (interval) | 0 | +2 points | +5 points | +10 points | Tokens |
| --- | --- | --- | --- | --- | --- |
| full runs (Bonett–Price) | 95% / 5% | 95% / 19% | 95% / 70% | 95% / 100% | 100% |
| subset (Bonett–Price) | 96% / 4% | 97% / 5% | 97% / 9% | 96% / 30% | 10% |
| stratified PPI++ (design-based) | 95% / 5% | 95% / 6% | 94% / 12% | 94% / 34% | 10% |
| standard, shared (normal) | 95% / 5% | 95% / 6% | 95% / 13% | 95% / 38% | 10% |
| standard, shared (pseudo-pair) | 96% / 4% | 96% / 5% | 96% / 11% | 95% / 35% | 10% |
| standard, independent (normal) | 95% / 5% | 95% / 6% | 95% / 11% | 95% / 28% | 10% |
| balanced, shared (design-based) | 95% / 5% | 95% / 6% | 95% / 14% | 95% / 38% | 10% |
| balanced, shared (pseudo-pair) | 96% / 4% | 96% / 5% | 96% / 12% | 96% / 36% | 10% |
| balanced, independent (design-based) | 96% / 4% | 97% / 4% | 97% / 10% | 96% / 30% | 10% |

- **Early stopping beats a subset of full runs at the same tokens, a little.** At 500 tasks and
  +10 points: 38% against 30%. At 100 tasks neither detects anything, and the subset's 10 tasks
  are too few for any interval (the normal one covers 83%; Bonett–Price is valid but almost
  never excludes 0).
- **Power grows with the square root of tokens × tasks.** With compute c for the difference, the
  standard error is √(c × Var(Y_B − Y_A) / (n × token share)). With c = 0.88,
  Var(Y_B − Y_A) ≈ 0.2 and 10% of the tokens, the smallest effect found 80% of the time is
  2.8 × that: 38 points at 100 tasks and 17 at 500, against 12.5 and 5.6 for full runs. The
  simulated power matches this.

**The Verified pairs** (500 tasks each; 500 simulated tests per pair and batch size, 4,000 per
group). Natural pairs of different models, 8 per bin of true difference. The signs vary, so power
counts intervals that exclude 0 on the correct side; for the "about 0" bin (within 0.4 points)
the second number is the share that excludes 0.

100 tasks:

| Design (interval) | about 0 | about 2 points | about 5 points | about 10 points | Tokens |
| --- | --- | --- | --- | --- | --- |
| full runs (Bonett–Price) | 96% / 4% | 96% / 6% | 96% / 23% | 96% / 65% | 100% |
| subset (Bonett–Price) | 100% / 0% | 100% / 0% | 100% / 0% | 100% / 0% | 8% |
| stratified PPI++ (design-based) | 85% / 7% | 78% / 5% | 77% / 7% | 88% / 12% | 10% |
| standard, shared (normal) | 98% / 2% | 92% / 1% | 83% / 1% | 86% / 5% | 8% |
| standard, shared (pseudo-pair) | 100% / 0% | 100% / 0% | 100% / 0% | 100% / 2% | 8% |
| standard, independent (normal) | 96% / 4% | 96% / 3% | 94% / 5% | 95% / 11% | 8% |
| balanced, shared (design-based) | 99% / 1% | 95% / 1% | 85% / 1% | 89% / 5% | 8% |
| balanced, shared (pseudo-pair) | 100% / 0% | 100% / 0% | 100% / 0% | 100% / 1% | 8% |
| balanced, independent (design-based) | 97% / 3% | 97% / 2% | 97% / 3% | 96% / 8% | 8% |

500 tasks:

| Design (interval) | about 0 | about 2 points | about 5 points | about 10 points | Tokens |
| --- | --- | --- | --- | --- | --- |
| full runs (Bonett–Price) | 95% / 5% | 95% / 19% | 95% / 84% | 95% / 100% | 100% |
| subset (Bonett–Price) | 97% / 3% | 97% / 3% | 97% / 9% | 97% / 30% | 8% |
| stratified PPI++ (design-based) | 95% / 5% | 94% / 6% | 94% / 13% | 95% / 34% | 8% |
| standard, shared (normal) | 95% / 5% | 95% / 5% | 94% / 14% | 94% / 40% | 8% |
| standard, shared (pseudo-pair) | 97% / 3% | 97% / 3% | 96% / 10% | 95% / 37% | 8% |
| standard, independent (normal) | 95% / 5% | 95% / 5% | 95% / 14% | 95% / 39% | 8% |
| balanced, shared (design-based) | 96% / 4% | 95% / 4% | 95% / 14% | 95% / 41% | 8% |
| balanced, shared (pseudo-pair) | 97% / 3% | 97% / 3% | 97% / 10% | 97% / 37% | 8% |
| balanced, independent (design-based) | 96% / 4% | 96% / 5% | 96% / 13% | 96% / 40% | 8% |

The same-model pairs (one model under two efforts or scaffold versions, swapped for a true
difference of 0 and reweighted to +2, +5 and +10 points) give the same picture. At 500 tasks:

| Design (interval) | 0 | +2 points | +5 points | +10 points |
| --- | --- | --- | --- | --- |
| full runs (Bonett–Price) | 96% / 4% | 95% / 19% | 95% / 77% | 95% / 100% |
| standard, shared (normal) | 95% / 5% | 95% / 6% | 94% / 13% | 93% / 38% |
| standard, shared (pseudo-pair) | 97% / 3% | 97% / 4% | 96% / 10% | 95% / 32% |
| balanced, shared (design-based) | 96% / 4% | 95% / 6% | 95% / 13% | 95% / 38% |
| subset (Bonett–Price) | 97% / 3% | 98% / 3% | 98% / 8% | 97% / 29% |

At 100 tasks the early-stopping designs detect nothing either: at most 9% at +10 points, against
63% for full runs.

- **Compute.** With shared draws the difference needs 90% (standard) and 86–87% (balanced) of
  full-run compute, against 39–42% for each agent alone; independent draws need 91–98%.
- **Shared and independent draws are closer here than on Qwen.** The held-out predictor knows
  these agents better: the two arms' step-0 Brier scores add up to 0.19, against 17.5%
  disagreement (on Qwen, 0.26–0.29 against 15–23%). Part of that may be the caveat below: the
  step-0 model was trained with the variant's runs.
- **The worst coverage comes from close pairs.** The normal interval's five worst worlds (66–77%
  at 100 tasks) disagree on 10–14% of tasks and start about 12–14% of all tasks, so only one or two
  disagreeing tasks start per batch of 100.

## 4. Is the normal interval reliable when most differences are 0?

Every interval of the early-stopping designs on the 16 Qwen worlds where the arms differ (by
2 to 13 points; coverage averaged and in the worst world, and how often the interval misses on
the side of 0) and on the 4 swapped worlds with no difference (false positives).

| Design | Interval | 100 tasks: coverage (worst) | missed toward 0 | false positives | half-width | 500 tasks: coverage (worst) | false positives | half-width |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| standard, shared | normal | 91% (85%) | 8% | 2.4% | 0.248 | 95% (93%) | 4.9% | 0.115 |
| standard, shared | t, n − 1 df | 92% (85%) | 8% | 2.2% | 0.251 | 95% (93%) | 4.9% | 0.116 |
| standard, shared | t, nonzero df | 93% (86%) | 7% | 1.0% | 0.268 | 95% (94%) | 4.5% | 0.117 |
| standard, shared | **pseudo-pair** | **99% (97%)** | 1% | 0.6% | 0.289 | 96% (94%) | 4.1% | 0.119 |
| standard, shared | percentile bootstrap | 85% (80%) | 13% | 10.9% | 0.242 | 94% (93%) | 6.1% | 0.115 |
| standard, shared | bootstrap-t | 82% (78%) | 14% | 16.6% | 0.380 | 92% (91%) | 8.4% | 0.117 |
| balanced, shared | design-based | 93% (88%) | 6% | 1.9% | 0.269 | 95% (94%) | 4.5% | 0.116 |
| balanced, shared | **pseudo-pair** | **99% (97%)** | 1% | 0.6% | 0.292 | 96% (95%) | 3.9% | 0.119 |
| standard, independent | normal | 95% (94%) | 3% | 4.8% | 0.300 | 95% (94%) | 5.5% | 0.137 |
| standard, independent | pseudo-pair | 97% (97%) | 1% | 2.3% | 0.334 | 95% (95%) | 4.9% | 0.140 |
| balanced, independent | design-based | 97% (96%) | 2% | 3.5% | 0.322 | 97% (96%) | 3.6% | 0.136 |

The same on the 54 Verified worlds where the arms differ by at least 1.6 points and the 11 with
no difference at all (the 8 swapped same-model worlds and 3 pairs with equal solve rates); the
bootstraps were not run on Verified:

| Design | Interval | 100 tasks: coverage (worst) | missed toward 0 | false positives | half-width | 500 tasks: coverage (worst) | false positives | half-width |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| standard, shared | normal | 87% (66%) | 13% | 1.8% | 0.228 | 94% (90%) | 4.4% | 0.116 |
| standard, shared | t, nonzero df | 89% (68%) | 10% | 0.6% | 0.253 | 95% (90%) | 4.0% | 0.119 |
| standard, shared | **pseudo-pair** | **100% (96%)** | 0% | 0.2% | 0.304 | 96% (93%) | 2.9% | 0.123 |
| balanced, shared | design-based | 90% (72%) | 10% | 1.3% | 0.259 | 95% (92%) | 4.4% | 0.119 |
| balanced, shared | **pseudo-pair** | **100% (97%)** | 0% | 0.3% | 0.310 | 97% (95%) | 3.0% | 0.124 |
| standard, independent | normal | 95% (90%) | 4% | 3.6% | 0.244 | 95% (93%) | 4.9% | 0.121 |
| standard, independent | pseudo-pair | 99% (97%) | 1% | 0.6% | 0.315 | 96% (94%) | 3.6% | 0.128 |
| balanced, independent | design-based | 97% (94%) | 2% | 3.0% | 0.277 | 96% (94%) | 4.4% | 0.123 |

- **The normal interval is safe against false alarms but not against real differences.** Under
  no difference, a batch with no disagreeing task started gives an estimate near 0 and a narrow
  interval around it, which still contains the truth (0). When the arms differ, the same batch
  misses the truth on the side of 0. So the normal interval rarely claims a difference that is not
  there, but its bounds understate how large a real difference can be.
- **What it depends on is the number of started tasks the arms disagree on**: about
  P₁ × disagreement × n, so 3–4 per 100 tasks on Qwen (0.18 × 0.2 × 100) and 1–3 on Verified
  (0.14 × 0.10–0.20 × 100). With so few, the spread of the per-task differences is itself a
  lottery. t quantiles add width uniformly and do not help, and resampling the same few values
  (bootstrap) only reproduces the lottery. At 500 tasks there are 7–18, and the normal interval
  is close to 95% (worst world 90%).
- **The pseudo-pair fixes it the way the Bonett–Price and Agresti–Caffo adjustments fix the Wald
  interval for proportions:** one pseudo-win and one pseudo-loss of size 1 / mean P₁ (about 5.5 on
  Qwen, 7 on Verified) are added to the spread. At 100 tasks it is 17–33% wider and errs on the
  safe side (99–100% coverage); at 500 tasks it is 3–6% wider. It is a heuristic, checked only on
  these worlds.
- **Independent draws** have more nonzero differences (26–32% of tasks start in at least one
  arm), so their normal interval is already close to 95%. On Qwen it is wider than the shared
  design's pseudo-pair interval (0.300 against 0.289 at 100 tasks; 0.137 against 0.119 at 500);
  on Verified it is narrower at 100 tasks (0.244 against 0.304) and about the same at 500.

## 5. Warm start: the baseline in full, only the variant stopped early

**The question.** An A/B test often has its baseline's full run already, from the last release or
because it ran first. Then only the variant needs running, and its predictor can know the
baseline's result on each task, as `seeded_baseline_runtime.py` does live (EXPERIMENTS.md F2). The
difference is the variant's estimate minus the baseline's known rate. How does that compare with
stopping both arms?

**What was done** (`paired_ab_warm.py`). The same Qwen worlds as above (2,000 simulated tests per
world and batch size), and the 8 same-model Verified pairs on the same 100 tasks, the second agent
warm-started by the first (1,000 tests). All designs see the same batches:

| Design | What runs |
| --- | --- |
| shared, standard | Both arms stopped early, shared draws (sections 1–4) |
| shared, joint | Both arms stopped early together: one reach per step from the predicted chance that the arms disagree, q = f_A (1 − f_B) + f_B (1 − f_A), and their mean remaining cost. P₁ is unchanged; the arms stop once they are predicted to end alike |
| warm, standard | Baseline in full; the variant with the warm predictor (`runtime/seeded_baseline`: the baseline's result and relative cost as task history, one cross-fitted shift) under the runtime's policy |
| warm, disagreement | The same, with the reach set from q = \|Y_baseline − f_variant\|, the predicted chance that the variant ends differently from the baseline (κ rescaled to the same mean P₁) |
| full baseline, plain predictor | The control: baseline in full; the variant with the plain predictor of sections 1–4, which knows these Verified tasks from the 37 agents' results |

Costs are counted two ways for the designs that run the baseline in full: with the baseline's full
run counted, and with it already paid (only the variant's tokens are new). "Paid, against the
variant in full" compares with the only other choice once the baseline exists: running the variant
in full.

**Results at 500 tasks** (coverage averaged over the worlds where the arms differ; power at +5 and
+10 points; compute as a geometric mean over the worlds):

| Design (interval) | Coverage | False positives | Power, +5 / +10 points | New tokens | Compute, baseline counted | Compute, baseline paid | Paid, against the variant in full | Half-width |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| **Qwen** | | | | | | | | |
| full runs | 95% | 5.1% | 70% / 100% | 100% | 100% | | | 0.039 |
| shared, standard (normal) | 95% | 4.7% | 13% / 38% | 9.7% | 88% | | | 0.115 |
| shared, joint (normal) | 95% | 4.8% | 14% / 41% | 10.4% | 83% | | | 0.108 |
| warm, standard (normal) | 95% | 5.2% | 13% / 38% | 4.8% | 445% | 39% | 78% | 0.108 |
| warm, disagreement (normal) | 95% | 5.0% | 12% / 37% | 4.8% | 458% | 40% | 80% | 0.110 |
| full baseline, plain predictor (normal) | 95% | 5.1% | 20% / 51% | 4.9% | 378% | 34% | 67% | 0.100 |
| **Verified, 8 same-model pairs** | | | | | | | | |
| full runs | 95% | 4.7% | 82% / 100% | 100% | 99% | | | 0.034 |
| shared, standard (normal) | 94% | 4.0% | 12% / 37% | 8.3% | 98% | | | 0.114 |
| shared, joint (normal) | 93% | 4.2% | 14% / 43% | 9.1% | 92% | | | 0.106 |
| warm, standard (normal) | 94% | 6.1% | 21% / 50% | 4.6% | 542% | 46% | 90% | 0.106 |
| warm, standard (pseudo-pair) | 96% | 4.3% | 17% / 46% | 4.6% | 542% | 46% | 90% | 0.111 |
| warm, disagreement (normal) | 94% | 6.0% | 22% / 53% | 4.7% | 518% | 46% | 89% | 0.103 |
| full baseline, plain predictor (normal) | 95% | 6.5% | 26% / 62% | 4.3% | 380% | 31% | 60% | 0.087 |
| full baseline, plain predictor (pseudo-pair) | 97% | 3.3% | 19% / 55% | 4.3% | 380% | 31% | 60% | 0.097 |

"New tokens" is a share of both arms' full runs: the warm designs spend about 10% of the variant's.
At 100 tasks nothing detects much: +10 points is found 4–6% of the time with shared draws, 9–20%
warm, 22–28% with the full baseline and the plain predictor (full runs: 58–67%).

- **If the baseline still has to run, running it in full is the worst choice.** Counting its full
  run, a difference costs 3.8–5.4 times the compute of full runs of both arms. Half the tokens go
  to the baseline, while the variant's early stopping still leaves most of the noise.
- **If the baseline's full run already exists, stopping only the variant is the cheapest way to a
  difference.** It needs 60–90% of the compute of running the variant in full, and per new token
  it is about twice as efficient as stopping both arms (31–46% of both arms' full-run compute,
  against 83–98%). At 500 tasks it detects +10 points 38–62% of the time with about 5% new tokens.
- **The saving comes from the full baseline, not from the warm start.** On these tasks the plain
  predictor, which knows them from the 37 agents, does better than one earlier run as history: the
  variant's step-0 Brier score is 0.138 against 0.168 (Qwen) and 0.098 against 0.139 (Verified), and
  the control needs 67% and 60% instead of 78% and 90%. The warm start matters where no other
  history exists (a benchmark nobody has run, where the plain predictor costs about 100% for one
  arm; EXPERIMENTS.md A1 and F2). This replay cannot show that case: every replayed task is a
  Verified task the plain runtime knows.
- **A reach from the predicted disagreement helps a little, and only when both arms stop.**
  - With both arms stopped together, joint stopping needs 5–6% less compute than the standard
    shared design (83% against 88% on Qwen, 92% against 98% on Verified) and finds +10 points
    41–43% of the time instead of 37–38%. Its normal interval undercovers more at 100 tasks (80–90%
    when the arms differ), so it needs the pseudo-pair interval there (99%).
  - In the warm design it changes nothing that matters (78% against 80% on Qwen, 90% against 89% on
    Verified). There the runtime's f (1 − f) is already the right weight: with the baseline's result
    known, the variant's noise depends on how well its own outcome is predicted.
- **The normal interval is not quite enough with a full baseline either.** Most per-task
  differences are nonzero, yet on Verified it gives 6–8% false positives (tasks started at the
  floor make the tails heavy). The pseudo-pair interval brings that to 0.3–4.3% at a cost of 5–11%
  in width at 500 tasks.

## 6. The warning in `live_monitor.py`

`live_monitor.py report` now counts, for each A/B difference, the tasks started in both arms, and
warns below 50 of them. `--pseudo-pair` adds the pseudo-pair interval, labelled as a rule of
thumb. The default output and exit codes are otherwise unchanged.

**Why "started in both arms".** The normal interval fails when few disagreeing tasks start. That
number cannot be seen in a live run, because the tasks that did not start have no outcome. The
number started in both arms can be seen, and the other is roughly a fixed share of it (the share
of tasks the arms disagree on).

**Why 50.** The standard design with shared draws was replayed on all 92 worlds at 100, 200, 300,
400 and 500 tasks (300 simulated tests each; `python -I predictor/paired_ab.py started`). Coverage
of the normal interval in the worlds where the arms differ, by the number of tasks started in both
arms, with the worst world in brackets:

| Started in both arms | Qwen | Verified | False positives, Qwen / Verified | Pseudo-pair coverage, Qwen / Verified |
| --- | --- | --- | --- | --- |
| 10–19 | 91% (84%) | 88% (67%) | 1.9% / 1.6% | 99% / 100% |
| 20–29 | 93% (88%) | 92% (80%) | 3.1% / 2.9% | 98% / 98% |
| 30–39 | 95% (90%) | 94% (86%) | 4.4% / 3.1% | 97% / 98% |
| 40–49 | 95% (91%) | 94% (87%) | 3.8% / 4.2% | 97% / 97% |
| 50–59 | 94% (92%) | 95% (91%) | 3.4% / 3.7% | 96% / 97% |
| 60–79 | 95% (93%) | 95% (91%) | 4.6% / 5.1% | 96% / 96% |
| 80–99 | 95% (93%) | 95% (92%) | 5.3% / 6.3% | 96% / 96% |

Below 50 the average is 88–95% and the worst pair 67–91%; from 50 on the worst pair stays at
91–93% and the average at 94–95%. With the runtime's κ, 14–18% of tasks start, so the warning
fires below about 300 tasks (280 on Qwen, 360 on Verified): for every 100-task A/B test, and for
no 500-task one.

## 7. Suggested wording for the paper's A/B claim

For the final write-up (data/report.tex was not edited). Replace a claim that early stopping makes
tool A/B tests cheap with something like:

> Early stopping makes each configuration's score cheap, but not the difference between two
> configurations. When both arms are stopped early with the same step-0 prediction, the prediction
> cancels in the paired difference, so the difference needs 83–98% of the compute of full runs,
> against 39–60% for one arm alone. In replay, an A/B test with about 10% of the tokens detected a
> 10-point effect 37–43% of the time on 500 tasks and almost never on 100 tasks (full runs: about
> 100% and 58–67%). Detecting a 5-point effect 80% of the time takes about 600 tasks per arm with
> full runs, and roughly ten times as many tasks at 10% of the tokens. When the baseline's full run
> already exists, stopping only the variant early needs 60–90% of the compute of running the
> variant in full. Early stopping is therefore a way to score each configuration cheaply and to
> catch large regressions, not to detect small tool effects.

And, where the interval for a difference is described:

> With shared stop draws most paired differences are exactly zero, and the usual normal interval
> for the difference is unreliable when fewer than about 50 tasks start in both arms: in replay it
> covered a real difference 88–95% of the time on average and as little as 67% for the worst pair,
> always missing on the side of zero. We report it together with a rule-of-thumb adjustment (one
> pseudo-win and one pseudo-loss of the size of a started task added to the spread), which covered
> 96–100%.

## What was done

**Worlds.** A world is a set of tasks with one logged full run per arm. A simulated A/B test draws
n tasks from it with replacement (n = 100 or 500), runs both arms under a design, and builds an
interval for the difference (variant minus baseline). The true difference is the world's mean
difference. Every design sees the same simulated batches.

| Worlds | Pairs | True difference |
| --- | --- | --- |
| Qwen, natural | Qwen3-Coder-30B baseline against descriptions, search and compressed (Rishi's v2 runs, 100 tasks; 99 for search), and against a second full run of the baseline (`data/probes`) | −13, −5.1, −7 and −5 points |
| Qwen, null | Each of those four pairs with every task added a second time, arms swapped | exactly 0 |
| Qwen, effect | The null worlds reweighted so the variant wins more of the tasks the arms disagree on | +2, +5, +10 points |
| Verified, natural | 8 pairs of the 37 agents at random from each bin of true difference on the 500 tasks (baseline = the agent submitted first) | about 0 (within 0.4 points), 2, 5 and 10 points (±0.4 to 1 point) |
| Verified, same model | The 8 same-model pairs of `paired_check.py` (effort or scaffold changes), as they are, swapped (null) and reweighted | as they are (−3.6 to +17.4), 0, +2, +5, +10 |

The null and effect worlds keep each task's two real runs, so the arms disagree as often as they
really do. Only the share of disagreements that the variant wins changes.

**Predictions** are what the runtime would use live in an A/B test (`runtime.py`): one step-0
prediction for both arms (it only sees the task), the learned-remaining-cost policy with the
runtime's κ (0.387) and floor (0.05), and one calibration shift for both arms from the baseline's
outcomes. The shift is cross-fitted: each half of the tasks gets the shift the baseline's runs on
the other half give, so no task calibrates itself. Qwen runs are predicted with
`data/predictor/runtime/all`; Verified runs use the held-out predictions in
`cost_aware_inputs.pkl`, with the variant's step-0 prediction replaced by the baseline's.

**Designs.**

| Design | What runs |
| --- | --- |
| Full runs | Both arms finish every task |
| Subset | Both arms finish a random m of the n tasks, m chosen to spend the same tokens as standard-shared (m = 8–10 of 100, 41–48 of 500) |
| Stratified PPI++ | The same budget, spread over 5 strata of the step-0 prediction (Fisch et al., 2024) |
| Standard, shared | The runtime's standard design in both arms, one stop draw per task shared by the arms (the live plug-in with one seed) |
| Standard, independent | Each arm its own stop draws |
| Balanced, shared | The runtime's balanced design (equal-chance strata of 50) in both arms, the same draws |
| Balanced, independent | Each arm its own balanced draws |

Paired PPI++ with uniform sampling is the subset design. Both arms get the same step-0 prediction,
so the prediction term of PPI++ is λ × (predicted difference) = 0 and drops out. Stratified PPI++
keeps only its stratification.

**Intervals.**

| Interval | What it is |
| --- | --- |
| Normal | mean ± 1.96 sd / √n of the per-task differences (what `live_monitor.py` reports) |
| t | Student t with n − 1 degrees of freedom |
| t, nonzero df | Student t with (number of nonzero differences − 1) degrees of freedom |
| Pseudo-pair | The normal interval with one pseudo-win and one pseudo-loss added to the spread, each the size of a disagreeing task that started (± 1 / mean P₁; ± 1 for full runs). It is the analogue of the Bonett–Price adjustment for paired proportions |
| Percentile, bootstrap-t | Bootstraps over the tasks, 999 resamples |
| Bonett–Price | Full runs and subsets: the adjusted Wald interval for paired proportions |
| Design-based | Balanced designs and stratified PPI++: the design's own variance, with t |

The balanced design's proven interval (`balanced.proven_variance`) is for one arm. For the
difference with shared draws, each task's two runs form one merged run: one uniform, both arms'
steps sorted by reach probability. Its estimate is exactly the difference of the two estimates
(checked on every started task). Given both runs it is an ordinary run with non-increasing reach
probabilities, so Lemma B2 and Proposition B3 apply to it as they stand. The task-sampling term
θ(1 − θ)/n becomes an unbiased estimate of Var(Y_B − Y_A)/n, from the same truncation applied to
the merged run's squared value. With independent draws, the two arms' design terms add up.
`tests/test_paired_ab.py` checks the merged run's identities exactly, by integrating over the
uniform.

**Metrics.** Coverage of the true difference; the share of intervals that exclude 0 (false
positives when the true difference is 0, power otherwise, counted only when the sign is right);
half-width; tokens as a share of both arms' full runs; and compute, variance × tokens relative to
full runs on all n tasks, from the actual spread ("actual") and from the reported width
("reported"). Qwen worlds use 2,000 simulated tests per world and batch size, Verified worlds
500 (4,000 per group of 8 pairs).

## Caveats

- **A replay, not new live runs.** Each world's runs are fixed logged runs, and the truth is their
  full-run difference. A live A/B test also carries each arm's luck between runs: the two full runs
  of the Qwen baseline differ by 5 points on 100 tasks.
- **The null and effect worlds are constructed.** Swapping the arms on a copy of every task makes
  the arms exchangeable while keeping how often they disagree. Reweighting only changes which arm
  wins the disagreements. A real tool effect might instead concentrate on certain kinds of tasks.
- **Qwen batches of 500 reuse the 100 tasks** about five times each: they show tasks like these,
  not a larger benchmark.
- **The Verified pairs are different models, not tool changes.** Their step-0 prediction is the
  baseline's held-out one, from a model trained with the variant's runs (it was held out for the
  baseline only), so it knows a little about the variant's tasks. With shared draws the step-0
  prediction cancels in the difference, so this matters only for independent draws.
- **One κ and one floor**, the runtime's (0.387, 0.05), so about 10% of the tokens. Spending more
  tokens raises power; the formula in section 3 assumes compute for a difference stays near 85–90%
  at other κ, which was not measured.
- **The pseudo-pair interval is a heuristic.** It is checked only on these worlds, and at 100 tasks
  it errs on the safe side (99–100% coverage, under 1% false positives).
- **The design-based interval for a balanced difference is new.** It rests on treating each task's
  two runs as one merged run, which `tests/test_paired_ab.py` checks exactly for single runs. Like
  THEORY_BALANCED.md, the argument needs a second reader.
- **The Verified bootstrap intervals were not run.** They did worse than the normal interval on
  every Qwen world (11–17% false positives at 100 tasks), and they are the slowest part.
- **Calibration is cross-fitted here.** The live run used the baseline's outcomes on the same 100
  tasks, so its intervals may be slightly narrower than a real evaluation's.
- **The warm-start comparison uses known tasks.** Every replayed task is a Verified task that the
  plain runtime knows from 37 agents, so the control predictor is unusually good. On a benchmark
  nobody has run, one earlier run is the only task history (EXPERIMENTS.md A1, F2), and the warm
  start should matter more. The warm Verified models trained on these agents' runs of the other 400
  tasks, so the agents were not new to them.
- **Joint stopping is replayed only.** Each step's decision uses both arms' predictions, so the
  harness would have to run a task's two arms in lockstep.

## Reproduce

```bash
python -I predictor/paired_ab.py qwen                                       # 20 worlds x 2 sizes
python -I predictor/paired_ab.py verified --no-bootstrap --replicates 500   # 72 worlds x 2 sizes
python -I predictor/paired_ab.py summary   # the tables above -> results/paired_ab_summary.csv
python -I predictor/paired_ab.py started   # section 6 -> results/paired_ab_started.csv
python -I predictor/paired_ab_warm.py qwen       # section 5, 2,000 tests per world and size
python -I predictor/paired_ab_warm.py verified   # section 5, 1,000 tests
python -I predictor/paired_ab_warm.py summary    # -> results/paired_ab_warm_summary.csv
pytest tests/test_paired_ab.py tests/test_live_monitor.py
```

Outputs: `results/paired_ab_qwen.csv` and `results/paired_ab_verified.csv` (one row per world,
batch size, design and interval), `results/paired_ab_*_worlds.csv` (the worlds) and
`results/paired_ab_summary.csv` (averages per world group). The Qwen predictions are cached in
`data/predictor/paired_ab/qwen_predictions.pkl`. Each of the two runs took about 1.5 hours on 2
workers of a busy machine. Section 5 writes `results/paired_ab_warm_{qwen,verified}.csv` and
`results/paired_ab_warm_summary.csv` (a few minutes each) and caches the Qwen step features in
`data/predictor/paired_ab/qwen_features.pkl`; section 6 writes `results/paired_ab_started.csv`.
