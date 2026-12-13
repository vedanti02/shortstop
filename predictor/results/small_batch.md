# Error bars on small batches

Step 5 of the next steps. Code: [`predictor/small_batch.py`](../small_batch.py), with tests in
`tests/test_small_batch.py`. Results:

- `small_batch.csv`: one row per agent, batch size, design, floor, cap and interval;
- `small_batch_summary.csv`: the same over agents;
- `small_batch_kappas.csv`: κ for each floor and agent;
- `small_batch_seed1.csv` and `small_batch_seed1_summary.csv`: a check on fresh draws.

## Question

The runtime's 95% intervals rest on results for many tasks:

- `standard` reports mean ± 1.96 sd / √n (`coverage/THEORY.md`, Theorem 2a);
- `balanced` reports its proven variance with a t quantile (`THEORY_BALANCED.md`, Theorem B4).

A small batch strains both. On 100 tasks only about 15 runs start, and the batch spends about 9%
of the full runs' tokens. A few heavily weighted runs then dominate, and the estimate is skewed.
The live runs showed this. A scout-seeded run estimated 0.608 (0.19 to 1.03) against a true
0.343. One task given a 2% chance continued at the 5% floor and resolved, so it counted about 20
times.

Which floor, weight cap and interval keep 95% coverage on small batches, and what does it cost?

## Short answer

- **On 100 tasks the default interval is too narrow for many agents.**
  - The `standard` design at floor 0.05 covers 93.8% on average, but 90.0% for the worst agent.
  - 17 of the 37 agents are below 94%.
  - The misses are one-sided: the interval lies wholly above the truth twice as often as below.
- **No interval type fixes this at the 0.05 floor.**
  - Student t barely moves it.
  - Fewer degrees of freedom, and the `balanced` design's own interval, reach about 92% for the
    worst agent.
  - The bootstrap is worse than the plain interval.
  - The finite-sample intervals (empirical Bernstein, betting) always cover. But they are 2.8 to
    8.7 wide, for a score between 0 and 1.
- **A weight cap swaps the skew for a bias that stays.**
  - It pulls every score towards the predictor's usual guess: by up to 0.04 at a cap of 10, and
    0.22 at a cap of 5.
  - The bias does not shrink with more tasks, so coverage gets worse as batches grow.
- **A higher floor works, best with the balanced design.** The cheapest setting that keeps the
  worst agent at about 94% on 100 tasks is **`balanced` at floor 0.1, with its current
  interval**. It covers 95.2% on average and 93.9% for the worst agent. On fresh draws it is
  95.2% and 93.7%. Pooled over both, two agents sit 0.1 point under 94%.
- **For no agent below 94%, use floor 0.2**, at 12% more compute. On 50 tasks floor 0.2 is needed
  in any case.
- **What it costs, against the default.**
  - It spends 1.6 times the tokens (13.9% of full-run tokens instead of 8.6%).
  - It reports an interval 14% narrower.
  - Compute for the reported width rises from 44.0% to 52.8% of full runs (×1.20 per agent).
  - The real precision per token stays the same: actual compute is 48.7% against 48.9%. The
    default looks cheaper only because its interval is too narrow.

## What was done

- **Replay.** The 37 held-out SWE-bench Verified agents, with the gold LightGBM predictions and
  the learned remaining cost of `cost_aware.py` (`data/predictor/cost_aware_inputs.pkl`). These
  are the inputs of `balanced.py` and `baselines.py`.
- **Batches.** Each replicate draws n of the agent's 500 tasks with replacement. The target is
  the agent's rate on all 500 tasks (Theorem 2a's setting, as in `balanced.py`).
  - n = 50, 100, 200 and 500.
  - 6,000 replicates at n = 100, and 2,000 at the other sizes.
- **Policy.** The runtime's learned-remaining-cost policy: P_k is the running minimum of
  clip(κ √(f (1 − f) / r), floor, 1).
  - For each floor, κ is tuned on the other 36 agents by the exact compute of the standard
    design, as `cost_aware.py` tunes it.
  - κ is 0.387 at floor 0.05 (the runtime's), 0.600 at 0.1, and 1.08 at 0.2 (0.93 for one agent).
  - κ is the same for both designs, as in the runtime.
- **Designs.**
  - `standard`: each run draws its own stopping number.
  - `balanced`: equal-chance strata of 50, as in `runtime.py`. At n = 50 the batch is one stratum.
- **Two levers.**
  - **Floor** 0.05 (the default), 0.1 or 0.2. No weight exceeds 1 / floor, so every run's
    estimate lies in [1 − 1 / floor, 1 / floor]: [−19, 20] at 0.05, [−4, 5] at 0.2.
  - **Weight cap** W = 15, 10 or 5, wherever it binds. The estimate uses min(1 / P_k, W) in
    place of 1 / P_k. Stopping is unchanged, so the tokens are too. This is biased: a run that
    continues below P = 1 / W counts less than it should.
- **Intervals** (95%, two-sided).

  | Interval | Design | What it is |
  | --- | --- | --- |
  | normal | standard | mean ± 1.96 sd / √n: the runtime's interval |
  | t | standard | Student t with n − 1 degrees of freedom |
  | t, started df | standard | Student t with (runs started − 1) degrees of freedom |
  | bootstrap percentile | standard | 2,000 resamples of the n estimates |
  | bootstrap-t | standard | the same resamples, studentized |
  | empirical Bernstein | standard | Maurer and Pontil (2009), Theorem 4, with the range set by the floor or cap |
  | betting | standard | Waudby-Smith and Ramdas (2024): hedged capital, plug-in bets for a fixed n (c = 1/2), the same range |
  | proven t | balanced | `balanced.proven_variance` with t, Σ (m − 1) degrees of freedom: the runtime's interval |
  | proven normal | balanced | the same variance with 1.96 |

  The last four `standard` intervals need independent runs. Under `balanced` the runs of a
  stratum share their dealt numbers, so those intervals were not applied there.
- **Measured** for each agent:
  - coverage of the agent's rate on all 500 tasks, and how often the interval misses below or
    above it;
  - the mean width;
  - compute for the reported width, and actual compute (the real spread of the estimates), as in
    `balanced.py`;
  - the bias;
  - how often the estimate lands more than 0.25 from the truth.

  Compute is a geometric mean over agents. "Worst" is the lowest coverage among the 37 agents.
- **Chance alone.** At n = 100, an interval whose coverage is exactly 95% for every agent would
  still show a worst agent of about 94.4%. It would show an agent below 94% in 1% of studies. At
  the other sizes, with 2,000 replicates, the worst agent would be about 93.9%, and some agent
  would fall below 94% in half of all studies.

## Results

### 1. Floors and designs, with the runtime's intervals (n = 100)

| Design and floor | Coverage, mean / worst | Agents below 94% | Misses below / above | Width | Compute, reported | Compute, actual | Tokens | Off by > 0.25, mean / worst |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| `standard`, floor 0.05 (**the default**) | 93.8% / 90.0% | 17 | 2.1% / 4.1% | 0.417 | 44.0% | 48.9% | 8.6% | 3.5% / 18.4% |
| `standard`, floor 0.1 | 94.3% / 92.0% | 13 | 2.0% / 3.7% | 0.347 | 50.3% | 53.0% | 14.1% | 1.0% / 8.6% |
| `standard`, floor 0.2 | 94.5% / 93.4% | 3 | 2.0% / 3.5% | 0.276 | 59.0% | 60.2% | 26.0% | 0.2% / 2.2% |
| `balanced`, floor 0.05 | 95.3% / 92.0% | 7 | 1.2% / 3.5% | 0.446 | 49.8% | 44.8% | 8.5% | 2.6% / 6.0% |
| **`balanced`, floor 0.1** | **95.2% / 93.9%** | **1** | 1.4% / 3.4% | 0.357 | **52.8%** | 48.7% | 13.9% | 0.7% / 2.0% |
| `balanced`, floor 0.2 | 95.0% / 94.3% | 0 | 1.8% / 3.3% | 0.277 | 59.2% | 56.5% | 25.7% | 0.1% / 0.3% |

How to read it:
- "Compute, reported" is the compute needed for the reported width. "Actual" uses the real
  spread of the estimates. When reported is below actual, the interval is narrower than the
  estimate's real spread.
- "Tokens" is the share of full-run tokens a batch spends.
- "Off by > 0.25" is how often the estimate lands more than 0.25 from the truth: the mean over
  agents, then the worst agent.

What it shows:
- **The default misses on one side.**
  - Its worst agents are glm-4.5, gemini-2.5-pro and gpt-5-mini (54–56% solved). Each misses
    about 9% of the time with the interval above the truth, and under 0.6% below it.
  - Their estimates are skewed to the left (sample skewness about −0.5); 26 of the 37 agents
    are skewed that way.
  - The cause is a rare run that the predictor expected to pass, that continued at the floor and
    failed. It lowers its task's estimate by up to 19. Most batches have no such run, so their
    estimate is a little high and their interval too narrow.
- **A higher floor shrinks the skew at its source.** At floor 0.1 no weight exceeds 10, and at
  0.2 none exceeds 5.
  - The worst agent rises from 90.0% to 92.0% and 93.4% under `standard`.
  - Under `balanced` it rises from 92.0% to 93.9% and 94.3%.
  - More runs continue, so each batch spends more tokens. But each estimate is steadier, and the
    interval is narrower.
- **The balanced design helps on 100 tasks too.**
  - At every floor it covers better than `standard`.
  - Its actual compute is lower: 44.8% against 48.9% at floor 0.05.
  - At floor 0.05 its interval is wider than `standard`'s (0.446 against 0.417). Its t quantile
    has only about 13 degrees of freedom (2.16). At floors 0.1 and 0.2 the widths are about
    equal.

### 2. Interval types (n = 100)

| Interval | Floor 0.05: coverage | Below 94% | Width | Compute, reported | Floor 0.2: coverage | Below 94% | Width | Compute, reported |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| normal (`standard`) | 93.8% / 90.0% | 17 | 0.417 | 44% | 94.5% / 93.4% | 3 | 0.276 | 59% |
| t (`standard`) | 94.0% / 90.2% | 17 | 0.423 | 45% | 94.8% / 93.7% | 2 | 0.279 | 60% |
| t, started df (`standard`) | 95.9% / 92.4% | 6 | 0.459 | 53% | 95.2% / 94.3% | 0 | 0.284 | 63% |
| bootstrap percentile (`standard`) | 91.9% / 88.9% | 37 | 0.413 | 43% | 94.0% / 93.2% | 17 | 0.274 | 58% |
| bootstrap-t (`standard`) | 90.3% / 87.6% | 35 | 0.475 | 56% | 93.9% / 93.0% | 21 | 0.283 | 62% |
| empirical Bernstein (`standard`) | 100.0% / 100.0% | 0 | 8.686 | 19612% | 100.0% / 100.0% | 0 | 2.276 | 4084% |
| betting (`standard`) | 100.0% / 100.0% | 0 | 2.778 | 2007% | 100.0% / 100.0% | 0 | 0.682 | 367% |
| proven t (`balanced`) | 95.3% / 92.0% | 7 | 0.446 | 50% | 95.0% / 94.3% | 0 | 0.277 | 59% |
| proven normal (`balanced`) | 93.2% / 90.0% | 25 | 0.405 | 41% | 94.3% / 93.5% | 12 | 0.269 | 56% |

- **Student t** with n − 1 degrees of freedom is almost the normal interval (1.98 instead of 1.96).
- **t with (runs started − 1) degrees of freedom** widens the interval by about 10% at floor 0.05.
  It lifts the average to 95.9%, but the worst agent only to 92.4%. The extra width goes to both
  sides, while the misses are on one.
- **The bootstrap does worse than the plain interval.** It can only resample the runs in the
  batch, and the rare run that would correct the estimate is usually not there. The bootstrap-t
  is less steady still, with about 15 started runs to learn from. (On textbook skewed data, such
  as lognormal samples of 20, the same code lifts coverage from 85% to 92%, as it should.)
- **Empirical Bernstein and betting always cover, but are useless at this size.** Both must allow
  for a run anywhere in [−19, 20] at floor 0.05. Betting adapts to the spread it sees. But it
  cannot stake much on any one run, because a run at the end of that range would ruin it.
- **At floor 0.2** the t with started df and `balanced`'s proven t both have no agent below 94%.
  The bootstrap is still the worst of the usable intervals.

### 3. A weight cap

The bias is averaged over the four batch sizes: the worst agent, and the mean size over agents.

| Design | Cap | Bias, worst agent | Bias, mean size | n = 100: coverage | Compute, actual | with the bias | n = 500: coverage |
| --- | --- | --- | --- | --- | --- | --- | --- |
| `standard`, floor 0.05 | none | 0.003 | 0.001 | 93.8% / 90.0% | 48.9% | 48.9% | 94.8% / 93.2% |
| `standard`, floor 0.05 | 15 | 0.010 | 0.002 | 93.7% / 89.9% | 46.2% | 46.2% | 94.7% / 92.5% |
| `standard`, floor 0.05 | 10 | 0.040 | 0.007 | 93.2% / 89.5% | 38.5% | 38.8% | 94.0% / 90.0% |
| `standard`, floor 0.05 | 5 | 0.217 | 0.040 | 87.0% / 47.9% | 18.0% | 24.5% | 71.6% / 1.8% |
| `standard`, floor 0.1 | none | 0.002 | 0.001 | 94.3% / 92.0% | 53.0% | 53.0% | 94.9% / 93.8% |
| `standard`, floor 0.1 | 5 | 0.085 | 0.016 | 93.0% / 85.4% | 35.7% | 37.8% | 90.8% / 65.8% |
| `balanced`, floor 0.05 | none | 0.003 | 0.001 | 95.3% / 92.0% | 44.8% | 44.8% | 95.1% / 93.7% |
| `balanced`, floor 0.05 | 15 | 0.007 | 0.002 | 95.3% / 91.9% | 42.2% | 42.2% | 95.0% / 93.5% |
| `balanced`, floor 0.05 | 10 | 0.040 | 0.008 | 95.3% / 91.8% | 35.1% | 35.5% | 94.6% / 92.3% |
| `balanced`, floor 0.05 | 5 | 0.226 | 0.041 | 92.1% / 27.1% | 16.1% | 23.5% | 74.7% / 0.0% |
| `balanced`, floor 0.1 | none | 0.002 | 0.001 | 95.2% / 93.9% | 48.7% | 48.7% | 95.2% / 94.5% |
| `balanced`, floor 0.1 | 5 | 0.089 | 0.016 | 95.1% / 87.8% | 32.4% | 35.2% | 91.3% / 37.1% |

- **The bias pulls scores towards the predictor's usual guess.** A capped run that continues
  below P = 1 / W counts less than it should, so the score keeps more of the predictor's guesses.
  - Weak agents come out too high: the 9%-solve agent by +0.04 at cap 10 and +0.22 at cap 5.
  - Strong agents come out too low, by up to 0.02 at cap 10 and 0.06 at cap 5.
  - Across agents, the bias at cap 10 correlates −0.84 with the solve rate.
- **The bias does not shrink with more tasks, but the interval does.** At cap 10 the worst agent
  covers 89.5% at n = 100 and 90.0% at n = 500. At cap 5 it covers 47.9% and 1.8%.
- **A cap does cut the noise.** At cap 10 the actual compute falls from 48.9% to 38.5% (38.8%
  with the squared bias). For the average agent that is a better estimate. For weak and strong
  agents it is a wrong one, with an interval that does not say so.
- **A cap of 15 changes little** (bias up to 0.01, coverage unchanged).

### 4. Finite-sample intervals

| Floor | n | Width: normal | Width: betting (coverage) | Width: Bernstein | Compute: normal | Compute: betting | Compute: Bernstein |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 0.05 | 100 | 0.417 | 2.778 (100.0%) | 8.686 | 44% | 2007% | 19612% |
| 0.05 | 500 | 0.195 | 0.603 (100.0%) | 1.892 | 48% | 473% | 4653% |
| 0.1 | 100 | 0.347 | 1.378 (100.0%) | 4.449 | 50% | 811% | 8452% |
| 0.1 | 500 | 0.159 | 0.316 (100.0%) | 1.018 | 52% | 213% | 2211% |
| 0.2 | 100 | 0.276 | 0.682 (100.0%) | 2.276 | 59% | 367% | 4084% |
| 0.2 | 500 | 0.124 | 0.177 (99.2%) | 0.557 | 60% | 123% | 1220% |

- Both intervals are valid for any number of tasks, and both always covered.
- Betting is about 3 times narrower than empirical Bernstein, but never close to the normal
  interval: 1.4 to 6.7 times its width. Its best case, floor 0.2 on 500 tasks, is 43% wider than
  the normal interval and needs 123% of full-run compute.
- They can check that a reported interval is not absurdly narrow. They cannot be the reported
  interval.

### 5. Batch size

Each cell gives the mean / worst-agent coverage, then the compute for the reported width. The
sizes 50, 200 and 500 have 2,000 replicates, where a worst agent near 93.9% is what chance alone
gives.

| Setting | n = 50 | n = 100 | n = 200 | n = 500 |
| --- | --- | --- | --- | --- |
| `standard`, floor 0.05, normal (default) | 92.7% / 87.4%; 41% | 93.8% / 90.0%; 44% | 94.3% / 91.7%; 46% | 94.8% / 93.2%; 48% |
| `standard`, floor 0.05, t, started df | 97.5% / 93.9%; 70% | 95.9% / 92.4%; 53% | 95.3% / 92.9%; 50% | 95.2% / 93.4%; 49% |
| `standard`, floor 0.1, normal | 93.6% / 90.5%; 48% | 94.3% / 92.0%; 50% | 94.7% / 93.1%; 52% | 94.9% / 93.8%; 52% |
| `standard`, floor 0.2, normal | 94.2% / 92.8%; 58% | 94.5% / 93.4%; 59% | 94.9% / 94.0%; 60% | 95.0% / 93.9%; 60% |
| `standard`, floor 0.2, t, started df | 95.6% / 94.1%; 66% | 95.2% / 94.3%; 63% | 95.2% / 94.5%; 61% | 95.1% / 94.0%; 61% |
| `balanced`, floor 0.05, proven t | 95.9% / 91.1%; 58% | 95.3% / 92.0%; 50% | 95.3% / 92.6%; 47% | 95.1% / 93.7%; 45% |
| **`balanced`, floor 0.1, proven t** | 95.6% / 92.7%; 57% | **95.2% / 93.9%; 53%** | 95.2% / 93.6%; 51% | 95.2% / 94.5%; 49% |
| `balanced`, floor 0.2, proven t | 95.2% / 93.3%; 62% | 95.0% / 94.3%; 59% | 95.1% / 93.5%; 58% | 95.3% / 94.1%; 57% |

- **The default's worst agent improves with size**: 87.4%, 90.0%, 91.7%, then 93.2% at 500 tasks.
  The problem is worst on small batches but mild even at 500.
- **`balanced` at floor 0.1** holds about 94% for the worst agent from 100 tasks up (93.6% at
  n = 200 is within chance). On 50 tasks it does not: pooled over 8,000 replicates its worst
  agent is 92.7%, with 4 agents below 94%. There, floor 0.2 is needed. `balanced` then gives
  94.0% for the worst agent (62% compute), and `standard` with t (started df) gives 94.0% (66%).
- **`balanced` against `standard` at floor 0.05.** For the reported width, `balanced` breaks even
  at about 200 tasks (47% against 46%) and is cheaper at 500 (45% against 48%). The README
  guessed a break-even at 150 to 250 tasks, and that holds. But on 50 and 100 tasks the cheaper
  `standard` interval is the one that under-covers. In actual compute `balanced` is cheaper at
  every size (about 0.91 times).

### 6. Estimates far from the truth

How often the estimate lands more than 0.25 from the truth, as the mean over agents / the worst
agent:

| Setting | n = 50 | n = 100 | n = 200 |
| --- | --- | --- | --- |
| `standard`, floor 0.05 (default) | 11.2% / 35.3% | 3.5% / 18.4% | 0.5% / 4.9% |
| `standard`, floor 0.1 | 5.6% / 22.2% | 1.0% / 8.6% | 0.1% / 1.4% |
| `standard`, floor 0.2 | 1.8% / 11.2% | 0.2% / 2.2% | 0.0% / 0.1% |
| `balanced`, floor 0.05 | 10.1% / 19.4% | 2.6% / 6.0% | 0.2% / 0.8% |
| `balanced`, floor 0.1 | 4.8% / 9.6% | 0.7% / 2.0% | 0.0% / 0.1% |
| `balanced`, floor 0.2 | 1.2% / 3.5% | 0.1% / 0.3% | 0.0% / 0.0% |

- On 100 tasks the default is that far off in 3.5% of batches on average. For the weakest agent
  (9% solved) it is 18.4%. The scout-seeded live run (0.608 against 0.343) was such a batch.
- With `balanced` at floor 0.1 it is 0.7% on average and 2.0% for the weakest agent.

## Recommendation

**For batches of about 100 tasks, use the `balanced` design at floor 0.1, with κ retuned for
that floor (0.600), and keep its interval (the proven variance with a t quantile).**

| n = 100 | Default (`standard`, floor 0.05) | Recommended (`balanced`, floor 0.1) |
| --- | --- | --- |
| Coverage, mean / worst agent | 93.8% / 90.0% | 95.2% / 93.9% |
| Agents below 94% | 17 of 37 | 1 of 37, at 93.9% |
| Worst agent, both draws pooled (12,000 replicates) | 89.6% (17 below 94%) | 93.9% (2 below 94%, by 0.1 point) |
| Width | 0.417 | 0.357 |
| Tokens (share of full runs) | 8.6% | 13.9% |
| Compute for the reported width | 44.0% | 52.8% (×1.20 per agent) |
| Actual compute | 48.9% | 48.7% (×1.00) |
| Off by > 0.25, mean / worst agent | 3.5% / 18.4% | 0.7% / 2.0% |

- **The cost.** A batch spends 1.6 times the tokens and reports a 14% narrower interval.
  - For the reported width, that is 20% more compute than the default claims.
  - For the real precision, it is the same.
  - The weak agents gain most. The two agents that solve under 30% need 0.59 times the actual
    compute; the 9%-solve agent falls from 3.06 to 1.50 times full-run compute.
  - Agents that solve more than half the tasks pay about the same: 7% more for 50–65% solved,
    1% more above that, and 14% at most.
- **Why not the others.**
  - `balanced` at floor 0.05 is cheaper (49.8%) but leaves 7 agents below 94% (worst 92.0%).
  - `standard` at floor 0.1 with t (started df) costs more (56.3%) and still leaves 3 agents
    below 94% (worst 93.4%).
  - `standard` at floor 0.2 with t (started df) holds every agent above 94% (worst 94.3%), but
    costs 62.6%.
- **If "about 94%" must mean at least 94% for every agent**, use `balanced` at floor 0.2. Its
  worst agent is 94.3% on both draws. It costs 59.2% (×1.35 against the default, 12% more than
  floor 0.1) and spends 26% of the tokens. This is a choice for the user.
- **On 50 tasks** use floor 0.2 in any case. With `balanced`, the worst agent is 94.0% (pooled
  over 8,000 replicates) for 62% compute; the default gives 87.0% for 41%.

### How to adopt it (not done here)

- `runtime.py` reads the floor and κ from `meta.json`. `export.py` writes floor 0.05 and the κ
  tuned at 0.05. A small-batch runtime needs `"floor": 0.1` and `"kappa": 0.6004` (from
  `small_batch_kappas.csv`). This could be a `--floor` option of `export.py` that retunes κ.
- `design="balanced"` already exists. `balanced` needs the task list before the first run, and
  every planned run ended before the result.
- The README says `standard` is "probably the better choice for small batches". On 100 tasks
  `standard`'s interval is narrower because it under-covers, so that advice should change.

## Check on fresh draws

The same simulation was run again at n = 50 and 100 with every random stream moved
(`--seed 1`), 6,000 replicates at each size and the cheaper intervals only. Mean coverage and
compute agree with the first run to 0.1 point. The worst agent moves by up to 0.9 points, as
chance allows. The last column pools both runs for each agent.

| n = 100 | First run: mean / worst | Fresh draws: mean / worst | Pooled (12,000): worst, agents below 94% | Compute, reported |
| --- | --- | --- | --- | --- |
| `standard`, floor 0.05, normal (default) | 93.8% / 90.0% | 93.7% / 89.1% | 89.6%, 17 | 44.0% |
| `balanced`, floor 0.05, proven t | 95.3% / 92.0% | 95.3% / 91.9% | 92.1%, 6 | 49.8% |
| **`balanced`, floor 0.1, proven t** | 95.2% / 93.9% | 95.2% / 93.7% | **93.9%, 2** | **52.8%** |
| `balanced`, floor 0.2, proven t | 95.0% / 94.3% | 95.1% / 94.2% | 94.3%, 0 | 59.2% |
| `standard`, floor 0.1, t, started df | 95.6% / 93.4% | 95.5% / 92.8% | 93.1%, 3 | 56.3% |
| `standard`, floor 0.2, t, started df | 95.2% / 94.3% | 95.2% / 94.1% | 94.2%, 0 | 62.6% |

| n = 50 | First run (2,000): mean / worst | Fresh draws (6,000): mean / worst | Pooled (8,000): worst, agents below 94% | Compute, reported |
| --- | --- | --- | --- | --- |
| `standard`, floor 0.05, normal (default) | 92.7% / 87.4% | 92.7% / 86.9% | 87.0%, 22 | 41% |
| `balanced`, floor 0.1, proven t | 95.6% / 92.7% | 95.6% / 92.6% | 92.7%, 4 | 57% |
| `balanced`, floor 0.2, proven t | 95.2% / 93.3% | 95.1% / 94.2% | 94.0%, 1 | 62% |
| `standard`, floor 0.2, t, started df | 95.6% / 94.1% | 95.5% / 93.9% | 94.0%, 1 | 66% |

- With 12,000 replicates, an exact 95% interval would show a worst agent of about 94.6%. So the
  two agents at 93.9% under `balanced` at floor 0.1 (glm-4.5 and gpt-5-mini) really are about one
  point short of 95%; it is not chance.
- They are the same mid-strength agents that fare worst under every setting.
- The conclusion stands: floor 0.1 with `balanced` reaches about 94% on 100 tasks, and floor 0.2
  clears 94% for every agent on 100 tasks and reaches about 94% on 50.

## What it means

1. **On small batches the problem is skew, not the size of the variance estimate.** The misses
   are one-sided. Widening the interval on both sides (t quantiles) mostly over-covers agents that
   were fine. The bootstrap cannot see the rare runs that cause the skew.
2. **The fix is at the source: a higher floor.** It bounds how much one run can count. The
   balanced design then pays for most of the higher floor, because it removes the luck in how
   many runs start.
3. **Biased fixes do not work here.** A weight cap makes the score lean towards the predictor,
   most of all for the agents the predictor misjudges. Those are the agents whose score matters
   most.
4. **Intervals valid for any n exist, but they are far too wide.** Betting is 1.4 to 6.7 times
   the normal interval's width here, and empirical Bernstein 4.5 to 21 times.

## Caveats

- **Replay, not live.** Logged runs with held-out predictions. The live harness adds calibration
  and new tasks.
- **Population target.** Tasks are drawn with replacement, and the target is the agent's rate on
  all 500 tasks. The live checks compare with the batch's own full runs. Against that target
  every interval covers more, because the task-sampling part of the interval no longer applies.
  On 100 tasks the default covers it 96.3% on average (91.8% for the worst agent), and the
  recommended setting 98.3% (96.3%).
- **The t quantiles are rules of thumb.** Neither the `balanced` interval's degrees of freedom nor
  "t, started df" has a small-sample proof. Theorem B4 is about many strata, and n = 100 has 2.
  Only the finite-sample intervals are proven at this size, and they are too wide.
- **κ is tuned for the `standard` design's compute** and used for both designs, as in the runtime.
- **The simulated `balanced` policy is `balanced.py`'s.** It caps each run's running minimum at
  its stratum's P_1, while the runtime starts the running minimum there (THEORY_BALANCED.md,
  Section 6). The theorem covers both; the numbers are for the simulated one.
- **"Worst agent" carries chance.** At n = 100 an exact 95% interval would show about 94.4% for its
  worst agent. At the other sizes it would show about 93.9%.
- **The worst agents are of one kind.** Under the default they are mid-strength agents whose
  misses come from runs the predictor expected to pass. A floor that rises only for confident
  predictions (the "weight window" in the README's literature list) might give the same coverage
  for fewer tokens. It was not tested. Neither were floors between 0.1 and 0.2.
- **Paired A/B differences were not simulated.** In the live A/B run, the compressed arm's paired
  interval missed its full-run difference. The same skew applies to differences of two arms, but
  no number here is about them.
- **At n = 50 the `balanced` design is a single stratum.**

## Reproduce

```bash
python predictor/small_batch.py        # everything: 37 agents, 4 sizes, 2 workers, about 65 minutes
python predictor/small_batch.py --sizes 50,100 --replicates 50:6000,100:6000 \
    --seed 1 --skip-slow --name small_batch_seed1           # fresh draws, about 20 minutes
python predictor/small_batch.py --summary-only              # the summary again from small_batch.csv
pytest tests/test_small_batch.py
```
