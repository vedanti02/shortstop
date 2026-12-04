# Early stopping for coding-agent evaluation: the experiments and their results

This note lists every experiment on PR #9's branch in plain language. For
each one it gives the question, what was done, the result and what it means. It also summarizes
Vedanti's related experiments (PR #10) and the literature we checked. The full tables, protocols and
commands are in [NEW_TASKS.md](NEW_TASKS.md), and the method itself is in [README.md](README.md).

## The idea in one example

We want an agent's score: the share of benchmark tasks it solves. Finishing every run is expensive,
so a predictor guesses each run's chance of success, before the first step and again after each one.
After every step a weighted coin decides whether the run continues.
- **If the run stops,** the estimate is the current guess.
- **If it continues,** the change in the guess is added, divided by the chance of continuing, to
  make up for the runs that stopped.

For example, say the predictor says 0.7 and the coin continues the run with probability 0.5:

| What happens | Estimate for this task |
| --- | --- |
| stop now | 0.7 |
| continue, and the run succeeds | 0.7 + (1 − 0.7) / 0.5 = 1.3 |
| continue, and the run fails | 0.7 + (0 − 0.7) / 0.5 = −0.7 |

Averaged over the coin, a run that would succeed gets ½ × 0.7 + ½ × 1.3 = 1. A run that would fail
gets ½ × 0.7 + ½ × (−0.7) = 0. Single estimates look odd, but their average over the tasks is the
true score, with an honest 95% interval. This is the "Russian roulette" or randomized-truncation
estimator.

Two numbers judge every experiment below:
- **Compute.** This is variance × cost relative to finishing every run, for the same interval
  width: 100% means no saving and lower is better. It is a geometric mean over the scored agents
  unless stated.
- **Coverage.** This is how often the 95% interval contains the true score; it should be about 95%.

The better the predictor, the more runs can stop early, so almost every experiment asks one
question: **what information makes the predictor good?**

## Everything at a glance

| # | Experiment | Question | Answer | Key number | NEW_TASKS |
| --- | --- | --- | --- | --- | --- |
| A1 | Cold-start curve | How much do earlier runs of the tasks matter? | Everything: no earlier runs, no saving | 100% → 56% with ~30 earlier agents | 1 |
| A2 | Vedanti's warm start, held out | Does her curve hold for new tasks? | Yes once tasks are known; her k = 0 is not a new benchmark | 79% (hers) vs 100% (held out) | 15 |
| A3 | Repeatability | Why does one earlier run help some agents more? | Repeatable agents | runs agree 90% (Nebius) vs 77% (Qwen) | 15 |
| A4 | IRT check | Does IRT beat the plain solve rate? | No, on known tasks | Spearman 0.999; +0.0004 AUC | 17 |
| B1 | Difficulty from the task | Can task features replace earlier runs? | No | AUC 0.64 → 0.70, ~no saving | 3 |
| B2 | LLM ratings and embeddings | Can an LLM judge difficulty? | No | AUC 0.69–0.72, no saving | 7 |
| B3 | Jev reads the task | Can a decision model judge difficulty? | A little | 96.6%; 93.6% with a trained head | 13, 14 |
| B4 | Scouts | Can a few cheap agents seed a new benchmark? | Yes | 3 scouts → 66% | 2 |
| B5 | Earlier run of a related agent | Is an earlier arm of the same model a good seed? | Yes, the best | 64% (earlier arm), 58% with 3 agents | 4 |
| B6 | SWE-rebench cold start | Does A1 hold on another benchmark? | Yes | 100% → 54–65% | 9 |
| C1 | Recalibration | Does fitting the predictor to the agent help? | Yes, a lot | 14–24% more saving | 8 |
| C2 | Strength learned during the batch | Can calibration be learned on the fly (TITRATE's idea)? | As insurance on big batches | worst agent 4.4× → 0.8× | 16 |
| D1 | Hidden tests mid-run | Do mid-run test results help? | No, they come too late | 57.8% vs 58.1% | 5 |
| D2 | Reading the agent's code | Does judging the diff help? | No, too late | Jev AUC 0.87, no saving | 10, 13 |
| D3 | Jev reads the agent's messages | Is there an early signal in the messages? | Yes, but it costs more than it saves | 57.8% → 54.4%, 62.1% counted | 14 |
| D4 | Midway restarts | Is restarting from the middle cheaper than rerunning? | No | costs 81% of a fresh run | 6 |
| E1 | Prompt caching | Does caching stack with early stopping? | Yes | run cost ~16% | 12 |
| F1 | Live scout-seeded runs | Does it work live on new tasks? | Yes, all intervals cover | 6–12% of tokens | 11, 15 |
| F2 | Live A/B warm start | Does Vedanti's warm start work live? | Yes, with tighter intervals | 8–12% of tokens | 15 |

## A. Where the savings come from

### A1. The cold-start curve

- **Question.** Every earlier result was for a new agent on known tasks: 36 other agents had already
  run every task. What if the tasks are new too?
- **What we did.** The 37 SWE-bench Verified agents were replayed with both the agent and its tasks
  held out (5 agent folds × 5 repository folds). The predictor sees the solve rate from k earlier
  agents.
- **Result.** Coverage stays about 95% everywhere.

  | Earlier agents | 0 | 1 | 2 | 3 | 10 | ~30 | known tasks |
  | --- | --- | --- | --- | --- | --- | --- | --- |
  | Compute | 100% | 86% | 72% | 69% | 60% | 56% | 54% |

  After one earlier agent passed a task, a new agent passes it 81% of the time; after it failed,
  27%.
- **Takeaway.** Early stopping only saves once a benchmark's tasks have been run before. With none,
  it costs the same as full runs, and the worst agent costs 103%, so it fails safe. On public
  benchmarks with per-task leaderboard results, the earlier runs already exist.
- **Code.** `new_tasks.py`.

### A2. Vedanti's warm start, and the held-out version

- **Question.** Vedanti's PR #10 measures the same lever ("task history"). Does it agree?
- **Result.**

  | Earlier runs per task | 0 | 1 | 3 | 10 | all |
  | --- | --- | --- | --- | --- | --- |
  | Vedanti, tasks in training | 78.7% | 70.0% | 65.6% | 57.3% | 54.2% |
  | A1, tasks held out | 99.6% | 86% | 69% | 60% | 56% (known 53.8%) |

- **Why they differ at k = 0.** Her model trains on the other agents' runs of the same 500 tasks.
  Three features are fixed per task (the reference fix's lines, its files, the number of tests to
  flip) and sort the tasks into 167 groups, so the model partly learns each task's difficulty anyway.
  Section 9 found the same effect on SWE-rebench.
- **Takeaway.** Both say the savings come from earlier runs. For a benchmark nobody has run, use the
  held-out curve, which starts at about 100%.

### A3. How repeatable an agent is

- **Question.** One earlier run of the same agent brings Vedanti's Nebius runs to 40–47%, but our
  Qwen arms only to 64–71%. Why?
- **Result.** Two runs of the same task agree this often:

  | Agent | Two runs agree | By chance alone | Same result on every run |
  | --- | --- | --- | --- |
  | Nebius OpenHands, Qwen3-Coder-480B (6,282 tasks) | 89.8% | 50.1% | 72.3% |
  | Our Qwen3-Coder-30B baseline (100 tasks, 2 runs) | 77.0% | 53.6% | 77.0% |

- **Takeaway.** One earlier run is a near answer for a repeatable agent. Ours flips about one task
  in four between runs.
- **Code.** `repeatability.py`.

### A4. Does item response theory add anything?

- **Question.** IRT (used by tinyBenchmarks and TITRATE) models each task's difficulty and each
  agent's ability. Does it beat the plain solve rate?
- **Result.** On 37 agents × 500 tasks:
  - Rasch difficulty ranks tasks like the solve rate (Spearman 0.999).
  - Predicting a held-out agent's results gives AUC 0.9205 with the solve rate.
  - A 2PL model with the agent's ability estimated from 25 of its runs gives 0.9205; with its exact
    ability, 0.9216.
- **Takeaway.** When every agent ran every task, the solve rate already carries everything Rasch
  uses. Our calibration shift (C1) is IRT's ability in another form. IRT's remaining uses:
  - learning the agent's strength on the fly (C2);
  - a starting guess for brand-new tasks (B1–B3);
  - choosing which tasks to run.
- **Code.** `irt_check.py`.

## B. A benchmark nobody has run

### B1. Guessing difficulty from the task

- **What we did.** 26 task features were built from the issue, the reference fix, the tests and
  hints, plus SWE-bench Verified's human difficulty labels. A regression turns them into a first
  guess.
- **Result.** The first guess improves from AUC 0.64 to 0.70, but compute stays about 100% (97% with
  online correction). The human time-to-fix labels do no better than the patch size.
- **Takeaway.** Knowing what a task looks like is not knowing how agents do on it.
- **Code.** `task_features.py`, `new_tasks.py --task-cols`.

### B2. Asking an LLM how hard a task is

- **What we did.** Qwen3-Coder-30B and Qwen3-32B rated each task, both plainly and G-Eval style.
  Qwen3-8B and Qwen3-32B embeddings were used in the manner of Ge et al.
- **Result.** AUC 0.69–0.72, the same as the hand-made features, with no saving on brand-new tasks.
  Ratings on Verified may partly be memory, since the issues and fixes are public.
- **Code.** `llm_difficulty.py`, `llm_embed.py`, `babel_llm.sh`.

### B3. Jev reads the task

- **What we did.** JEV-27B is a one-pass decision model: a frozen Qwen with a small calibrated head,
  run offline on Babel. It was asked whether an agent will resolve the issue, given the issue and
  the reference fix. A head of our own was then trained on the states Jev's head reads.
- **Result.**

  | Brand-new tasks | Compute |
  | --- | --- |
  | Jev's answers (AUC 0.75; 0.66 from the issue alone) | 96.6% (median 90%) |
  | + a head trained on its states | 93.6% |
  | + the hand-made features | 92.0% |
  | One cheap scout, for scale | 76.7% |
  | One cheap scout + Jev | 74.7% |

- **Takeaway.** It is the first task reader that saves anything on brand-new tasks, but far less
  than one scout. It adds 2 points to one scout and nothing to three.
- **Code.** `jev_judge.py`.

### B4. Scouts

- **Question.** If no one has run a benchmark, can we seed it cheaply?
- **What we did.** Fixed scout agents run every task first, and later agents use their results.
- **Result.**

  | Scouts | 1 | 3 |
  | --- | --- | --- |
  | Cheapest competent (gpt-5, gpt-5-mini, gpt-5.2; 60–69% solved) | 76.7% | 65.8% |
  | Strongest | 77.4% | 69.8% |
  | Random | 82.5% | 68.9% |
  | Weakest (9–35% solved) | 104.0% | 87.7% |

- **Takeaway.** Use cheap but competent scouts; weak ones fail everything and say little. Their
  cost is paid once: three scouts pay for themselves from the third agent evaluated.
- **Code.** `new_tasks.py --scouts`.

### B5. An earlier run of a related agent

- **What we did.** Rishi's four tool A/B arms of Qwen3-Coder-30B (baseline, tool descriptions,
  search, compressed output) were used on 100 tasks the predictor never saw, plus a second baseline
  run. The task history comes from another arm's run.
- **Result.**

  | Earlier results on the same tasks | Compute |
  | --- | --- |
  | none (recalibrated only) | 94.5% |
  | 1 random earlier agent | 75.8% |
  | 3 random earlier agents | 67.3% |
  | one run of the same arm | 71.2% |
  | **one run of the arm that comes first** (baseline before a variant) | **63.9%** |
  | that run + 3 random agents | 58.1% |
  | all 37 agents | 55.3% |

- **Takeaway.** In an A/B test the baseline arm is the best seed for its variants, even with
  different tools.
- **Code.** `related_runs.py`.

### B6. The cold-start curve on SWE-rebench

- **What we did.** A1 was repeated on the SWE-rebench leaderboard: 36 configurations, 110 tasks and
  5 runs each.
- **Result.** 100% with no earlier runs, 75.6% with 1, 63.4% with 3 and 53.7% with all, on the 34
  configurations without static task columns. The pattern matches Verified.
- **Lesson.** With few training tasks, the model recognizes tasks by their fixed columns (patch
  lines, files, tests to flip) and ignores the earlier results. Dropping those columns fixes it.
  This is the same effect as in A2.
- **Code.** `new_tasks_rebench.py`.

## C. Learning about the agent

### C1. Recalibrating the predictor to the new agent

- **Question.** The predictor learned from 37 leaderboard agents. Does adjusting it to the new
  agent, using some of that agent's own results, help?
- **Result.** It saves another 14–24% of compute on top of the earlier agents and helps 35 of 37
  agents. For example, with 10 earlier agents, compute falls from 60.1% to 50.9% with 10% of the
  agent's tasks. It holds on SWE-rebench. For the one model present in both datasets, calibrating
  with the other benchmark's results did worse than not calibrating. Weighting earlier agents by
  resemblance adds only about 1%.
- **Code.** `similar_agents.py`, `similar_agents_early.py`, `similar_agents_general.py`.

### C2. Learning the agent's strength during the batch (TITRATE's idea)

- **Question.** C1 and the live runs need some earlier results of the agent. Can its strength
  instead be learned as its runs finish, the way TITRATE estimates ability?
- **What we did.** Tasks run in random order. Before each task, the agent's ability (a logit shift
  of the predictor) is refitted from the runs finished so far. Each finished run is weighted by one
  over its chance of finishing, with a mild prior. The shift is fixed before each task starts, so
  the estimate stays unbiased: the measured bias is at most 0.002.
- **Result.**

  | Setting | No calibration | Calibrated from an earlier run | **Learned live** | Perfect shift (bound) |
  | --- | --- | --- | --- | --- |
  | 37 agents, 500 known tasks | 51.3% (worst 4.4×) | — | **46.3%** (worst 0.78×) | 43.0% |
  | 34 agents, 500 new tasks, 3 scouts | 66.6% (worst 4.1×) | — | **60.2%** (worst 0.83×) | 56.1% |
  | Qwen, 100 tasks, scout-seeded | 108% | 62.1% | **82.3%** | 55.5% |
  | Qwen, 100 tasks, known tasks | 115% | 57.7% | **80.8%** | 50.9% |

  The worst agent's cost is given relative to full runs.
- **Takeaway.**
  - On big batches it is insurance: no agent costs more than full runs any more. A typical agent
    stays the same (cheaper for 18 of 37).
  - On 100 tasks it gets halfway; an earlier run is better.
  - TITRATE's "finish the first tasks to learn faster" never pays.
  - Starting from an earlier run and updating adds about 1 point.
  - Coverage dips to 90–93% while the strength is learned, which needs a fix before live use.
- **Code.** `online_calibration.py`.

## D. Signals from inside the run

### D1. The hidden tests, run mid-run

- **What we did.** Our Qwen3-Coder-30B agent was run live on 100 Verified tasks (34 resolved), and
  every step's code was graded with the hidden tests: 751 versions.
- **Result.** A passing version settles about 67% of the way into a run. The gain on known tasks
  was seed luck: over 20 fold seeds, compute is 57.8% with the tests against 58.1% without. There is
  no gain on new tasks. Runs that end up passing hold only 18% of the tokens, so the most any
  mid-run signal could save here is about 8%. Vedanti's larger replay (PR #10) agrees: fixes land
  late.
- **Code.** `probes.py`, `probe_gain.py`.

### D2. Reading the agent's code

- **What we did.** Two readers judged the agent's diff: hand-made features comparing it with the
  reference fix, and Jev judging it directly.
- **Result.** Jev agrees with the hidden tests' grade at AUC 0.87 (0.91 when shown the reference),
  and judging the final diff foretells the outcome at 0.84. Neither saves compute mid-run: as with
  D1, the verdict comes too late.
- **Code.** `code_reader.py`, `jev_judge.py`.

### D3. Jev reads the agent's messages

- **What we did.** At every step of 99 Qwen runs, Jev was asked "is the agent on track?" and "has
  it found the code the reference fix changes?".
- **Result.** "On track?" foretells the outcome at AUC 0.72 after 10% of a run. It cuts known-task
  compute from 57.8% to 54.4%, beating a placebo in 20 of 20 seeds. But Jev's prompts add 13% to
  the agent's tokens, and counting them, compute is 62.1%. Asking every 5th or 10th step loses the
  gain.
- **Takeaway.** This is the first mid-run signal that helps. It pays only if a Jev token costs less
  than about 0.44 of an agent token. One lead needs other runs to confirm it: "found the code?"
  asked every 10th step gave new tasks 79.9%.
- **Code.** `jev_judge.py progress`.

### D4. Midway restarts

- **What we did.** There were 180 restarts of runs from their start, 25%, 50% and 75% points.
- **Result.** Restarts agree with the original run 77–85% of the time. A restart from halfway costs
  81% of a fresh run, because the second half holds most of the tokens, and it is worth about 57% of
  a fresh rerun's new information.
- **Takeaway.** Restarting is not a saving, though it shows a run's outcome is mostly decided by
  its halfway point.
- **Code.** `restarts.py`.

## E. Cost outside the estimator

### E1. Prompt caching

- **Result.** About 94% of a run's tokens re-read earlier steps. Caching them cuts a run's cost to
  about 16% at a typical cache price, and early stopping saves about as much on top.
- **Code.** `cache_cost.py`.

## F. Live runs

All live runs use Qwen3-Coder-30B with mini-swe-agent on Modal, with stopping in the loop, on tasks
0–100. The truth is each arm's earlier full run.

### F1. Seeded only by scouts

The predictor never saw these tasks. All it knows is how three scouts did on each one, plus one
calibration shift from the baseline arm.

| Seed | Estimate (95% interval) | True | Share of full-run tokens |
| --- | --- | --- | --- |
| 0 (Dec 3) | 0.344 (0.14–0.55) | 0.343 | 6.1% |
| 1 | 0.333 (0.06–0.61) | 0.343 | 11.9% |
| 2 | 0.608 (0.19–1.03) | 0.343 | 6.3% |

All three cover. Seed 2 is high because of one surprise: a task the predictor gave 2% continued at
the 5% floor and resolved, so it counts about 20 times. That is how an unbiased estimator pays for
being cheap; a weight cap or the balanced design would steady single runs.

### F2. Warm-started by the agent's own earlier run (Vedanti's warm start, live)

The predictor's only knowledge of the tasks is how the baseline arm did on each one in its full
run. It trained on the other 400 tasks.
- **Replay first.** Replaying the Qwen variant runs through it needs **59.7%** of full-run compute,
  against 67.3% for three scouts and 63.0% for all 37 agents' rates. Its step-0 AUC is 0.86.
- **Live.**

  | Arm | Estimate (95% interval) | True | Share of full-run tokens |
  | --- | --- | --- | --- |
  | search | 0.364 (0.14–0.59) | 0.343 | 11.6% |
  | compressed | 0.260 (0.07–0.46) | 0.320 | 7.8% |

- **Takeaway.** Both intervals cover, and they are tighter than the scout runs' at similar token
  use. In an A/B test, the baseline's full run is enough to evaluate each variant with about a tenth
  of the tokens. 100 tasks are not enough to rank arms 2 points apart.

### F3. The Modal outage on Dec 4

From 17:20 UTC, every task sandbox failed to start. opentelemetry-api 1.46.0, released then, broke
the fastapi version inside the swe-rex server. `run_arm_pinned.py` pins the older version, and the
affected run was rerun cleanly. The earlier runs were unaffected. The harness still needs a lasting
fix. Details are in [results/live_warm_start.md](results/live_warm_start.md).

## G. Vedanti's experiments (PR #10), for reference

| Experiment | Result |
| --- | --- |
| Stopping inside a run vs deciding up front (PPI, active PPI, stratified active PPI) | 45.3% vs 47.8% for the best up-front method; cheaper on 29 of 37 agents |
| Warm start from other agents' solve rates | 79% (k = 0, tasks in training) → 54% (k = 36); see A2 |
| Warm start from the same agent's earlier runs (Nebius OpenHands) | 111–133% → 40–47% with one run → 22–30% with ten; see A3 |
| Burn-in (run the first tasks in full, refit) | No help on OpenHands, where the predictor has no signal |
| 200 new live Verified tasks (OpenHands) | About half of full-run compute in replay; 5 live stop runs all cover 0.477 with 9–12% of tokens |
| Another agent's solve rates on SWE-rebench | AUC 0.53 → 0.79; 84–87% with calibration, over 150% without |
| Mid-run test check | Fixes land late; saves 0–3 points |

## H. What the literature says

A survey of about 65 sources covered IRT, tinyBenchmarks, agent benchmarks and estimation. The full
review is [LITERATURE.md](LITERATURE.md).
- **IRT and tinyBenchmarks.** These run about 100 chosen tasks and fill in the rest from an IRT
  model. They are about 2 points off for models like those they were fitted on, and give no
  intervals. For a model stronger than all of those, they do 5–16% worse than random sampling (Zhang,
  Dorner & Hardt, 2025). Only "random sample plus a prediction-based correction", the family our
  estimator belongs to, stays ahead.
- **TITRATE (ICLR 2027 submission, under review).** It fits a regularized 2PL to past agents, picks
  whole tasks by information, and fills in the rest. It lands within ±4 points for 91–97% of agents
  using 112 of Verified's 500 tasks. For newer or stronger agents that share drops to 82–88%, its
  randomized fix needs about twice the tasks, and it never stops a run early.
- **Agent benchmarks.** Two Oct 2026 papers find early run signals near chance once task difficulty
  is known, which matches D1–D3. OpenAI found at least 16% of Verified tasks flawed and stopped
  reporting it.
- **Our estimator** is a known construction (the Rhee–Glynn coupled sum). The survey found no work
  that combines random within-run stopping with reweighting for agents.

## What it all means

1. **The savings come from knowing the tasks before the batch.** That knowledge can come from other
   agents' results, a few cheap scouts, or, best of all, an earlier run of the same agent. A
   benchmark nobody has run needs seeding once.
2. **Knowing the agent's strength comes second.** Calibrating to the agent adds 14–24%. When nothing
   about the agent is known, learning its strength during the batch is insurance on large batches.
3. **Reading the task text or watching the run helps little.** Mid-run signals arrive too late, and
   the one that arrives early (Jev reading messages) costs more than it saves.
4. **It works live.** Five live runs on tasks the predictor never saw all covered the truth with
   6–12% of the tokens.

## Open questions

- Learned calibration in the live plug-in, with its coverage dip fixed (C2).
- More live runs per setup, to measure compute live, and a paired A/B comparison across arms (F2).
- A weight cap or the balanced design, against single surprises (F1).
- A cheaper progress reader, and confirming "found the code?" on other runs (D3).
- A lasting harness fix for the Dec 4 break (F3).

## Where everything is

- **Write-ups.**
  - [NEW_TASKS.md](NEW_TASKS.md): sections 1–17, with full tables and the commands to reproduce
    them.
  - [results/live_seeded_search.md](results/live_seeded_search.md): the Dec 3 live run.
  - [results/live_warm_start.md](results/live_warm_start.md): the Dec 4 live runs and the outage.
  - [LITERATURE.md](LITERATURE.md): the literature review on IRT, tinyBenchmarks, TITRATE and
    estimation.
- **Scripts** (`predictor/`). `new_tasks.py`, `task_features.py`, `related_runs.py`, `probes.py`,
  `probe_gain.py`, `restarts.py`, `llm_difficulty.py`, `llm_embed.py`, `babel_llm.sh`,
  `similar_agents*.py`, `new_tasks_rebench.py`, `code_reader.py`, `seeded_runtime.py`,
  `cache_cost.py`, `jev_judge.py`, `seeded_baseline_runtime.py`, `online_calibration.py`,
  `irt_check.py`, `repeatability.py`, `run_arm_pinned.py`.
- **Results.** The CSVs in `predictor/results/` that each script writes.
- **Run data** (`data/`) is not in the repository; NEW_TASKS.md lists the commands that produce it.
