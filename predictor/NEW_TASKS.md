# Early stopping on new tasks

Everything in [README.md](README.md) measures a **new agent on known tasks**. The scored agent is
held out, but the other 36 agents have already run each of its 500 tasks, and the predictor uses
how often they solved each one. This note asks what happens when the tasks are new too, and what
brings the saving back.

Compute is Vedanti's metric as in the README: variance × cost of the estimate relative to finishing
every run, for the same error-bar width (lower is better; 100% means no saving). It is the
tracking policy, as a geometric mean over the scored agents, unless a section says otherwise.
Coverage is how often the 95% interval contains the true resolve rate.

## In short

- **The saving comes from earlier runs of the same tasks.** With none, early stopping saves
  nothing (100% of full-run compute). One earlier agent brings it to 86%, two to 72%, three to 69%,
  ten to 60% and about 30 to 56%, close to the 54% on known tasks. The error bars stay valid (about
  95% coverage) in every case. On brand-new tasks the worst agent costs 103%, so the method fails
  safe.
- **Earlier agents only need to have run a task, not solved it.** After one earlier agent passed a
  task, a new agent passes it 81% of the time; after it failed, 27%.
- **Nothing about the task itself replaces them.** A difficulty guess from the issue, the
  reference fix, the tests and SWE-bench Verified's human labels improves the first guess (AUC 0.64
  to 0.70) but saves nothing. Neither does the agent's strength by repository, running the hidden
  tests mid-run (no reliable gain even on known tasks), or restarting runs from the middle.
- **What brings the saving back on a benchmark nobody has run:**
  - Seed it once with a few cheap but competent agents: 3 of them bring later agents to 66%. Very
    weak ones do not help.
  - Reuse a run of an earlier version of the same agent. On Rishi's Qwen arms, one run of the arm
    that would come first brings the others to 64%. With 3 earlier agents added, they reach 58%,
    close to all 37 agents (55%). The earlier version can differ in tools; it does not have to be
    the same setup.
- **Restarting from the middle is not a saving.** A restart from halfway costs 81% of a fresh run,
  because the second half of a run holds most of its tokens, and it mostly repeats the original
  result. It does show that a run's outcome is mostly decided by its halfway point.
- **Seeding works live** (section 11). A live run on 100 tasks the predictor never saw was seeded
  only by three scouts' results and one calibration shift. It estimated 0.344 (95% interval 0.14
  to 0.55) against a true 0.343, with 6% of the full runs' tokens.
- **Calibrating the predictor to the new agent saves another 14 to 24%** when it is fitted on the
  agent's results on other tasks of the same benchmark (section 8).
  - It helps 35 of 37 agents, and it holds on SWE-rebench.
  - For the one model present in both datasets, calibrating with the other benchmark's results did
    worse than not calibrating at all.
  - Weighting earlier agents by resemblance adds about 1%.
- **Prompt caching and early stopping stack** (section 12). About 94% of a run's tokens re-read its
  earlier steps. Caching them cuts a run's cost to about 16% at a typical price, without changing
  the agent, and early stopping still saves about as much on top.
- **LLM difficulty ratings don't help** (section 7). Plain and G-Eval ratings from
  Qwen3-Coder-30B and Qwen3-32B, and embeddings from Qwen3-8B and Qwen3-32B in the manner of Ge
  et al., all rank tasks like the hand-made features (AUC 0.69 to 0.72). None saves anything on
  brand-new tasks.
- **Jev saves a little** (sections 13 and 14). JEV-27B is a one-pass decision model.
  - Reading the issue and the reference fix, it ranks tasks at AUC 0.75 and brings brand-new
    tasks to 96.6% (median 90%).
  - A head trained on its internal states brings them to 92–94%.
  - One cheap scout still does far better (77%).
- **Reading the agent's code doesn't save compute either** (sections 10 and 13).
  - JEV-27B judges the agent's code almost as well as the hidden tests do (AUC 0.87 against their
    grade).
  - Like the tests, it saves nothing mid-run: its verdict comes too late.
- **Reading the agent's messages does save, but it costs more than it saves** (section 14).
  - Asked "is the agent on track?" at every step, Jev cuts known-task compute from 57.8% to 54.4%.
  - Its own prompts, though, come to 13% of the agent's tokens.
- **The agent's own earlier run is the best warm start we tested** (section 15). This is Vedanti's
  warm start, run live.
  - A runtime that knows only how the baseline arm did on each task needs 59.7% of full-run compute
    in replay. That beats 3 scouts (67.3%) and even all 37 agents (63.0%).
  - Live, its two arms covered the truth with 8–12% of the tokens and with tighter intervals than
    the scout-seeded runs.
  - One earlier run is worth more for an agent that repeats itself. Nebius's runs agree on 90% of
    tasks; the Qwen arm's two runs agree on 77%.
- **The agent's strength can be learned during the batch** (section 16). This is TITRATE's idea,
  inside the unbiased estimator.
  - On 500 tasks it is insurance: no agent costs more than full runs any more (the worst was
    4.4×), and average compute falls from 51 to 46% and from 67 to 60%.
  - On 100 tasks it gets only halfway to an earlier run's calibration.
  - Exploring early does not pay, and coverage dips to 90–93%.
- **IRT adds nothing on known tasks** (section 17). Rasch difficulty ranks tasks like the solve rate
  (Spearman 0.999), and a 2PL adds 0.0004 AUC.
- **SWE-rebench shows the same pattern** (section 9), once the model stops leaning on static task
  columns when it has few training tasks.

## Terms

- **First guess.** The predictor's chance of success before the run's first step. Its quality is
  the AUC over the agent's runs: 0.5 is a coin flip, 1.0 is perfect.
- **Earlier agents.** Other agents whose results on the same tasks are known before the scored
  agent runs; the predictor sees their solve rate for each task.
- **Brand-new tasks.** No earlier agent has run them, and the predictor never trained on them.
- **Scouts.** Agents chosen to run every task of a new benchmark first, so that later agents have
  earlier results.

## 1. New agent, new tasks (`new_tasks.py`)

Agents and tasks are both held out, in a grid of 5 agent folds by 5 repository folds:

- django
- sympy
- sphinx, pylint, requests, seaborn and flask
- matplotlib and astropy
- scikit-learn, xarray and pytest

Each cell's LightGBM trains on the other agents' runs of the other repositories' tasks, so it never
sees a run of a scored task. All it may know about a scored task is how often k earlier agents
solved it (`--priors k`). Those agents are drawn at random from the training agents, once per
scored agent. Early stopping of the trees uses held-back agents on held-back tasks.

| Earlier agents | First-guess AUC | Compute (median) | Coverage (worst agent) | Agents above 100% |
| --- | --- | --- | --- | --- |
| 0: brand-new tasks | 0.640 | 99.6% (100.1%) | 95.1% (92.2%) | 21 |
| 1 | 0.788 | 86.2% (81.0%) | 94.7% (92.8%) | 4 |
| 2 | 0.846 | 72.4% (66.6%) | 94.6% (91.6%) | 3 |
| 3 | 0.863 | 68.8% (64.4%) | 94.7% (92.2%) | 3 |
| 5 | 0.885 | 62.3% (57.8%) | 95.1% (93.0%) | 2 |
| 10 | 0.899 | 60.3% (57.1%) | 94.8% (92.0%) | 2 |
| All training agents (about 30) | 0.913 | 56.3% (53.0%) | 94.9% (93.0%) | 2 |
| Known tasks (`known`: the same agent folds, no tasks held out) | 0.917 | 53.8% (50.5%) | 94.8% (91.4%) | 2 |

- **Holding tasks out at random gives the same answer.** With tasks split at random instead of by
  repository (`--task-split random`), brand-new tasks still cost 99.8%. New repositories are not
  the problem.
- **What earlier results say about a task** (`new_tasks.py checks`, 37 agents): after one earlier
  agent passed a task, a new agent passes it 81% of the time; after it failed, 27% (61% overall).
  With three earlier agents:
  - 0 of 3 passed: 10% (22% of tasks)
  - 1 of 3: 43% (13% of tasks)
  - 2 of 3: 71% (24% of tasks)
  - 3 of 3: 87% (41% of tasks)
- **Over a new benchmark's life**, each agent can use all the earlier ones. The average compute is
  93% over the first 2 agents, 82% over the first 4, 69% over the first 11 and 65% over the first
  20 (interpolated on log(k + 1) between the measured points).

## 2. Which earlier agents: scouts (`new_tasks.py --scouts`)

A benchmark can be seeded by running a few chosen agents on every task first. `--scouts` fixes
those k agents for both training and scoring: the model trains on their solve rate, not on their
own runs. They are drawn at random, or they are the k weakest, strongest or cheapest (tokens per
run) of each cell's training agents.

| Scouts | 1 scout | 3 scouts |
| --- | --- | --- |
| Random | 82.5% | 68.9% |
| Weakest (mostly Qwen2.5-Coder-32B, gpt-oss-120b, gpt-5-nano: 9 to 35% solved) | 104.0% | 87.7% |
| Strongest (mostly Claude 4.5 Opus, MiniMax 2.5, Gemini 3 Flash: 76 to 77% solved) | 77.4% | 69.8% |
| Cheapest (mostly gpt-5, gpt-5-mini, gpt-5.2: 60 to 69% solved) | 76.7% | 65.8% |

Coverage is 94.7 to 95.1% throughout, with no agent below 91.4%.

- **Weak scouts barely help.** An agent that fails nine tasks in ten cannot tell easy tasks from
  hard ones.
- **Cheap but competent scouts work best.** The cheapest use 150 to 176 thousand tokens per run,
  against a median of 677 thousand over the 37 agents. Their cost is paid once:
  - One cheapest scout costs about 22% of a median agent's tokens per task and saves about 23% on
    every later agent.
  - Three cost about 73% and save about 34%, so they pay off from the third agent.
  - In dollars this depends on the models' prices.

## 3. Guessing difficulty from the task (`task_features.py`, `new_tasks.py --task-cols`)

`task_features.py build` computes 26 task features from SWE-bench Verified, read from the local
Hugging Face cache:

- the reference patch (8 features, such as lines and files changed)
- the tests (5, such as how many must change from failing to passing)
- the issue text (11, such as its length, code blocks, and whether it names a file or function)
- the hints (1)
- the annotators' time-to-fix label (1)

A ridge regression fitted on the training tasks guesses each task's solve rate.
`new_tasks.py --task-cols` gives the guess to the step model as a feature, or as the starting score
its trees improve on (`--guess-as offset`).

**How well the features rank tasks** (`task_features.py check`, out-of-fold guesses):

| Task features | Count | Run AUC (mean over agents) | Rank correlation with the solve rate |
| --- | --- | --- | --- |
| Already in the predictor (patch lines, files, tests to flip) | 3 | 0.644 | 0.30 |
| Patch | 8 | 0.662 | 0.36 |
| Tests | 5 | 0.608 | 0.23 |
| Issue | 11 | 0.605 | 0.26 |
| Hints | 1 | 0.566 | 0.12 |
| Human time-to-fix label | 1 | 0.626 | 0.29 |
| Patch, tests, issue and hints | 25 | 0.719 | 0.48 |
| All, with the human label | 26 | 0.724 | 0.50 |

**What the guess saves on brand-new tasks** (`--priors 0`):

| First guess | AUC | Compute (median) | With an oracle strength shift (a bound) |
| --- | --- | --- | --- |
| No task guess | 0.640 | 99.6% (100.1%) | 92.4% |
| Task guess as a feature | 0.655 | 99.9% (99.9%) | |
| Task guess as the starting score | 0.700 | 101.9% (94.9%) | 90.1% |
| Human label alone | 0.658 | 99.1% (99.6%) | |
| Task guess as the starting score, tasks split at random | 0.729 | 98.4% (92.5%) | |

The oracle strength shift (`oracle_shift.py`) knows each agent's true resolve rate in advance;
it is not available in practice. Vedanti's online correction learns the agent's strength during
the evaluation (`adaptive_eval.py`, floor 0.05, prior 100; its fixed kappa scores the plain
predictor a little differently):

| Predictor | Without the correction | With it |
| --- | --- | --- |
| Brand-new tasks | 104.2% | 98.2% |
| Task guess as a feature | 105.3% | 98.6% |
| Task guess as the starting score | 103.7% | 96.9% |
| Known tasks | 53.5% | 48.0% |

- **The human labels are no better than the size of the reference patch.**
- **A better ranking is not enough.** To stop a run and stay fair, the rule must be confident.
  Savings start around a first-guess AUC of 0.8, the level one earlier agent gives (section 1); the
  task text reaches 0.70.
- **The agent's own strength by repository does not help either.** Learned from its runs that
  finish, it moves the brand-new first guess from 0.640 to 0.669 (`new_tasks.py checks`).

## 4. An earlier run of a related agent (`related_runs.py`)

These are Rishi's four tool A/B arms of Nov 23: Qwen3-Coder-30B with mini-swe-agent on the same
100 Verified tasks, as baseline, tool descriptions, a search tool and compressed output. They are
joined by a second run of the baseline arm, made for section 5. The two baseline runs are the same
agent and config; each other arm changes one thing.

The starting predictor is section 1's brand-new-task LightGBM (`gold_notask`, trained on the 37
agents' runs of the other repository folds). A logistic regression fitted on the scored run's other
tasks adds the earlier results (probe_gain.py's recipe). Compute is at each variant's best kappa on
the run, so every variant gets the same advantage.

Which tasks share a fold of that regression moves compute by a few points on 100 tasks. So the
numbers are geometric means over 10 fold seeds, with three fresh draws of random earlier agents
per seed.

| Earlier results on the same tasks | Compute | Coverage | First-guess AUC |
| --- | --- | --- | --- |
| None (recalibrated only) | 94.5% | 92.7% | 0.60 |
| 1 random earlier agent of the 37 | 75.8% | 93.4% | 0.71 |
| 3 random earlier agents | 67.3% | 93.9% | 0.77 |
| One run of another arm (all 18 directions) | 69.2% | 93.2% | 0.77 |
| One run of the same arm (the two baseline runs) | 71.2% | 93.7% | 0.76 |
| One run of the arm that would come first (baseline before a variant) | 63.9% | 93.6% | 0.80 |
| That run and 3 random earlier agents | 58.1% | 94.3% | 0.83 |
| All 37 agents | 55.3% | 94.5% | 0.86 |

- **An ablation does not need the same setup.** A run of the agent with other tools still carries
  most of what matters. The run that would come first beats 3 random earlier agents in 9 of 10
  fold seeds.
- **Sources add up.** A run of the earlier arm plus 3 random agents comes within 3 points of all 37
  agents, though it beats them in only 1 of 10 seeds.
- **Single pairs vary.** With 100 tasks per run, single pairs range from 54% to 96%.
- **Known tasks gave the same picture** (README, "A/B with a reference arm", leaderboard pairs). A
  previous configuration cut compute from 55% to 38% when only the reasoning effort changed, and
  from 55% to 51% when the scaffold changed.

## 5. The hidden tests, run mid-run (`probes.py`, `probe_gain.py`)

**A live run.** Qwen3-Coder-30B-A3B (FP8, vLLM on one L40S, 65K context) with mini-swe-agent 2.4.6
on Modal, through Rishi's harness (`tool_ab/run_arm.py`, `configs/base.yaml`: temperature 0.7,
top-p 0.8, at most 100 steps). It ran on the 100 tasks of `configs/tasks.txt`, resolved 34, and
took 5,102 steps.

With `save_diffs`, the harness saves the repository's diff after every step. It takes the diff in
a throwaway git index, so neither the repository nor the model sees it. Afterwards each distinct
diff is graded by `tool_ab/evaluate.py` like a submission: 751 probes, at most 15 per run.

A diff longer than the agent's 50,000-character limit loses its cut-off last file; 231 probes were
salvaged this way. The dropped files were 354 `.backup` copies the agent made, 12 other files and
5 Python files.

**When the tests show the outcome** (`results/probes.csv`):

| Share of the run | Runs with a probe | Probe equals the final outcome, where probed |
| --- | --- | --- |
| 25% | 33% | 82% |
| 50% | 77% | 81% |
| 75% | 95% | 88% |
| 90% | 98% | 98% |

In passing runs the tests pass for good from 67% of the run (median; quartiles 52 to 76%).

**What the probe saves** (`results/probe_gain.csv`):

- Each predictor is recalibrated to this agent on its other tasks, and the probe enters the same
  logistic regression.
- Which tasks share a fold of that regression moves compute by about 4 points, which is more than
  the probe's effect. So the numbers are means over 20 fold seeds.
- On a single seed the probe looked like a gain on known tasks, 61% to 57%. Over 20 seeds that gain
  is gone.

| Starting predictor | Recalibrated | Recalibrated + probe | Seeds where the probe helps |
| --- | --- | --- | --- |
| Known tasks (solve rate of the 37 agents) | 57.8% (coverage 93.6%) | 58.1% (94.9%) | 9 of 20 |
| New tasks (no solve rate) | 88.2% (92.4%) | 92.9% (94.0%) | 0 of 20 |
| None (a constant first guess) | | 102.6% (94.3%) | |

- **The probe does not help.** On known tasks it makes no difference, and on new tasks it costs
  about 5 points more.
- **This agent needs the recalibration.** Without it, the known-task predictor costs 105% and its
  intervals cover 86%, as for Rishi's Qwen runs in the README.
- **The gain is small because passing runs are cheap** (`results/probe_tokens.csv`). They take 35
  steps on average against 59 for failing runs, and hold 18% of all tokens. Only 8% of all tokens
  come after the probe settles in passing runs, which is the most a probe could ever save.
- **Failing runs cost the most, and they look like passing runs that are not done yet:** the tests
  fail in both.

## 6. Midway restarts (`restarts.py`)

**Setup.** We took 30 of the live runs, 15 that passed and 15 that failed. Each was restarted twice
from 25%, 50% and 75% of its steps: 180 restarts.

A restart gets a fresh sandbox with the repository restored from the step diff, and the agent
continues from its own messages, sampling anew. Changes outside the repository, such as installed
packages, are not restored. Restarts are graded like submissions.

For comparison, the fresh rerun is Rishi's baseline arm, the same agent and config run on another
day. It ends like the original 77% of the time.

| | From 25% | From 50% | From 75% |
| --- | --- | --- | --- |
| Restarts that end like the original | 77% | 85% | 83% |
| Runs whose two restarts agree | 80% | 90% | 87% |
| The original's tokens spent before the point | 10% | 31% | 61% |
| Cost of a restart (share of a fresh run's tokens) | 101% | 81% | 56% |
| Restart steps over the steps the original had left | 1.08 | 1.16 | 1.41 |
| New information (share of a fresh rerun's) | 0.95 | 0.57 | 0.67 |
| New information per token, relative to a fresh rerun (90% interval) | 0.95 (0.55 to 1.83) | 0.71 (0.29 to 1.63) | 1.20 (0.54 to 2.79) |
| Restarts that pass (originals: 50%) | 40% | 48% | 47% |

"New information" is the luck a restart re-draws, as a share of what a fresh rerun re-draws. With
the state at the restart point fixed, the original's continuation and the two restarts are
independent draws, so half their disagreement rate estimates the luck left at that point.

What the hidden tests said at the restart point matters:

| Tests at the restart point | Original passed | Original failed |
| --- | --- | --- |
| Pass | 89% of restarts pass (28) | 100% (4) |
| Fail | 80% (30) | 3% (58) |
| No change yet | 62% (32) | 21% (28) |

- **Restarts are not a saving.** Each step re-reads the conversation so far, so the reused first
  part holds less of the cost than its share of steps. A restart also mostly repeats the original
  result, so per token it is no better than a fresh rerun.
- **They do not apply to a new agent at all.** Finishing another agent's half-done run measures a
  mix of both agents.
- **A run's outcome is mostly decided by halfway, even when the tests do not show it yet.** After
  halfway, luck flips about one result in seven, against about one in four for a fresh rerun. The
  predictor reads the agent's actions, not its code, so it cannot see this.

## 7. Asking an LLM how hard a task is (`llm_difficulty.py`)

The rater is Qwen3-Coder-30B (the Modal server of section 5). It sees each task two ways: the issue
alone, or the issue with the reference patch and the tests to flip. It answers in one of two ways:

- **Plain:** the chance, 0 to 100, that a capable agent resolves the task. Three samples are averaged.
- **G-Eval** (Liu et al., 2023):
  - a rubric of five criteria scored 1 to 5 (localization, solution, subtlety, verification and
    clarity), and an overall score from 1 to 9;
  - written evaluation steps and a short analysis before the scores;
  - each score taken as the expectation over the score token's probabilities;
  - three samples, averaged.

The plain answers bunch together, with most tasks at 70 to 85%. G-Eval's probability weighting
spreads them out.

**How well the answers rank tasks** (`task_features.py check`, ridge regression with repositories
held out, as in section 3):

The same G-Eval was also run with Qwen3-32B, a stronger general model, on a Slurm cluster
(`babel_llm.sh geval32`, vLLM, without thinking). Embeddings come further down.

| Task columns | Count | Run AUC | Rank correlation with the solve rate |
| --- | --- | --- | --- |
| Plain rating, issue only | 1 | 0.612 | 0.32 |
| Plain rating, with the reference fix | 1 | 0.689 | 0.47 |
| G-Eval rubric, Qwen3-Coder-30B, issue only | 6 | 0.651 | 0.40 |
| G-Eval rubric, Qwen3-Coder-30B, with the reference fix | 6 | 0.691 | 0.46 |
| G-Eval rubric, Qwen3-32B, issue only | 6 | 0.628 | 0.35 |
| G-Eval rubric, Qwen3-32B, with the reference fix | 6 | 0.698 | 0.49 |
| All 26 LLM columns | 26 | 0.711 | 0.53 |
| Embedding, Qwen3-8B, last layer (32 components) | 32 | 0.702 | 0.48 |
| Embedding, Qwen3-32B, layer 48 of 64 (32 components) | 32 | 0.714 | 0.50 |
| Hand-made features (section 3) | 25 | 0.719 | 0.48 |
| Hand-made features and all LLM columns | 51 | 0.736 | 0.57 |
| Hand-made features and all embedding columns | 217 | 0.726 | 0.53 |

**What they save on brand-new tasks** (`new_tasks.py --priors 0 --guess-as offset`):

| Task guess as the starting score | First-guess AUC | Compute (median) | Agents above 100% |
| --- | --- | --- | --- |
| None | 0.640 | 99.6% (100.1%) | 21 |
| Hand-made features | 0.700 | 101.9% (94.9%) | 13 |
| Plain LLM ratings (`--task-cols plain`) | 0.717 | 100.2% (94.5%) | 14 |
| G-Eval rubric, Qwen3-Coder-30B (`geval`) | 0.710 | 103.5% (99.4%) | 12 |
| G-Eval rubric, Qwen3-32B (`geval32`) | 0.705 | 103.6% (98.9%) | 11 |
| All LLM columns (`llm`) | 0.717 | 103.4% (99.1%) | 14 |
| Hand-made features and all LLM columns | 0.717 | 102.7% (97.5%) | 15 |
| Embedding, Qwen3-8B, last layer (`emb8`) | 0.707 | 108.5% (103.7%) | 26 |
| Embedding, Qwen3-32B, layer 48 (`emb32`) | 0.710 | 104.1% (99.9%) | 18 |
| Hand-made features and the Qwen3-32B embedding | 0.712 | 100.9% (93.8%) | 13 |

- **An LLM ranks tasks about as well as the hand-made features, and saves nothing.** The ratings
  reach the level of all 25 hand-made features, but not the AUC of about 0.8 at which savings
  start (section 3).
- **Ge et al.'s embedding method does the same.** Qwen3-8B's last-token hidden states over the
  issue, reference patch and tests (`llm_embed.py`, run offline on a Slurm GPU by `babel_llm.sh`)
  were fed to a ridge regression with repositories held out:
  - first-guess AUC 0.70 at the last layer and 0.67 to 0.69 at others, whether on 32 principal
    components or on all 4,096 dimensions;
  - on brand-new tasks as the starting score (`--task-cols emb8`, the last layer), first-guess AUC
    0.707 but 108.5% compute;
  - on Ge et al.'s pooled footing, 0.738 against 0.654 for agent skill alone. That gain of +0.08
    matches what they report for models of this size.
- **Qwen3-32B's hidden states do slightly better.** At three quarters of the depth (layer 48 of
  64, the best of three, picked after looking):
  - first-guess AUC 0.722 with all 5,120 dimensions, and pooled 0.761;
  - that pooled gain of +0.107 over agent skill alone matches Ge et al.'s 32B result (0.824 against
    0.718);
  - as the starting score on brand-new tasks (`--task-cols emb32`), 104.1% compute, or 100.9%
    together with the hand-made features.
  - Ge et al.'s method reproduces, but it reaches the same level as the other task readers.
- **A comparison with the closest published work.** Ge et al. (2026, arXiv 2604.00594) score
  pooled agent–task pairs with each agent's skill included. On that footing:
  - Our agents' skill alone scores 0.654. Hand-made features plus plain ratings reach 0.779, a
    gain of +0.125.
  - Their best methods reach 0.84, against 0.718 for skill alone in their pool: a similar gain.
  - Their higher numbers come largely from their agents differing more in skill.
- **Contamination is likely.** Open models have probably seen these public issues and their fixes,
  so a good rating on Verified may be partly memory.
- **"Jev-style" decision models have the same shape.** These follow TypeSafe AI's closed Jev. They
  put a small trained head on a frozen Qwen model's last-token state and return a decision's
  probabilities in one pass.
  - That is the embedding-plus-ridge setup above, with the head distilled from Jev rather than
    trained on agents' outcomes.
  - Studies of such heads find that the head's size barely matters and the backbone's size matters
    more (arXiv 2611.15592).
  - Section 13 asks two open versions, JEV-9B and JEV-27B. JEV-27B is the first reader to beat
    0.72.

## 8. Learning about the new agent (`similar_agents.py`, `similar_agents_early.py`)

These use the 37-agent replays of section 1, with fixed sets of k earlier agents per scored agent.
A scored agent's tasks are split at random, and everything that predicts one part is fitted on the
other.

- **Weighting earlier agents by resemblance barely helps.** Weights come from agreement, or from a
  regression on the agent's finished tasks. They save about 1% relative to the plain solve rate,
  with the same recalibration (k = 3: 55.5% to 55.0%; all: 42.8% to 42.4%). The gain comes only
  from agents with a close relative among the earlier ones.
- **Recalibrating the predictor to the new agent helps a lot.** A logistic regression on the first
  guess and the earlier agents' solve rate is fitted on some of the agent's own outcomes. It is
  scored on the same 400 held-out tasks per agent:

| Earlier agents | No recalibration | Fitted on 10% of its tasks | On 20% | On its tasks in other repositories |
| --- | --- | --- | --- | --- |
| 3 | 68.4% (worst agent 92.0%) | 58.8% (85.4%) | 56.3% (90.6%) | 55.5% (90.6%) |
| 10 | 60.1% (91.6%) | 50.9% (84.2%) | 48.3% (88.2%) | 45.9% (92.2%) |
| All | 56.0% (91.2%) | 46.4% (87.8%) | 44.7% (88.4%) | 42.3% (92.6%) |

  Mean coverage stays at 93.6 to 94.7% throughout.

- **The recalibration saves 14 to 24% of compute on top of the earlier agents.** With 10% of tasks
  the fit is noisy, and the weakest agent's intervals cover only 84 to 85%. The agent's results on
  other repositories stand in for its results on another benchmark. They keep coverage at the
  baseline's level, but they are optimistic: same benchmark, same scaffold.
- **The finished tasks here are random.** In a live run, the finished runs are the ones the rule did
  not stop, which is not a random sample.

**Does the recalibration generalize?** (`similar_agents_general.py`, recalibrated on the agent's
tasks in other repositories)

- **Across agents: yes.** It helps 35 of 37 agents. The ratio to no recalibration has quartiles
  0.78, 0.88 and 0.93 at k = 3, and 0.71, 0.81 and 0.91 with all earlier agents. The two agents it
  makes worse (at most ×1.06) were already well calibrated.
  - The gain tracks how far the first guess is from the agent's resolve rate (rank correlation
    −0.72 to −0.90).
  - It is unrelated to how unlike the training agents an agent is, and only weakly related to its
    strength.
- **On another benchmark: yes, with a floor.** On SWE-rebench's 34 configurations with a 20–80%
  resolve rate, no configuration gets worse and coverage holds (worst 93.6 to 93.8%):

  | k | No recalibration | Recalibrated |
  | --- | --- | --- |
  | 3 | 73.9% | 57.3% |
  | 10 | 59.1% | 48.6% |
  | All | 56.2% | 45.6% |

  The configuration that resolves 0.7% of tasks drops from 35 times full runs to 1.0 times. Its
  interval then breaks, so recalibration needs a floor for near-zero solvers.
- **From another benchmark: no evidence it works.** Only one model is matched cleanly in both
  datasets, Claude Opus 4.6. Calibrating its Verified evaluation with its SWE-rebench results, or
  the reverse, is worse than no recalibration:

  | Evaluation | k | No recalibration | Calibrated on other tasks of the same benchmark | Calibrated on the other benchmark |
  | --- | --- | --- | --- | --- |
  | Verified | 3, 10, all | 62, 63, 60% | 53, 49, 44% | 67, 66, 63% |
  | SWE-rebench | 3, 10, all | 68, 47, 48% | 53, 42, 43% | 77, 65, 60% |

  The model ranks near the top on Verified (76% resolved) and mid-pack on SWE-rebench (48%), so its
  calibration does not carry over. One model is too few to generalize from. Still, the
  calibration data should come from the same benchmark: the agent's first finished runs, or a small
  calibration slice.

## 9. The cold-start curve on SWE-rebench (`new_tasks_rebench.py`)

This repeats section 1 on the SWE-rebench leaderboard: 36 configurations, 110 tasks and 5 runs per
task, in 5 repository folds of 22 tasks.

| Earlier configurations | Verified | SWE-rebench, all 36 | 34 with 20–80% resolved | Without the static task columns (34) |
| --- | --- | --- | --- | --- |
| 0: brand-new | 99.6% | 100.0% | 100.0% | |
| 1 | 86.2% | 110.4% | 100.2% | 75.6% |
| 3 | 68.8% | 84.1% | 73.9% | 63.4% |
| 10 | 60.3% | 68.4% | 59.1% | 55.0% |
| All (about 29) | 56.3% | 65.4% | 56.2% | 53.7% |
| Known tasks | 53.8% | 58.8% | 50.1% | 50.9% |

Coverage is 94.6 to 95.2% throughout.

- **The pattern holds:** no saving on brand-new tasks, and savings that grow with earlier
  configurations. From about 10 earlier configurations, the numbers come close to Verified's.
- **With 1 to 3 earlier configurations, the model underperforms.** With only 88 training tasks it
  recognizes them by three static task columns (patch lines, files, tests to flip), which crowds out
  the earlier solve rate. Without those columns, one earlier configuration saves as much as on
  Verified. That variant was chosen after seeing the problem, so it is a diagnosis, not a tuned
  result.
- **One configuration distorts the all-36 mean.** It resolves 0.7% of tasks and costs 32 to 45 times
  full runs wherever runs are stopped, so the 34-configuration column is the fair comparison.

## 10. A predictor that reads the agent's code (`code_reader.py`)

The restarts (section 6) say a run's outcome is mostly decided by halfway. This tests whether the
agent's current diff, compared with the reference patch, shows it. Five features of the latest
diff at each step went in through the probe's recalibration recipe:

- whether it touches the reference files, and the file overlap;
- overlap with the edited line ranges;
- its size relative to the reference;
- steps since the last change.

Means over 20 fold seeds:

| Starting predictor | Recalibrated | + probe | + code | + probe + code |
| --- | --- | --- | --- | --- |
| Known tasks | 57.8% | 58.1% | 64.0% | 62.5% |
| New tasks | 88.2% | 92.9% | 90.9% | 90.7% |

- **The code features make known tasks worse in every seed, and new tasks no better than
  recalibration alone.**
- **They locate edits but cannot judge them.** Among runs whose tests do not pass yet, touching the
  reference file even points to failure (AUC 0.30). Judging whether a fix is right needs the tests,
  or a model that reads the code.

## 11. A live seeded evaluation (`seeded_runtime.py`, [results/live_seeded_search.md](results/live_seeded_search.md))

`seeded_runtime.py` builds a runtime for the plug-in that never trains on any run of the 100 tasks
in `tool_ab/configs/tasks.txt`.

- **What it knows about the tasks:** only the solve rate of three scouts, gpt-5, gpt-5-mini and
  gpt-5.2, the cheapest competent agents in tokens.
- **Offline replay of the five Qwen runs,** calibrated with one logit shift from another arm's run:
  62.5% of full-run compute, coverage 94.4%. The known-task runtime gives 58.2%. Uncalibrated,
  both cost more than full runs for this agent (109% and 116%).
- **The live run:** Rishi's search arm with the stopping rule in the loop, on Modal. The estimate
  was 0.344 (95% interval 0.139 to 0.549), against a true rate of 0.343 from the arm's full runs.
  It used 6.1% of the full runs' tokens, with 91 of 100 runs stopped early.
- **The same arm with the known-task runtime,** in the README's live table, gave 0.214 (0.022 to
  0.406) with 6.6% of the tokens.
- **Seeding works end to end.** With three scouts and one calibration shift, a live evaluation on
  tasks the predictor never saw behaves like one on known tasks. One live run is one draw, so it
  shows the pipeline works but does not measure compute.

## 12. Reusing a run's own steps: prompt caching (`cache_cost.py`)

An agent re-reads its whole conversation at every step, so a step's input repeats every earlier
step. A server that keeps the processed prefix pays for those tokens once: vLLM's prefix caching,
or providers' prompt caching, which bills cached input at a fraction of the price. With a
cache-read price c (a fraction of a fresh input token), step s costs

    (in_s - in_{s-1}) + out_s + c * in_{s-1}

instead of in_s + out_s. Nothing the agent sees changes, so the score is exactly the same.

**What it saves** (`results/cache_cost.csv`, the 37 Verified agents' 18,500 runs and 786,050 steps):

| Cache-read price | Run cost relative to no caching | Share of a run's cost in its second half |
| --- | --- | --- |
| 1 (no caching: the metric everywhere else here) | 100% | 71% |
| 0.25 | 29.9% | 69% |
| 0.1 (a typical provider discount) | 15.9% | 66% |
| 0 (cached prefill treated as free) | 6.5% | 57% |

**What early stopping still saves on top** (`results/cache_cost_compute.csv`): the same predictions
and tracking policy, with each step's cost replaced by its cached cost.

| Setting | No caching | Price 0.1 | Price 0 |
| --- | --- | --- | --- |
| Known tasks | 53.8% | 54.4% | 55.7% |
| 3 earlier agents | 68.8% | 69.1% | 69.8% |
| All earlier agents | 56.3% | 56.9% | 58.2% |

Coverage is unchanged.

- **About 94% of the tokens re-read earlier steps.** Caching is the largest saving available on
  the remaining steps of a run, and it is exact.
- **The two savings stack.** Caching flattens a run's cost only a little, so early stopping keeps
  almost all of its relative saving. At a price of 0.1, an evaluation on known tasks costs about
  0.159 × 0.544, or 9%, of uncached full runs, with the same fair score.
- **What the sources say about predicting the rest of a run from its first steps.**
  - A study of 147,002 coding-agent runs finds that early prefixes do not separate attempts at the
    same task: within-task AUC is about 0.50 at 20k tokens. Letting runs continue beat learned
    restarting on both solve rate and cost (arXiv 2610.35971, read from its abstract).
  - That matches sections 5, 6 and 10 here: what predicts a run is mostly known before it starts.
  - Another study finds that agents often write the right fix mid-run and later break it, so keeping
    the best patch would help (arXiv 2603.24631). That changes the agent being measured, so it is
    not a tool for evaluating one.

## 13. Jev, a one-pass decision model (`jev_judge.py`)

Jev is TypeSafe AI's closed decision model. autotrust's JEV-27B and JEV-9B are open copies of it:
a frozen Qwen model with a small add-on (0.4% of its weights) that turns one forward pass into
calibrated probabilities for a yes/no question, a 0 to 5 score or a multiple choice. Nothing is
generated. They were trained on 53 decision domains, none of them about code, so here they answer
zero-shot. Both ran offline on a university cluster from local copies (`babel_llm.sh jev`), at
about two decisions a second.

**Reading the task.** Jev answered two questions about each task: will an agent resolve it, and
how hard it is on a 0 to 5 scale. It saw either the issue alone or the issue with the reference
fix and tests. Run AUC with repositories held out, as in section 3:

| Jev reads | JEV-9B | JEV-27B |
| --- | --- | --- |
| The issue: will an agent resolve it? | 0.56 | 0.66 |
| The issue: how hard? | 0.60 | 0.66 |
| + reference fix and tests: will an agent resolve it? | 0.56 | 0.75 |
| + reference fix and tests: how hard? | 0.71 | 0.74 |
| All four answers | 0.71 | **0.75** |
| All four + the hand-made columns | 0.74 | **0.76** |

Section 7's best readers stopped at 0.72. On brand-new tasks:

| First guess | AUC | Compute | Agents above full runs |
| --- | --- | --- | --- |
| Nothing | 0.64 | 99.6% | 21 of 37 |
| Hand-made columns (section 3) | 0.70 | 101.9% | 13 |
| LLM ratings, embeddings (section 7) | 0.71–0.72 | 103–104% | 14–18 |
| **JEV-27B** | **0.75** | **96.6%** (median 90%) | 11 |
| JEV-27B + hand-made columns | 0.75 | 96.3% | 11 |
| For scale: one cheap scout (section 2) | 0.82 | 76.7% | 3 |

- **JEV-27B is the first reader of the task that saves anything** on a benchmark nobody has run:
  3 to 4% on average, 10% for the median agent, with coverage at 95%.
- **It is far from one cheap scout.**
- **It needs the reference fix.** From the issue alone it reaches 0.66. A benchmark's builders
  have the reference fixes, so they can use this; an agent never sees them.
- **On top of scouts it adds little.** With one cheap scout, Jev's answers as an extra feature
  bring compute from 76.7% to 75.7%. With three scouts they add nothing (65.8% and 65.9%).
- **How it enters matters.** Used as the starting guess, which is best on brand-new tasks (96.6%
  against 97.6% as a feature), Jev makes scouts worse: 80.5% and 72.7%. The scouts' results already
  say how hard a task is.

**Reading the agent's code.** Jev read each of the 751 diffs that section 5 graded with the hidden
tests and answered "does this change resolve the issue, so that the hidden tests pass?". It saw the
issue and the diff, or also the reference fix and tests:

| | JEV-9B | JEV-27B | JEV-27B + reference |
| --- | --- | --- | --- |
| AUC for the hidden tests' grade of the same diff | 0.77 | **0.87** | **0.91** |
| AUC for the run's result, from its last diff | 0.72 | 0.84 | 0.92 |
| AUC for the run's result, among diffs whose tests still fail | 0.49 | 0.38 | 0.41 |

Compute, as means over 20 fold seeds. The placebo keeps the "has the agent changed any code yet"
flag but swaps Jev's verdict for random numbers:

| Added to the recalibrated predictor | Known tasks | New tasks |
| --- | --- | --- |
| Nothing (section 5) | 57.8% | 88.2% |
| The hidden tests on the diff (section 5) | 58.1% | 92.9% |
| JEV-27B on the diff | 58.2% | 91.1% |
| JEV-27B on the diff, with the reference fix | 59.6% | 92.2% |
| JEV-9B on the diff | 57.1% | 86.5% |
| Placebo | 57.0% | 87.4% |

- **JEV-27B reads code well.** From the issue and the diff alone, it tells passing code from failing
  code at AUC 0.87, and predicts a run's result from its final diff at 0.84 (0.92 with the
  reference fix). That makes it a cheap stand-in for the hidden tests: one forward pass per patch.
- **Mid-run, it saves nothing, just like the tests themselves.** No verdict does better than the
  placebo.
- **The verdict comes too late.** Passing runs get their code right at about two thirds of the run,
  after most of their tokens are spent.
- **Most tokens go to failing code, where Jev points the wrong way.** Among diffs that still fail,
  JEV-27B is more confident in runs that end up failing (AUC 0.38): a plausible but wrong fix tends
  to stay wrong.
- **JEV-9B with the reference fix does see which failing diffs are on the right track** (AUC 0.70),
  but it still saves nothing (61.8% and 89.1%).

## 14. A head of our own on Jev, and Jev reading the agent's progress (`jev_judge.py embed`, `progress`)

Two follow-ups to section 13.

**A head trained on agents' outcomes.** Jev's decision head reads one vector per prompt: the last
token's state, with Jev's adapter merged into the model. We took that vector, and the one at three
quarters of the depth, for each task's two prompts (`embed`). Recomputing Jev's own answers from
these vectors matches the cluster's answers at correlation 0.9998. As with section 7's embeddings,
each vector was cut to 32 principal components, and the trained head is a ridge on them, fitted with
repositories held out.

| First guess on brand-new tasks | AUC | Compute | Agents above full runs |
| --- | --- | --- | --- |
| Jev's answers (section 13) | 0.75 | 96.6% | 11 of 37 |
| A head trained on Jev's states | 0.76 | 94.3% | 6 |
| Both | 0.76 | **93.6%** (median 87%) | 6 |
| Both + the hand-made columns | 0.77 | **92.0%** (median 86%) | 5 |
| One state (issue and fix, three quarters deep), picked after looking | 0.78 | 90.2% | 4 |
| One cheap scout | 0.82 | 76.7% | 3 |
| One cheap scout + Jev's answers and states | 0.84 | 74.7% | 3 |
| Three cheap scouts, with or without Jev | 0.88 | 65.7–65.8% | 2 |

- **Training a head doubles Jev's saving on brand-new tasks,** from 3% to 6–8%, with coverage at
  95%.
- **It is still far from one cheap scout.** It adds 2 points to one scout and nothing to three.
- **The head saw only Verified.** Training it across benchmarks needs SWE-rebench's issue texts,
  which are not on disk.

**Jev reading the agent's progress.** At every step of the 99 graded runs, Jev read:
- the issue;
- the agent's earlier commands, one line each;
- its last five turns in full;
- the files it had changed.

It answered "Is the agent on track to resolve the issue?". Shown the reference fix as well, it also
answered "Has the agent already found the code that the reference fix changes?".

How well each answer foretells the run's result, as AUC across runs:

| Share of the run | 10% | 25% | 50% | 75% | 90% |
| --- | --- | --- | --- | --- | --- |
| On track? | 0.72 | 0.76 | 0.59 | 0.76 | 0.84 |
| Found the reference fix's code? | 0.61 | 0.71 | 0.75 | 0.80 | 0.87 |
| For scale: the known-task predictor | 0.88 | 0.88 | 0.89 | 0.88 | 0.89 |

Compute, as means over 20 fold seeds. The placebo is section 13's:

| Added to the recalibrated predictor | Jev's tokens, as a share of the agent's | Known tasks | New tasks |
| --- | --- | --- | --- |
| Nothing (section 5) | | 57.8% | 88.2% |
| Placebo | | 57.1% | 89.9% |
| On track?, every step, Jev's tokens not counted | 13% | **54.4%** | 93.1% |
| Both questions, every step, not counted | 29% | 53.6% | 92.5% |
| On track?, every step, Jev's tokens counted | 13% | 62.1% | 106% |
| On track?, every 5th step, counted | 2.6% | 58.1% | 92.0% |
| On track?, every 10th step, counted | 1.3% | 57.0% | 89.0% |

- **This is the first mid-run signal that helps.** On known tasks "on track?" beats the placebo in
  all 20 seeds, by 2.7 points on average. The agent's messages show where it is heading before its
  code is right.
- **It costs more than it saves.**
  - Asked at every step, Jev's prompts come to 13% of the agent's tokens; counting them, compute
    rises to 62.1%.
  - Asked every 5th or 10th step, Jev costs 1 to 3%, but the gain goes too.
  - It would pay only where a Jev token costs less than about 0.44 of an agent token, such as a
    cheap self-hosted Jev beside an expensive agent behind an API.
  - Prompt caching makes the agent's tokens cheaper, which moves this the wrong way.
- **On new tasks it does not help.** A running mean of the last five answers removes the harm but
  adds nothing (88.2% with both questions).
- **One lead needs another set of runs.**
  - "Found the reference fix's code?", asked every 10th step, brings new tasks to 79.9% with its
    tokens counted, better in all 20 seeds.
  - Asking it more often makes compute worse (every 5th step 92.3%, every step 113%, both counted),
    and every setting here was chosen on these same 100 runs.

## 15. Warm start from earlier runs, live (`seeded_baseline_runtime.py`, `repeatability.py`, [results/live_warm_start.md](results/live_warm_start.md))

Vedanti's PR #10 measures the same lever as section 1 under the name warm start: the predictor gets
each task's solve rate from k earlier runs. Her version keeps the scored tasks in the training data.

| Earlier runs of each task | Vedanti: tasks in training (`warm_start_lgbm.py`) | Section 1: tasks held out |
| --- | --- | --- |
| 0 | 78.7% | 99.6% |
| 1 | 70.0% | 86% |
| 3 | 65.6% | 69% |
| 10 | 57.3% | 60% |
| all others (36, or about 30) | 54.2% | 56% (known tasks: 53.8%) |

- **The two agree once tasks are known, and differ when few runs exist.** Her model trains on the
  other agents' runs of the same 500 tasks. Three of its features are fixed per task (`gold_lines`,
  `gold_files_n`, `f2p_n`) and split the tasks into 167 groups, so even with k = 0 it partly learns
  each task's difficulty. For a benchmark nobody has run, the held-out column applies.
- **One earlier run of the same agent is worth more when the agent repeats itself.** On Nebius's
  OpenHands runs, one earlier run brings compute to 40–47% (her `openhands_warm_start.py`). On the
  Qwen arms one rerun gives 71% (section 4). `repeatability.py` measures why:

  | Agent | Tasks | Two runs agree | If independent | Same result on every run |
  | --- | --- | --- | --- | --- |
  | Nebius OpenHands, Qwen3-Coder-480B (median 10 runs) | 6,282 | 89.8% | 50.1% | 72.3% |
  | Qwen3-Coder-30B baseline arm (2 runs) | 100 | 77.0% | 53.6% | 77.0% |

**A runtime warm-started by the agent's own earlier run.** `seeded_baseline_runtime.py` builds the
A/B case of an earlier run for the live plug-in.
- **What it knows about the 100 tasks:** only the baseline arm's result on each, from its full run
  of Nov 23.
- **How it was trained:** on the other 400 tasks, with one reference agent's result as the task
  history. The reference is the agent whose solve rate on those tasks is closest to the baseline
  run's: kimi-k2-instruct, 0.438 against 0.390.
- **What it predicts before calibration:** 0.85 where the baseline passed and 0.43 where it failed.

Replayed with the plug-in's standard design, each run calibrated from the baseline run as the live
runs are (4,000 resampled batches):

| Runtime | descriptions | search | compressed | baseline rerun | Geo. mean | Coverage | Step-0 AUC |
| --- | --- | --- | --- | --- | --- | --- | --- |
| **The agent's own earlier run** | 74.1% | 52.4% | 55.0% | 59.3% | **59.7%** | 94.7% | 0.86 |
| 3 scouts (section 11) | 78.7% | 59.9% | 69.3% | 62.7% | 67.3% | 94.1% | 0.82 |
| All 37 agents, known tasks | 78.1% | 59.0% | 58.9% | 58.0% | 63.0% | 93.5% | 0.87 |

**Live.** The search and compressed arms ran with this runtime, and the scout-seeded run got two
more seeds.

| Live run (tasks 0–100) | Score (95% interval) | True rate | Share of full-run tokens |
| --- | --- | --- | --- |
| scouts, seeds 0 / 1 / 2 | 0.344 (0.14–0.55) / 0.333 (0.06–0.61) / 0.608 (0.19–1.03) | 0.343 | 6.1% / 11.9% / 6.3% |
| A/B search, own earlier run | 0.364 (0.14–0.59) | 0.343 | 11.6% |
| A/B compressed, own earlier run | 0.260 (0.07–0.46) | 0.320 | 7.8% |

- **All five intervals cover.**
- **The A/B intervals are tighter than the scout seeds'.** Their half-widths are 0.20–0.22, against
  0.21–0.42.
- **Seed 2 is high because of one task.** A task predicted at 2% continued at the 5% floor and
  resolved, so it counts about 20 times (results/live_warm_start.md).
- **The compressed run first hit a Modal outage:** opentelemetry-api 1.46.0 broke the swe-rex
  server in every sandbox. It was rerun through `run_arm_pinned.py`, which pins the older version.

## 16. Learning the agent's strength during the batch (`online_calibration.py`)

The idea comes from TITRATE (an ICLR 2027 submission), which estimates a new agent's IRT ability
from the tasks run so far.
- **The ability is a logit shift.** With the predictor's step-0 logit as each task's offset, the
  ability is one logit shift, the same shift `--calibrate-from` fits from an earlier run.
- **Here it is learned during the batch.** Tasks run in a random order. Before each task, the shift
  is the MAP Rasch ability fitted on the runs that finished so far, each weighted by one over its
  chance of finishing, with a normal prior on the shift.
- **Each task's estimate stays unbiased.** The shift is fixed before the task starts, so its roulette
  estimate is unbiased given the past. The measured bias is at most 0.002 in every setting.
- **A first version failed.** It matched the running mean of the roulette estimates, which are
  heavy-tailed. The learned shift was still 1.5 logits off after 100 tasks, and compute was 96–98%.

| Setting | As trained | Earlier run's shift | **Learned during the batch** | + explore 2 / 5 | Earlier run, then learned | Oracle shift |
| --- | --- | --- | --- | --- | --- | --- |
| Qwen, 100 tasks, scout-seeded | 108% | 62.1% | **82.3%** | 91.5% / 108% | 61.2% | 55.5% |
| Qwen, 100 tasks, known tasks | 115% | 57.7% | **80.8%** | 86.0% / 100% | 56.9% | 50.9% |
| 37 Verified agents, 500 known tasks | 51.3% (worst 4.4×) | — | **46.3%** (worst 0.78×) | 50.8% / 57.0% | — | 43.0% |
| 34 agents, 500 new tasks, 3 scouts | 66.6% (worst 4.1×) | — | **60.2%** (worst 0.83×) | 64.9% / 71.4% | — | 56.1% |

The table reports compute for the reported width as a geometric mean. The Qwen rows use the
cost-aware policy at the runtime's kappa; the 500-task rows use tracking. "Explore B" keeps the
i-th task's reach probabilities at least B / i, so that the first tasks finish.

- **On 500 tasks it is insurance.** No agent costs more than full runs any more; before, two did,
  the worst at 4.4×. Learning the shift takes average compute about 60% of the way to the oracle.
  For a typical agent it is a wash: cheaper for 18 of 37 and 17 of 34 agents, median ratio 1.0.
- **On 100 tasks it gets halfway.** The shift is still about 0.6 logits off after 100 tasks. An
  earlier run's calibration stays much better (58–62% against 81–82%).
- **TITRATE's early exploration does not pay.** The shift converges faster (0.59 against 0.81 logits
  off after 25 Verified tasks), but the extra full runs cost more.
- **Starting from the earlier run's shift and updating it adds about 1 point.**
- **Coverage dips while the shift is learned:** 93% on 500 tasks and 90% on 100, against 94–95%
  for a fixed shift. A live version needs a fix first, such as a skew-aware interval or a minimum
  number of finished runs before the shift moves.

## 17. Does IRT add anything to the solve rate? (`irt_check.py`)

TITRATE, tinyBenchmarks and the IRT literature model a task's difficulty and an agent's ability. On
the 37 agents x 500 tasks of Verified:

- **Rasch difficulty ranks the tasks like the plain solve rate** (Spearman 0.999). When every agent
  ran every task, the task's solve count is all the Rasch model uses about it.
- **Discriminations vary.** The 2PL's median is 1.26, with the 10–90% range at 0.81–1.73.
- **Predicting a held-out agent's results, a 2PL adds nothing either.**
  - The solve rate over the other 36 agents gives AUC 0.9205, and Rasch 0.9206.
  - A 2PL at the agent's ability estimated from 25 of its runs gives 0.9205, against 0.9202 for the
    solve rate on the same tasks.
  - A 2PL at its exact ability gives 0.9216.

On known tasks, then, IRT difficulty is the solve rate the predictor already uses, and the
calibration shift is IRT's ability. What IRT can still add is section 16's ability learned during
the batch, a start for brand-new tasks (sections 3, 7 and 13), and a choice of which tasks to run.

## What this means

Early stopping saves compute for a new agent with a fair score whenever its tasks have been run
before, by other agents, by a few cheap scouts, or by an earlier version of the same agent. A
benchmark nobody has run needs seeding once; after that, every new agent costs less to evaluate. On
public benchmarks that publish per-task results for leaderboard systems, as SWE-bench does, the
seeding already exists.

A second lever is calibrating the predictor to the new agent with its own results on other tasks
of the same benchmark. That adds 14 to 24% on top of the earlier agents (section 8).

A third lever is independent of the estimator. Prompt caching reuses each run's earlier steps and
cuts its cost about six-fold, and early stopping's saving holds on top (section 12).

Reading the task, with hand-made features, an LLM's rating or an LLM's embedding, does not replace
earlier results. Jev, a one-pass decision model, is the first reader of the task to save anything
on brand-new tasks: 3 to 4% on average, and 6 to 8% with a head trained on its states. That is far
short of one cheap scout. Mid-run tests and readings of the agent's diff save nothing, even when
the reading is good: their signal comes too late in the run. Reading the agent's messages does
come early enough to help on known tasks, but at every step it costs more than it saves.

Live, the warm start from the agent's own earlier run worked end to end (section 15). In an A/B test
the baseline arm's full run is enough to evaluate each variant with about a tenth of the tokens and
an interval that covers. When nothing about the agent is known, its strength can be learned during
the batch (section 16). That is insurance on large batches, not a substitute for an earlier run on
small ones. IRT's difficulty is the solve rate the predictor already uses (section 17).

## What to try next

1. **Calibration learned during the evaluation, live.** Section 16 tests it offline, with finished
   runs weighted by their chance of finishing. It is insurance on 500 tasks and gets halfway on 100.
   Before it goes into the plug-in, fix its coverage dip, for example with a skew-aware interval or
   a minimum number of finished runs before the shift moves.
2. **A Jev head trained across benchmarks.** Trained on Verified alone, a head on JEV-27B's states
   reads tasks at AUC 0.76 to 0.77 (section 14); one cheap scout reaches 0.82. More benchmarks' tasks might
   close part of that gap, but SWE-rebench's issue texts would have to be downloaded first.
3. **More live runs per setup, and steadier single runs.** Section 15 has three scout seeds and two
   A/B arms, enough to check coverage but not to measure compute live. Next steps:
   - more seeds per setup;
   - a paired comparison of two arms on the same tasks;
   - a weight cap or the balanced design, against single surprises like seed 2's.

   The harness also needs a lasting fix for the Dec 4 opentelemetry break (`run_arm_pinned.py`).
4. **A cheaper progress reader.** "Is the agent on track?" helps on known tasks, but asking Jev at
   every step costs more than it saves (section 14). Options:
   - a smaller reader such as JEV-9B;
   - asking only when the predictor is unsure;
   - a reader that keeps its cache from one step to the next, as the agent's server does.

   Separately, confirm section 14's lead, "found the reference fix's code?" asked every 10th step,
   on another arm's runs.
5. **A feature choice fixed in advance for small training sets,** prompted by section 9's static
   columns.

## Limits

- **Sample sizes.**
  - Sections 1 to 3 replay logged runs of the 37 Verified agents, one run per task each.
  - Sections 4 to 6 use one model on 100 tasks, so their numbers are rough: single pairs in
    section 4 range from 54 to 96%, and section 6's intervals are wide.
  - On 100 tasks the fold seed of a cross-fitted regression alone moves compute by about 4
    points. That is why sections 4 and 5 average over 10 and 20 seeds.
- **Probes need the hidden tests to run during the evaluation.** Here, grading all 751 versions
  cost about a tenth of the agent runs. The whole live part cost about $16 on Modal.
- **Restarts restore only the repository.**
- **The cheapest scouts are cheapest in tokens.** Dollar costs depend on prices.
- **LLM ratings on Verified may be partly memory** (section 7). So may Jev's (section 13): its
  Qwen backbone has likely seen these public issues and fixes.
- **Sections 13 and 14's mid-run results come from one model's 99 runs.** Each variant's best
  setting of the stopping policy is chosen on the same runs, so single surprising results need other
  runs to confirm them.
- **Section 8's finished tasks are random,** unlike the runs a live evaluation finishes.
- **Sections 11 and 15 are single live runs.** There are three scout seeds and two A/B arms on 100
  tasks, and each arm's truth is one earlier full run.
- **Section 15's reference agent was one choice, made before looking at the variant arms:** the
  closest solve rate to the baseline run's.
- **Section 16's coverage dips** while the shift is learned (90–93%).

## Reproduce

The replays use `data/swebench_verified` and `data/predictor/runtime/all` from the README's
pipeline. The live runs (`data/probes`, about 460 MB) and Rishi's arms (`data/tool_ab`) are not in
the repository.

```bash
# Sections 1 to 3: replays of the 37 Verified agents
python -I predictor/task_features.py build && python -I predictor/task_features.py check
python -I predictor/new_tasks.py known
for k in 0 1 2 3 5 10 all; do python -I predictor/new_tasks.py new --priors $k; done
for s in random weakest strongest cheapest; do for k in 1 3; do
  python -I predictor/new_tasks.py new --priors $k --scouts $s; done; done
python -I predictor/new_tasks.py new --priors 0 --task-split random
python -I predictor/new_tasks.py new --priors 0 --task-cols patch tests issue hints   # also --guess-as offset, --task-split random
python -I predictor/new_tasks.py new --priors 0 --task-cols human
# for each data/predictor/new_tasks/predictions_<name>.pkl:
python -I predictor/evaluate.py data/predictor/new_tasks/predictions_<name>.pkl --name new_tasks_<name>
python -I predictor/oracle_shift.py data/predictor/new_tasks/predictions_<name>.pkl   # then evaluate.py on <name>_oracleshift
python -I predictor/adaptive_eval.py data/predictor/new_tasks/predictions_<name>.pkl --name new_tasks_<name> --floor 0.05 --prior 100
python -I predictor/new_tasks.py summary && python -I predictor/new_tasks.py checks

# Sections 4 to 6: the live run, in the environment of tool_ab/README.md
modal deploy tool_ab/serving/serve_qwen.py
python tool_ab/run_arm.py --arm baseline --slice 0:100 -w 16 -o data/probes/runs/baseline
python -I tool_ab/evaluate.py --preds data/probes/runs/baseline/preds.json --run-id final --out data/probes/eval -w 16
python tool_ab/convert.py --arm baseline --report data/probes/eval/final.json --runs data/probes/runs/baseline --out data/probes
python -I predictor/probes.py rounds && python -I predictor/probes.py grade --python "$(which python)" -w 16
python -I predictor/probes.py table && python -I predictor/probes.py report
python predictor/restarts.py plan && python predictor/restarts.py run -w 12 && python predictor/restarts.py grade -w 16
# in the project environment:
python -I predictor/probe_gain.py && python -I predictor/restarts.py report && python -I predictor/related_runs.py

# Section 7: LLM ratings from an OpenAI-compatible server (by default tool_ab's Qwen server)
python -I predictor/llm_difficulty.py rate && python -I predictor/llm_difficulty.py rate --method geval --max-tokens 700
python -I predictor/llm_difficulty.py table && python -I predictor/task_features.py build && python -I predictor/task_features.py check
for g in plain geval llm; do python -I predictor/new_tasks.py new --priors 0 --task-cols $g --guess-as offset; done
python -I predictor/new_tasks.py new --priors 0 --task-cols patch tests issue hints llm --guess-as offset
# Section 8
for k in 3 10; do python -I predictor/similar_agents.py base --priors $k; done
for k in 3 10 all; do python -I predictor/similar_agents.py weigh --priors $k; done
for k in 3 10 all; do python -I predictor/similar_agents_early.py build --priors $k; done
# Section 9 (each also with --drop-static)
python -I predictor/new_tasks_rebench.py known
for k in 0 1 3 10 all; do python -I predictor/new_tasks_rebench.py new --priors $k; done
# Section 10
python -I predictor/code_reader.py
# Section 11: build and check the runtime, then the live commands in results/live_seeded_search.md
python -I predictor/seeded_runtime.py build && python -I predictor/seeded_runtime.py check
# Section 7 on a Slurm cluster, offline: submit from a copy holding predictor/ and data/verified.parquet,
# then copy data/predictor/new_tasks/llm_{embed_q8,embed_q32}.npz and llm_geval_q32.jsonl back
sbatch -p <partition> --qos=<qos> --account=<account> --gres=gpu:<48 GB type>:1 predictor/babel_llm.sh embed8
sbatch -p <partition> --qos=<qos> --account=<account> --gres=gpu:<80 GB type>:1 predictor/babel_llm.sh embed32
sbatch -p <partition> --qos=<qos> --account=<account> --gres=gpu:<80 GB type>:1 predictor/babel_llm.sh geval32
for t in q8 q32; do python -I predictor/llm_embed.py table --tag $t; done
python -I predictor/llm_difficulty.py table && python -I predictor/task_features.py build && python -I predictor/task_features.py check
for g in emb8 emb32 geval32; do python -I predictor/new_tasks.py new --priors 0 --task-cols $g --guess-as offset; done
python -I predictor/new_tasks.py new --priors 0 --task-cols patch tests issue hints emb32 --guess-as offset
# Section 8's generalization: each mode with --priors 3, 10 and all
for m in verified rebench cross crossown; do python -I predictor/similar_agents_general.py $m --priors 3; done
# Section 12
python -I predictor/cache_cost.py costs && python -I predictor/cache_cost.py rescore
# Section 13: build the requests, copy them with predictor/ to the cluster copy, run there, copy the
# answers (data/predictor/jev/<set>_<tag>.jsonl) back. JEV_DIR and JEV_VENV point at a local copy of
# the checkpoint and a vLLM >= 0.31 environment
python -I predictor/jev_judge.py prepare
for s in tasks diffs; do sbatch -p <partition> --qos=<qos> --account=<account> --gres=gpu:1 \
  --constraint="<80 GB or larger>" predictor/babel_llm.sh jev $s; done   # JEV_TAG=j9 with JEV-9B
for t in j27 j9; do python -I predictor/jev_judge.py table --tag $t; python -I predictor/jev_judge.py gain --tag $t; done
python -I predictor/task_features.py build && python -I predictor/task_features.py check
python -I predictor/new_tasks.py new --priors 0 --task-cols jev27 --guess-as offset
python -I predictor/new_tasks.py new --priors 0 --task-cols patch tests issue hints jev27 --guess-as offset
python -I predictor/new_tasks.py new --priors 0 --task-cols jev27 --guess-as feature
for k in 1 3; do for g in offset feature; do
  python -I predictor/new_tasks.py new --priors $k --scouts cheapest --task-cols jev27 --guess-as $g; done; done
# Section 14: the states (an 80 GB GPU, --mem=128G) and the progress questions, on the cluster as above
python -I predictor/jev_judge.py prepare --sets progress   # -> progress.jsonl, found.jsonl
sbatch ... --mem=128G predictor/babel_llm.sh jev-embed      # -> data/predictor/jev/embed_j27.npz
for s in progress found; do sbatch ... predictor/babel_llm.sh jev $s; done
python -I predictor/jev_judge.py embed-table && python -I predictor/task_features.py build && python -I predictor/task_features.py check
for g in jevemb "jev27 jevemb" "patch tests issue hints jev27 jevemb" jevemb_p48; do
  python -I predictor/new_tasks.py new --priors 0 --task-cols $g --guess-as offset; done
for k in 1 3; do python -I predictor/new_tasks.py new --priors $k --scouts cheapest --task-cols jev27 jevemb --guess-as feature; done
python -I predictor/jev_judge.py progress && python -I predictor/jev_judge.py progress --smooth 5
for n in 1 5 10; do python -I predictor/jev_judge.py progress --every $n --charge; done
# Section 15: repeatability, the runtime warm-started by the baseline arm's run and its check, then the
# live commands in results/live_warm_start.md (predictor/run_arm_pinned.py while the Dec 4 break lasts)
python -I predictor/repeatability.py
python -I predictor/seeded_baseline_runtime.py build && python -I predictor/seeded_baseline_runtime.py check
# Section 16
python -I predictor/online_calibration.py
# Section 17
python -I predictor/irt_check.py
# Score every predictions file of sections 7 to 9 with evaluate.py (names as above), then:
python -I predictor/similar_agents.py summary && python -I predictor/similar_agents_early.py summary
python -I predictor/similar_agents_general.py summary && python -I predictor/new_tasks_rebench.py summary
python -I predictor/new_tasks.py summary
```

| Script | What it does |
| --- | --- |
| `new_tasks.py` | Agents and tasks held out; `--priors`, `--scouts`, `--task-cols`; `summary`; `checks` |
| `task_features.py` | Task features from SWE-bench Verified and how well they rank tasks |
| `related_runs.py` | Brand-new tasks with an earlier run of a related Qwen arm |
| `probes.py` | Grades every step's diff with the hidden tests; when they show the outcome |
| `probe_gain.py` | What the probes save, on known and new tasks |
| `restarts.py` | Midway restarts: plan, run, grade; `report` compares, costs and writes `results/restarts.csv` |
| `llm_difficulty.py` | An LLM's difficulty rating per task, plain or G-Eval, from any OpenAI-compatible server |
| `llm_embed.py` | An open model's embedding of each task (after Ge et al.), reduced to principal components |
| `babel_llm.sh` | Runs the rating and embedding offline on a Slurm GPU node with a shared model cache |
| `similar_agents.py`, `similar_agents_early.py` | Earlier agents weighted by resemblance; recalibration to the new agent |
| `similar_agents_general.py` | Whether that recalibration holds across agents, on SWE-rebench, and across benchmarks |
| `new_tasks_rebench.py` | Section 1's experiment on the SWE-rebench leaderboard |
| `code_reader.py` | Features of the agent's diff against the reference patch, mid-run |
| `seeded_runtime.py` | The plug-in's runtime for a seeded benchmark, and its offline check |
| `cache_cost.py` | What prompt caching does to a run's cost, and early stopping re-scored with cached costs |
| `jev_judge.py` | Jev's one-pass decisions on tasks, the agent's diffs and its progress; the states its head reads; `table`, `gain`, `progress` score them |
| `seeded_baseline_runtime.py` | The plug-in's runtime warm-started by the agent's own earlier run, and its offline check |
| `repeatability.py` | How often two runs of the same agent agree |
| `online_calibration.py` | The agent's strength learned during the batch, inside the roulette estimator |
| `irt_check.py` | Rasch and 2PL difficulty against the plain solve rate |
| `run_arm_pinned.py` | `tool_ab/run_arm.py` with the Dec 4 opentelemetry pin for Modal sandboxes |
