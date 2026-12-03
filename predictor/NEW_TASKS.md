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
  to 0.70) but saves nothing. Neither does the agent's strength by repository, the hidden tests run
  mid-run on new tasks, or restarting runs from the middle.
- **What brings the saving back on a benchmark nobody has run:**
  - Seed it once with a few cheap but competent agents: 3 of them bring later agents to 66%. Very
    weak ones do not help.
  - Reuse a run of an earlier version of the same agent. On Rishi's Qwen arms, one run of the arm
    that would come first brings the others to 62%. With 3 earlier agents added, they reach 57%,
    as good as all 37 agents (56%). The earlier version can differ in tools; it does not have to
    be the same setup.
- **Restarting from the middle is not a saving.** A restart from halfway costs 81% of a fresh run,
  because the second half of a run holds most of its tokens, and it mostly repeats the original
  result. It does show that a run's outcome is mostly decided by its halfway point.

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

| Earlier results on the same tasks | Compute | Coverage | First-guess AUC |
| --- | --- | --- | --- |
| None (recalibrated only) | 96.1% | 92.2% | 0.58 |
| 1 random earlier agent of the 37 | 76.9% | 93.5% | 0.70 |
| 3 random earlier agents | 67.6% | 94.0% | 0.77 |
| One run of another arm (all 18 directions) | 68.6% | 93.3% | 0.77 |
| One run of the same arm (the two baseline runs) | 70.2% | 94.6% | 0.77 |
| One run of the arm that would come first (baseline before a variant) | 62.4% | 94.1% | 0.81 |
| That run and 3 random earlier agents | 57.4% | 94.5% | 0.84 |
| All 37 agents | 56.3% | 94.8% | 0.86 |

- **An ablation does not need the same setup.** A run of the agent with other tools still carries
  most of what matters: one close relative is worth about two to three unrelated agents.
- **Sources add up.** A run of the earlier arm plus 3 random agents matches all 37 agents.
- **Single pairs vary.** With 100 tasks per run, single pairs range from 53% to 93%.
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

**What the probe saves** (`results/probe_gain.csv`): each predictor is recalibrated to this agent on
its other tasks, and the probe enters the same logistic regression.

| Starting predictor | Recalibrated | Recalibrated + probe |
| --- | --- | --- |
| Known tasks (solve rate of the 37 agents) | 61.4% (coverage 94.5%) | 57.1% (95.7%) |
| New tasks (no solve rate) | 92.0% (90.4%) | 94.7% (93.2%) |
| None (a constant first guess) | | 102.4% (93.8%) |

- **This agent needs the recalibration.** Without it, the known-task predictor costs 105% and its
  intervals cover 85%, as for Rishi's Qwen runs in the README.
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

## What this means

Early stopping saves compute for a new agent with a fair score whenever its tasks have been run
before, by other agents, by a few cheap scouts, or by an earlier version of the same agent. A
benchmark nobody has run needs seeding once; after that, every new agent costs less to evaluate. On
public benchmarks that publish per-task results for leaderboard systems, as SWE-bench does, the
seeding already exists.

## What to try next

1. **An LLM rating each task's difficulty** from the issue and code. It would need a first-guess
   AUC of about 0.8; the hand-made features reach 0.70. It is cheap to test on the 500 Verified
   tasks.
2. **A live seeded evaluation.** Seed a fresh set of tasks with one to three cheap scouts, then run
   a new agent with the stopping rule in the loop (Rishi's plug-in), to show the recommendation end
   to end.
3. **Weighting earlier agents by how much they resemble the new agent,** learned as its runs
   finish.
4. **A predictor that reads the agent's code mid-run.** The restarts say the signal is there; it is
   a bigger project, and it helps after the start, not the first guess.
5. **The cold-start curve on SWE-rebench** (36 configurations, 5 runs per task), to check that it
   holds on a second benchmark.

## Limits

- **Sample sizes.**
  - Sections 1 to 3 replay logged runs of the 37 Verified agents, one run per task each.
  - Sections 4 to 6 use one model on 100 tasks, so their numbers are rough: single pairs in
    section 4 range from 53 to 93%, and section 6's intervals are wide.
- **Probes need the hidden tests to run during the evaluation.** Here, grading all 751 versions
  cost about a tenth of the agent runs. The whole live part cost about $16 on Modal.
- **Restarts restore only the repository.**
- **The cheapest scouts are cheapest in tokens.** Dollar costs depend on prices.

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
```

| Script | What it does |
| --- | --- |
| `new_tasks.py` | Agents and tasks held out; `--priors`, `--scouts`, `--task-cols`; `summary`; `checks` |
| `task_features.py` | Task features from SWE-bench Verified and how well they rank tasks |
| `related_runs.py` | Brand-new tasks with an earlier run of a related Qwen arm |
| `probes.py` | Grades every step's diff with the hidden tests; when they show the outcome |
| `probe_gain.py` | What the probes save, on known and new tasks |
| `restarts.py` | Midway restarts: plan, run, grade; `report` compares, costs and writes `results/restarts.csv` |
