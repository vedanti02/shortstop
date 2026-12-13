# Terminal-Bench 2.0 as a second benchmark: feasibility (Step 8, phase 1)

Reviewers will ask whether our results hold beyond SWE-bench. EarlyEval (arXiv 2609.02783) reports
on TerminalBench and TITRATE on Terminal-Bench 2.0, so it is the natural second benchmark. This
note checks, without the full download, whether the public leaderboard runs
(`harborframework/terminal-bench-2-leaderboard`) can support our replays, and plans phase 2.

Phase 1 used the Hugging Face API for the file listing and a 36 MB sample (49 MB on disk) in
`data/tb2_sample/`: the dataset card, every submission's metadata, every job's summary, and one
passing and one failing trial of each submission. Checked on Dec 12, 2026, at revision
`572b2614` of `main`.

## In short

- **It is feasible, and phase 2 fits on the laptop.** The licence is Apache-2.0. Every one of the
  32,803 trials (75 agent+model submissions × 89 tasks, mostly 5 trials each) has its pass/fail
  recorded. **43 submissions (18,563 trials) have per-step logs** that can be replayed, and 28
  of them log tokens per step. Phase 2 needs 5.7 GB of the dataset's 40 GB (109K files), under
  2 GB of disk if raw logs are deleted after conversion, and about half a day, mostly downloading.
  Babel is not needed.
- **The outcomes alone look like SWE-bench's, with more luck.** On development agents, other
  agents' solve rate predicts a run nearly as well as on SWE-bench Verified (AUC 0.89 against
  0.92). Luck, meaning the same agent passing a task on one trial and failing it on another, is
  37% of the outcome variance (30% on the SWE-rebench leaderboard). Step-0 methods should be
  strong here too.
- **Many runs end at the time limit.** 13% of trials hit the agent time limit, and only 16% of
  those pass, against 72% of trials without an error. Time used is an in-run signal our SWE-bench
  replays did not have, though it arrives late. Whether it changes the paper's "the outcome shows
  up at the very end" finding is what Step 8b tests.
- **Formats are the main cost.** Tiers 1–2 use 13 log formats. Harbor's ATIF covers 23 of the 43
  submissions, and a prototype converter for it already works on the sample.
- **Decisions for the user:**
  1. Approve or redraw the proposed development/test split (`split.csv`, section 6c) before any
     phase-2 data is read.
  2. Decide whether to include the two agents that log one folder per step (BashAgent, Simplai).
     They are half of the files to download.

## 1. The dataset

| | |
| --- | --- |
| Repository | `harborframework/terminal-bench-2-leaderboard`, a public Hugging Face dataset, not gated. Pinned to `main` at `572b2614be2c0cb2527e14f5b1e4026f1072e6c1` (May 15, 2026) |
| Licence | Apache-2.0: the dataset card's front matter (`license: apache-2.0`) and its tag. No separate terms per submission |
| Status | Frozen. 87 commits from Dec 24, 2025 to May 15, 2026. The card says submissions closed in mid-May pending a new process with an integrity policy. The side branches add no submission that `main` lacks |
| Size | 40.25 GB in 513,090 files on `main` (27.8 GB in LFS); 122 GB of storage counting history. The survey's "≥4.4 GB, >100K files" (predictor/README.md) came from a listing capped at 100K files |
| Submissions | 75 agent+model combinations: about 50 scaffolds and 28 models, with 8 submissions using several models. Jobs ran from Nov 13, 2025 to May 12, 2026 |
| Tasks | 89, the same for every submission |
| Trials | 32,803. 70 submissions have 5 per task (445 trials); JJAgent has 10 (two configurations, 890); grok-cli has 5–6 (496); Mux GPT-5.2, Mux Claude Opus 4.5 and OpenCode Claude Opus 4.5 have 1 (89) |
| Scores | 0.09 to 0.91 per submission, median 0.69, so strong agents dominate |

Layout: `submissions/terminal-bench/2.0/<agent>__<model>/` holds `metadata.yaml` and one or more
Harbor job folders. Each job has `config.json` and `result.json`, plus one folder per trial
(`<task>__<id>/`) holding `result.json`, `config.json`, `exception.txt`, `agent/` (the agent's
logs), `verifier/` (`reward.txt`, `ctrf.json`, `test-stdout.txt`) and sometimes `artifacts/`.

## 2. Where pass/fail, errors and cost are recorded

1. **The trial's `result.json`** (32,803 files, 155 MB). Pass/fail is
   `verifier_result.rewards.reward`, 0.0 or 1.0, and null when the run failed before grading.
   The file also has `exception_info.exception_type`, `agent_result` (`n_input_tokens`,
   `n_cache_tokens`, `n_output_tokens`, `cost_usd`), timestamps for each phase, the agent and
   model, and the timeout settings. Validation required `timeout_multiplier = 1.0` and no timeout
   or resource overrides.
2. **`verifier/reward.txt`** holds `1` or `0`. **`verifier/ctrf.json`** holds each hidden test's
   result.
3. **The job's `result.json`** (244 files, 2.3 MB). `stats.evals.<eval>.reward_stats.reward` lists
   every trial name under its reward, and `exception_stats` under its error type. Together they
   cover 31,828 trials (97%). Crux and WozCode Opus 4.6 have no job-level stats, and Capy Opus
   4.6, BashAgent and NexAU-AHE miss 60, 17 and 8 trials.

**A missing reward counts as a failure**, as on the leaderboard. vix's 440 graded trials average
0.909, and 0.909 × 440/445 = 0.899, its published 89.9%.

Of the 31,828 trials with a job-level record:
- 858 (2.7%) have no reward;
- 4,233 (13.3%) hit the agent time limit (`AgentTimeoutError`);
- about 1,000 (3.2%) end in another error, mostly infrastructure: `RuntimeError` 469,
  `NonZeroAgentExitCodeError` 236, `AgentSetupTimeoutError` 116, `VerifierTimeoutError` 87,
  `EnvironmentStartTimeoutError` 34, `DaytonaError` 33, and 9 rarer types.

**The token totals in `result.json` cannot be used across agents.** In the sampled trials they
are present for 27 of the 75 submissions and absent for 39. For 9 they are zero or far too small:
vix reports 18 input tokens, because cache reads are counted separately. The per-step logs are
the better source of cost.

## 3. Which agents have usable per-step logs

Two sampled trials of every submission were read (`formats.py`) and each submission was given a
tier (`usability.py`, which records the evidence). Sizes and coverage come from the full listing.

| Tier | What the log has | Submissions | Trials | Trials with the log | Primary logs |
| --- | --- | --- | --- | --- | --- |
| 1 | steps with actions, outputs and per-step token counts | 28 | 11,443 | 11,169 | 4.14 GB, 15,748 files |
| 2 | steps with actions and outputs; tokens missing, zero or partial, so estimated | 15 | 7,120 | 7,005 | 1.39 GB, 60,650 files |
| 3 | free text, console output or only the final message | 22 | 9,790 | 9,214 | 8.85 GB (8.0 GB from one agent) |
| 4 | no agent log | 10 | 4,450 | 0 | – |

**The formats in tiers 1–2:**

- **ATIF**, Harbor's Agent Trajectory Interchange Format (`agent/trajectory.json`, v1.2–v1.6), in
  23 submissions:
  - Terminus 2 with 7 models, Terminus-KIRA (2), Meta-Harness, Judy (2) and vix;
  - Gemini CLI 3.1 Pro and WozCode Opus 4.6, both converted by Harbor;
  - JJAgent, Deep-Agents, NexAU-AHE and Wecode;
  - CodeBrain (3), whose ATIF v1.4 sits inside the agent's own JSON.

  Each step has a message, tool calls, an observation and metrics (`prompt_tokens`,
  `completion_tokens`, `cached_tokens`, `cost_usd`). The metrics are real for 14 submissions.
  The rest log zeros (Terminus 2 GLM-5), only new tokens (MiniMax served through Ollama), metrics
  on some steps only (JJAgent), or none (Deep-Agents, NexAU-AHE, Wecode, CodeBrain).
- **Claude Code stream-json**, with usage per message, in 4 submissions:
  - ClaudeCode GLM-4.7 (its ATIF has zeros);
  - WOZCODE Opus 4.7;
  - cchuter;
  - Polaris.
- **One-off formats with usage per call**, one submission each unless noted:
  - Gemini CLI Flash (`gemini-cli.trajectory.json`);
  - grok-cli (JSON stream);
  - Mux (JSON events; 4 submissions);
  - hookele (JSONL);
  - OpenCode (JSON events);
  - clnkr (events plus chat);
  - Capy GPT-5.5 (key=value events with tokens per iteration, tool names, argument and result
    previews, and error flags).
- **One-off formats without tokens:**
  - Simple-Codex (a Codex transcript with exit codes);
  - dakou (a list of chat messages);
  - BashAgent and Simplai (one `episode-N/` folder with `prompt.txt` and `response.txt` per step;
    27,000 folders);
  - LemonCode and LemonHarness (log lines with tool calls, results and exit codes).

**How the formats differ, where it matters for features:**

- **What a step is.** A step is one model call in every format. But Terminus types several
  batches of keystrokes per call, while tool-call agents usually run one tool. In the sample the
  median is 23 steps per trial (range 1–93).
- **Exit codes.** Tool-call agents log them: 62% of sampled runs show a non-zero exit. The
  Terminus family never does, because it reads a tmux screen.
- **Token conventions.** In litellm-style logs (Terminus), `prompt_tokens` includes cached tokens.
  Anthropic-style logs (vix, the Claude Code streams) count cache reads and writes separately, so
  tokens in = input + cache reads + cache writes.
- **Missing logs.** grok-cli has a log for 310 of its 496 trials. CodeBrain (3) and WOZCODE have
  one for 92–93%, Mux Claude Opus 4.5 for 91%, and Mux GPT-5.2 for 88%. Every other tier-1–2
  submission has a log for at least 97%.

Tiers 3–4 (32 submissions) give outcomes only. They feed the task history.

**Prototype conversion.** `convert_atif.py` converts all 46 sampled ATIF trials (23 submissions)
into the shared step format, and `predictor/step_features.py` runs on them unchanged. This table
gives the share of runs whose count is above zero by the last step:

| Count (step_features.py) | Terminus family (22 runs, 11 submissions) | Tool-call agents (24 runs, 12 submissions) |
| --- | --- | --- |
| edits | 91% | 75% |
| errors (Traceback, Error, FAILED) | 82% | 75% |
| non-zero exits | 0% (not logged) | 62% |
| test runs (pytest, unittest, ...) | 18% | 4% |
| repeated commands | 45% | 42% |
| git diffs | 0% | 0% |

The general counts carry over. The Python-specific ones (test runs, git diffs) mostly do not,
because Terminal-Bench tasks are not Python repositories.

## 4. How big the subset is

| Part | Files | Size |
| --- | --- | --- |
| Every trial's `result.json` (outcome, errors, timing, logged totals) | 32,803 | 155 MB |
| Tier-1 step logs | 15,748 | 4.14 GB |
| Tier-2 step logs | 60,650 (54,472 are BashAgent's and Simplai's episode files) | 1.39 GB |
| **Phase 2 total** | **109,201** | **5.7 GB (14% of the dataset)** |

- The largest single submission's logs take 661 MB (AfterQuery GPT-OSS-20B, with its
  summarization calls).
- Converted, the 18,563 trials at the sample's 27.5 steps per trial come to about 0.5M steps.
  At the sample's 330 bytes per compressed step that is about 0.2 GB, plus about 0.12 GB of
  features. The SWE-rebench leaderboard, for scale, was 18,468 runs and 1.0M steps.
- Without BashAgent and Simplai: about 55K files.
- Only the outcomes: 155 MB, or 2.3 MB of job files for 97% of trials.

## 5. What the outcomes already show (development agents only)

These are computed on the 32 development agents with job-level results (the split is in section
6c), never on test agents. They use other development and history agents for the task history,
and never a twin of the agent (`preview_outcomes.py`).

| Median over development agents | Terminal-Bench 2.0 | For comparison |
| --- | --- | --- |
| Luck: within-task variance across an agent's trials / its outcome variance | 37% | 30% SWE-rebench leaderboard |
| Two trials of the same task agree | 85% (59% by chance) | 90% Nebius OpenHands, 77% our Qwen (A3) |
| Tasks with the same result on all 5 trials | 69% | 72% Nebius (A3) |
| Other agents' solve rate as the step-0 prediction: AUC | 0.887 | 0.92 SWE-bench Verified |
| its Brier score: raw / recalibrated to the agent / luck floor | 0.145 / 0.118 / 0.076 | 0.126 for held-out LightGBM on Verified |
| Brier score of a constant (the agent's own rate) | 0.215 | |

"Recalibrated" fits the raw rate to the agent's own trials, in sample, so it is optimistic.
"Luck floor" is the within-task variance, which no step-0 prediction can remove.

- **Task history again carries most of the step-0 information.** Calibrating to the agent
  matters (C1): the raw rate misjudges both strong and weak agents. For example, vix's raw Brier
  score is 0.170, worse than a constant's 0.091.
- **Luck is a larger share than on SWE-bench.** Even a perfect step-0 prediction leaves a Brier
  score of about 0.076.
- **Hitting the time limit usually means failing.** Of the 27,734 development and history
  trials with job records, 12.9% hit it and only 16% of those pass, against 72% of trials without
  an error.

## 6. Plan for phase 2

### (a) Conversion into the shared trajectory format

`terminal_bench/convert_tb2.py` extends `convert_atif.py` to every tier-1–2 format.

**Input and output**
- It reads from the pinned revision, one submission at a time: it downloads that submission's
  `result.json` files and primary logs (the `TIERS` table in `usability.py`), converts them, and
  deletes the raw files.
- Development agents go to `data/tb2/dev/<submission>.jsonl.gz`. Test agents go to
  `data/tb2/test/`, which stays closed until the freeze (6c).
- `data/tb2/outcomes.parquet` keeps every trial (reward, error, logged totals, timing, role).

**Steps** follow the README's shared contract:
- One step is one model call.
- `action` is the tool calls rewritten as the equivalent shell command. This reuses
  `predictor/convert_rebench_lb.py`'s `shell_command` and adds Terminal-Bench's tool names:
  Terminus `keystrokes`, `terminal`, `run_shell_command`, `exec`.
- `observation` is the tool output, clipped to 3,000 characters at each end. It starts with
  `<returncode>N</returncode>` whenever the log shows the exit code.

**Tokens**
- Logged: tokens in = prompt + cache reads + cache writes, following each format's convention
  (section 3); tokens out = completion.
- Estimated (tier 2): characters / 4 of the context so far and of the step, scaled to the trial's
  logged total when `final_metrics` or `result.json` has one, as for the SWE-rebench conversion.
  The context estimate restarts after a summarization call.

**Identifiers and outcomes**
- `task_id` is `<task>@<trial id>`, `agent` is the submission name, and `outcome` is 1 if the
  reward is 1, else 0 (a missing reward counts as 0).
- Extra fields: `elapsed_s`, `tokens_logged`.
- A trial without a usable log (389 trials, 2.1% of tiers 1–2) is kept as a one-step run. Its
  cost is the trial's logged total, or the agent's median, so every agent's true score stays the
  leaderboard's.

**Checks before use**
- Outcomes must equal the job-level `reward_stats` for all covered trials.
- Each agent's mean must equal its leaderboard score.
- Steps per trial must match `n_episodes` (Terminus).
- Summed tokens must match `final_metrics`.

**Order of work**
1. ATIF: 23 submissions; the prototype is done.
2. Claude Code stream-json: 4 submissions.
3. The 11 other formats, covering 16 submissions.

The test agents need these parsers: ATIF, Claude Code stream (Polaris), Gemini CLI, Mux,
OpenCode and Capy.

### (b) Benchmark-agnostic step features and task history

**Base.** `predictor/step_features.py` runs unchanged. Its `--meta` table has no Terminal-Bench
tasks, so the gold group is empty, and training uses `--features process`. The kept counts are:
- step count, tokens so far, context tokens, mean output tokens;
- edits, errors, repeated and consecutive repeated commands, steps since the last edit;
- last output length;
- test runs and the last test status, where visible.

**Additions** in a thin wrapper, `terminal_bench/step_features_tb2.py`, which reuses the same
`RunFeatures` loop so offline and live features stay identical:
1. **Exit codes, when the format logs them.** For Terminus and other formats without exit codes,
   `nonzero_exits` and `last_nonzero_exit` are missing (NaN), not 0.
2. **Shell errors read from the output, for every format:** `command not found`, `No such file
   or directory`, `Permission denied`, `Segmentation fault`, `Killed`, `fatal:`, `error:`.
3. **Check runs.** A broader pattern catches the agent's own checks (pytest, unittest, make
   test/check, ctest, cargo test, go test, npm test, scripts named test\*, check\* or verify\*,
   `py_compile`), along with the last check's status.
4. **Time.** Elapsed wall-clock time, and its share of the task's agent time limit. The limit
   comes from the task definition and is the same for every agent.
5. **Task history.** Other agents' solve rate on the task over all their trials (development and
   history agents), cross-fitted for training rows as in `train_lgbm.py`, plus the number of
   agents behind it. History agents have no step rows, so a ~20-line wrapper around
   `train_lgbm.py` adds their columns to the solve-rate table.

**Never used:**
- the task's reference solution (`solution.sh`) and its tests;
- anything under `verifier/`, which only exists after the run;
- the agent's own other trials of the task. Those are a separate warm-start design (6e).

### (c) Development/test split by agent

**The proposed split** is `terminal_bench/split.csv`, drawn by `split.py` with seed 20261212.

| Role | Submissions | Trials | Scores | Use |
| --- | --- | --- | --- | --- |
| dev | 33 | 14,469 | 0.17–0.91 | training, tuning, Step 8b, development replays |
| test | 10 | 4,094 | 0.18–0.84 | one replay with everything frozen |
| history | 32 | 14,240 | 0.09–0.85 | outcomes only, as task history for dev and test |

**The ten test agents**, all tier 1 with a log for at least 95% of trials, were drawn at random
within thirds of the leaderboard score:
- Capy GPT-5.5
- Gemini CLI Gemini-3-Flash
- Judy Claude Opus 4.6
- Judy Gemini-3.1-Pro
- Mux Claude Opus 4.6
- OpenCode Claude Opus 4.5
- Polaris (several models)
- Terminus 2 Claude Opus 4.6
- Terminus 2 Kimi-k2.5
- terminus-2 AfterQuery GPT-OSS-20B

**Rules**
- **Twins stay together.** Near-identical submissions (same scaffold family, same model) go to
  the same side, so a test agent's twin never supplies its task history: CodeBrain-1/1.5,
  LemonCode/LemonHarness, Terminus-KIRA/Meta-Harness.
- **Task history for test agents** comes from development and history agents only, never from
  other test agents. The frozen predictor then sees what it was built with.
- **Until the freeze, nothing reads the test agents' logs or per-trial outcomes.** Phase 1 read
  two sampled trials of every submission to identify formats, before the split was drawn. Nothing
  was fitted on them, and phase 2 ignores those files. The split itself uses only the public
  leaderboard score, for stratifying.
- **The freeze** saves everything to `terminal_bench/frozen.json`, committed before the test
  replay: the features, the LightGBM settings, the calibration rule, κ for each method and the
  design settings. Then the test replay runs once and is reported as it comes out.

### (d) The early-signal test (Step 8b), on development agents

**Predictor.** LightGBM with the process features and task history (`train_lgbm.py` settings),
with one development agent held out at a time; twin groups are held out together.

**Measures**, on the same definitions as SWE-bench:
- Brier skill = 1 − Brier(at a point) / Brier(step 0), at 10, 25, 50 and 75% of a run, by steps
  (`evaluate.py`'s signal table) and by tokens (`deep_dive.py`'s `analysis_arrival`).
- The share of the step-0 uncertainty still unresolved one step before the end,
  Brier(last step) / Brier(step 0). This is 87% on SWE-bench Verified (paper §5.2) and 89% on the
  SWE-rebench leaderboard.

**Comparators.** On SWE-bench, held-out LightGBM with process features (no reference fix)
reaches a skill of 2.4, 4.6, 6.4 and 6.9% at 10, 25, 50 and 75%.

**Decision rule, fixed now:**
- **Like SWE-bench:** the unresolved share is ≥ 80% and the skill at 50% is ≤ 10%.
- **Early signal:** the unresolved share is ≤ 65% or the skill at 50% is ≥ 20%.
- **Inconclusive:** anything in between.

Step 8c runs in every case. 8b is reported three ways: for the Terminus family and tool-call
agents separately (exit codes visible or not), and with and without the time features, so that
the time-limit signal can be told apart from general progress.

### (e) Replay comparison at matched precision (Step 8c)

**Pipeline**
1. **Predictions:** from (d) for development agents (held out one at a time), and from the frozen
   predictor for test agents.
2. **Remaining cost:** `predictor/cost_aware.py --cost-features process --threads 2`.
3. **Replays:** `predictor/baselines.py`. In the working tree, other agents are extending it to
   run PPI, active PPI, stratified active PPI, PPI++ and stratified PPI++ next to our `in-run` and
   `in-run, stratified` designs, all on the same inputs and scored the same way. Phase 2 should
   use the committed version.

**Metrics**
- Relative compute: variance × cost for the reported 95% interval width, relative to full runs.
- `relative_compute_actual` and coverage.
- Geometric means over agents, and baselines.py's paired summary: the ratio of in-run
  (stratified) to the best step-0 method, with a bootstrap interval over agents and a sign test.

**Tuning κ.** On development agents, κ is tuned with one agent held out at a time. For test
agents, one κ per method is chosen on all development agents and applied once. baselines.py's
`--tuning` option may already do this with a development-only grid; otherwise it takes a short
wrapper.

**Resampling unit.** Each trial is a run, resampled as on the SWE-rebench leaderboard (110 tasks
× 5 runs), so the numbers compare with predictor/README.md's SWE-rebench section. A robustness
check resamples whole tasks with their 5 trials.

**Sensitivity checks**
- Development tier-1 agents rerun with characters/4 costs, to see whether estimated costs change
  any conclusion.
- Infrastructure-error trials excluded.
- The task history with and without the history agents.

**An optional design that Terminal-Bench makes natural.** The leaderboard requires at least 5
trials per task, so an agent's own first trial is a warm start for its other four. Two trials
agree 85% of the time. A3 found that one earlier run of a repeatable agent brings compute to
40–47%.

### (f) Disk and compute

| Step | Disk | Time, one process |
| --- | --- | --- |
| Download, streamed one submission at a time | ≤ 0.7 GB of raw logs at once | about 2 h for 109K files at phase 1's rate (1,759 files in 2 min with 4 download threads); longer if the Hub throttles anonymous requests, which a free token raises |
| Conversion and outcomes table | about 0.4 GB | 20–40 min |
| Step features | about 0.15 GB | about 10 min |
| LightGBM: 33 development folds and the frozen model | < 0.1 GB | about 30 min at 2 threads |
| cost_aware.py and baselines.py, 1,000 replicates | < 0.1 GB | about 1 h |
| **Total** | **under 2 GB, or 6 GB if the raw logs are kept** | **about half a day, mostly downloading** |

**Phase 2 fits on this laptop** (16 GB free, 12 cores shared). Babel is not needed. It would
only help for many more seeds or replicates, and its compute nodes would still need the data
copied in from a node with internet.

One adjustment for the shared machine: `train_lgbm.py` hard-codes 12 LightGBM threads, so phase 2
sets a lower count through a wrapper. `cost_aware.py` already has `--threads`.

## 7. Risks and caveats

- **Format work.**
  - There are 13 formats in tiers 1–2. The one-off parsers take about a day, and each needs the
    checks in 6a.
  - Steps mean different things across scaffolds. Features are counted per step and per token,
    and calibrating to the agent absorbs level differences.
- **Statistics.**
  - There are only 89 tasks, so each agent's interval is wide. Compare methods paired over agents.
  - Scores skew high (median 0.69). When an agent passes almost everything, the variance of
    its outcomes is small and any prediction error dominates: the weak-agent problem, seen from
    the other side. Report per agent.
- **Data.**
  - Tier-2 costs are estimates. grok-cli lacks logs for 38% of its trials.
  - Wecode's trial folders contain copies of the task's tests (`agent/task-meta/tests/`,
    including `test_outputs.py` and `private_test.tar.gz`). It is a development agent; check how
    it used them before relying on it, and consider leaving it out.
  - The card announces an integrity policy, and some submissions may be withdrawn. The pinned
    revision keeps phase 2 reproducible.
  - `result.json` files hold submitters' local paths (`trial_uri`). The converted files keep none.

## 8. Files

Every script reads the downloaded files as data only and never executes them. Run them from the
repo root as `.venv/bin/python -I terminal_bench/<script>.py <args>`, in this order:

| Script | What it does | Output |
| --- | --- | --- |
| `inventory.py data/tb2_sample` | lists every file and size through the API (about 2 min) | `data/tb2_sample/tree.parquet`, `results/inventory_by_submission.csv` |
| `layout.py data/tb2_sample/tree.parquet` | what each submission keeps in a trial folder | `results/trial_layout.csv` |
| `fetch_sample.py data/tb2_sample meta` then `... trials` | the card, metadata and job results (2.9 MB), then 2 trials per submission (24 MB), with a 190 MB cap | `data/tb2_sample/submissions/...` |
| `outcomes.py data/tb2_sample` | every trial's outcome from the job files, checked against the listing | `data/tb2_sample/outcomes_from_jobs.parquet`, `results/outcomes_by_submission.csv` |
| `formats.py data/tb2_sample` | parses each sampled trial's logs: format, steps, token fields | `results/format_probe.csv` |
| `usability.py data/tb2_sample` | the tier table with its evidence, coverage and sizes from the listing | `results/usability.csv` |
| `split.py` | the proposed development/test split | `split.csv` |
| `preview_outcomes.py data/tb2_sample` | luck and task history, development agents only | `results/preview_outcomes.csv` |
| `convert_atif.py data/tb2_sample --out data/tb2_sample/steps_sample` | prototype ATIF converter on the sample; then `predictor/step_features.py --data data/tb2_sample/steps_sample --meta data/meta/swebench_verified.parquet --out data/tb2_sample/steps_sample/features_rich.pkl --workers 1` | `data/tb2_sample/steps_sample/` |
| `peek.py <file>` | prints a downloaded file safely (control characters escaped) or its JSON shape | – |

`data/tb2_sample/` (36 MB, 49 MB on disk) is not committed. `fetch_sample.py` pins the revision.
