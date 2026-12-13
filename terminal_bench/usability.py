"""Which submissions have usable per-step logs, and how much phase 2 must download.

    .venv/bin/python -I terminal_bench/usability.py data/tb2_sample

The tier of each submission was set by reading two sampled trials of it (one passing, one
failing; fetch_sample.py, formats.py) and is recorded in TIERS below with the evidence:

    1  structured steps (actions and outputs) with per-step token counts in the log
    2  structured steps, but token counts missing, zero or partial: tokens are estimated as
       characters / 4 and scaled to the trial's logged total where result.json has one
    3  free-text or console output only (a per-agent parser would be needed), or only the final
       message; outcome-only in phase 2
    4  no agent log at all; outcome-only

For every submission the listing (tree.parquet) gives how many trials have the primary log and
its total size, so the phase-2 download is known before it starts.

Output: terminal_bench/results/usability.csv and the totals printed.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).parent / "results"

ATIF = r"^agent/trajectory\.json$"
ATIF_SUMMARIES = r"^agent/trajectory(\.summarization-\d+-(summary|answers|questions))?\.json$"
EPISODES = r"^agent/episode-\d+/(prompt|response)\.txt$"

# submission: (tier, primary log regex within the trial folder, format, how tokens are obtained)
TIERS = {
    # Tier 1: ATIF trajectory.json with real per-step metrics
    "Terminus2__Claude-Opus-4.6": (1, ATIF, "ATIF v1.6", "prompt+completion per step"),
    "Terminus2__DeepSeek-V3.2": (1, ATIF, "ATIF v1.5", "prompt+completion per step"),
    "Terminus2__GLM-4.7": (1, ATIF, "ATIF v1.5", "prompt+completion per step"),
    "Terminus2__GPT-5.3-Codex": (1, ATIF, "ATIF v1.6", "prompt+completion per step"),
    "Terminus2__Kimi-k2.5": (1, ATIF, "ATIF v1.5", "prompt+completion per step"),
    "terminus-2__AfterQuery-GPT-OSS-20B": (1, ATIF_SUMMARIES, "ATIF v1.6 + summarization calls",
                                           "prompt+completion per step"),
    "Terminus-KIRA__Claude-Opus-4.6": (1, ATIF, "ATIF v1.5", "prompt+completion per step"),
    "Terminus-KIRA__Gemini-3.1-Pro-Preview": (1, ATIF, "ATIF v1.5", "prompt+completion per step"),
    "Meta-Harness__Claude-Opus-4.6": (1, ATIF, "ATIF v1.6", "prompt+completion per step"),
    "Judy__Claude-Opus-4.6": (1, ATIF, "ATIF v1.5", "prompt+completion per step"),
    "Judy__Gemini-3.1-Pro-Preview": (1, ATIF, "ATIF v1.5", "prompt+completion per step"),
    "Gemini_CLI__Gemini-3.1-Pro-Preview": (1, ATIF, "ATIF v1.6 (from Gemini CLI)", "prompt+completion per step"),
    "WozCode__Claude-Opus-4.6": (1, ATIF, "ATIF v1.2 (from Claude Code)", "prompt+completion per step"),
    "vix__claude-opus-4-7": (1, ATIF, "ATIF v1.6", "prompt is uncached only: add cached_tokens"),
    # Tier 1: CLI logs with per-call usage
    "Gemini_CLI__Gemini-3-Flash-Preview": (1, r"^agent/gemini-cli\.trajectory\.json$", "Gemini CLI messages",
                                           "tokens per message"),
    "ClaudeCode__GLM-4.7": (1, r"^agent/claude-code\.txt$", "Claude Code stream-json",
                            "usage per assistant message (its ATIF has zeros)"),
    "WOZCODE__Claude-Opus-4-7": (1, r"^agent/command-1/stdout\.txt$", "Claude Code stream-json",
                                 "usage incl. cache read/creation"),
    "cchuter__minimax-m2.5": (1, r"^agent/blobfish-output\.txt$", "Claude Code stream-json", "usage per message"),
    "Polaris__Claude-Opus-4.7-GPT-5.5-Gemini-3.1-Pro": (1, r"^agent/polaris\.txt$",
                                                        "Claude Code stream-json after a header line",
                                                        "usage incl. cache read/creation"),
    "grok-cli__grok-4.20-0309-reasoning": (1, r"^agent/runtime/stdout\.txt$", "grok-cli JSON stream",
                                           "usage per step_finish"),
    "Mux__GPT-5.3-Codex": (1, r"^agent/command-0/stdout\.txt$", "Mux JSON events", "usage events"),
    "Mux__Claude-Opus-4.6": (1, r"^agent/command-0/stdout\.txt$", "Mux JSON events", "usage events"),
    "Mux__GPT-5.2": (1, r"^agent/command-0/stdout\.txt$", "Mux JSON events", "usage events"),
    "Mux__Claude-Opus-4.5": (1, r"^agent/command-0/stdout\.txt$", "Mux JSON events", "usage events"),
    "hookele__gpt5.1-codex-mini": (1, r"^agent/\.hookele/traj\.jsonl$", "hookele JSONL", "usage per llm_call"),
    "OpenCode__Claude-Opus-4.5": (1, r"^agent/opencode\.txt$", "OpenCode JSON events", "tokens per step_finish"),
    "clnkr__GPT-5.5": (1, r"^artifacts/clnkr-(events\.jsonl|trajectory\.json)$", "clnkr events + chat",
                       "usage per response"),
    "Capy__GPT-5.5": (1, r"^agent/command-0/stdout\.txt$", "key=value event log (previews only)",
                      "tokens per iteration"),
    # Tier 2: structured steps, tokens estimated
    "Terminus2__GLM-5": (2, ATIF_SUMMARIES, "ATIF v1.5", "logged as 0: estimate"),
    "Terminus2__Minimax-m2.5": (2, ATIF, "ATIF v1.5", "new tokens only (no context): estimate"),
    "JJAgent__Multiple": (2, ATIF, "ATIF v1.5, several models", "on some steps only; totals in final_metrics"),
    "Deep-Agents__GPT-5.2-Codex": (2, ATIF, "ATIF v1.2", "none: estimate"),
    "NexAU-AHE__gpt-5.5": (2, ATIF, "ATIF v1.6", "none: estimate"),
    "Wecode__GPT-5.5": (2, ATIF, "ATIF v1.6", "none: estimate, scale to result.json total"),
    "Simple-Codex__GPT-5.3-Codex": (2, r"^agent/codex\.txt$", "Codex text transcript (ATIF for 348 trials)",
                                    "none: estimate, scale to result.json total"),
    "CodeBrain-1__GPT-5.3-Codex": (2, ATIF, "ATIF v1.4 nested in agent JSON", "none: estimate"),
    "CodeBrain-1__Gemini-3-Pro-Preview": (2, ATIF, "ATIF v1.4 nested in agent JSON", "none: estimate"),
    "CodeBrain-1.5__GPT-5.3-Codex": (2, ATIF, "ATIF v1.4 nested in agent JSON", "none: estimate"),
    "dakou__qwen3-coder-480b": (2, r"^agent/trial\.log$", "chat messages (JSON list)", "none: estimate"),
    "BashAgent__TermiGen-32B": (2, EPISODES, "episode prompt/response text", "estimate, scale to total"),
    "Simplai-Agent__Claude-Sonnet-4.6": (2, EPISODES, "episode prompt/response text", "estimate, scale to total"),
    "LemonCode__GPT-5.3-Codex": (2, r"^agent/stdout\.txt$", "log lines: tool calls and results with exit codes",
                                 "none: estimate"),
    "LemonHarness_GPT-5.3-CodeX": (2, r"^agent/stdout\.txt$", "log lines: tool calls and results with exit codes",
                                   "none: estimate"),
    # Tier 3: free text or console output
    "Codelia__GPT-5.3-Codex": (3, r"^agent/codelia-output\.log$", "text log", "none"),
    "Forge__GPT-5.4": (3, r"^agent/forge-output\.txt$", "console text", "none"),
    "Forge__Gemini-3.1-Pro-Preview": (3, r"^agent/forge-output\.txt$", "console text", "none"),
    "Forge__Opus-4.6": (3, r"^agent/forge-output\.txt$", "console text", "none"),
    "OpenSage__GPT-5.3-Codex": (3, r"^agent/command-0/stdout\.txt$", "loguru text", "none"),
    "OpenSage__Gemini-3-Pro-Preview": (3, r"^agent/command-0/stdout\.txt$", "loguru text", "none"),
    "Dirac__Gemini-3-Flash-Preview": (3, r"^agent/dirac_output\.txt$", "console text", "none"),
    "pilot-real__claude-opus-4-6": (3, r"^agent/command-0/stdout\.txt$", "TUI text", "some token mentions"),
    "spoox-o-m__GPT-5.3-Codex": (3, r"^agent/command-0/stdout\.txt$", "TUI text", "some token mentions"),
    "spoox-o-m__GPT-5-Nano": (3, r"^agent/command-0/stdout\.txt$", "TUI text (213 of 445 trials)", "none"),
    "Junie_CLI__Gemini-3-Flash-Preview-Gemini-3.1-Pro-Preview-Claude-Opus-4.6-GPT-5.3-Codex":
        (3, r"^agent/stdout\.txt$", "ANSI console text", "none"),
    "logos__claude-opus-4.6": (3, r"^agent/bench-runner\.txt$", "runner text", "none"),
    "logos-ts__claude-opus-4.7": (3, r"^agent/bench-runner\.txt$", "runner text", "none"),
    "logos-latest__claude-opus-4.7": (3, r"^agent/bench-runner\.txt$", "runner text", "none"),
    "MAYA__Claude-4.5-sonnet": (3, r"^agent_output\.txt$", "final output text", "none"),
    "MAYA__Claude-4.6-opus": (3, r"^agent_output\.txt$", "final output text", "none"),
    "just-another-coding-agent__GLM-5": (3, r"^artifacts/just-another-coding-agent-sessions/.*\.jsonl$",
                                         "session JSONL, 8 GB", "none"),
    "Ante__Gemini-3-Pro-Preview": (3, r"^agent/ante\.txt$", "final message only", "none"),
    "Ante__Gemini-3.1-Pro-Preview": (3, r"^agent/ante\.txt$", "final message only", "none"),
    "copilot-cli__claude-opus-4.6": (3, r"^agent/copilot\.txt$", "final message only", "none"),
    "Droid__Claude-Opus-4.6": (3, r"^agent/command-0/stdout\.txt$", "final message only", "none"),
    "Droid__GPT-5.3-Codex": (3, r"^agent/command-0/stdout\.txt$", "final message only", "none"),
    # Tier 4: no agent log
    "0error-Ledger__Claude-Opus-4.7": (4, None, "none", "totals in result.json"),
    "Capy__Claude-Opus-4.6": (4, None, "none", "none"),
    "Crux__Claude-Opus-4.6": (4, None, "none", "totals in result.json"),
    "harness-agent__minimax-m2-7-highspeed": (4, None, "none", "none"),
    "IndusAGICodingAgent__MiniMax-M2.7": (4, None, "none (setup logs only)", "logged as 0"),
    "IndusAGICodingAgent__gpt-5.3-codex": (4, None, "none (setup logs only)", "logged as 0"),
    "OB-1_GPT-5.3-Codex-Claude-Opus-4.5-Claude-Opus-4.6": (4, None, "none (setup logs only)", "none"),
    "OB-1_GPT-5.4-GPT-5.3-Codex-Claude-Opus-4.5-Claude-Opus-4.6": (4, None, "none (setup logs only)", "none"),
    "little-coder__qwen3.5-9b": (4, None, "none", "none"),
    "little-coder__qwen3.6-35b-a3b": (4, None, "none", "none"),
}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path)
    args = parser.parse_args()
    t = pd.read_parquet(args.root / "tree.parquet")
    t = t[t["branch"] == "main"]
    parts = t["path"].str.split("/")
    t = t.assign(depth=parts.str.len(), submission=parts.str[3], job=parts.str[4], trial=parts.str[5],
                 rest=parts.str[6:].str.join("/"))
    inside = t[t["depth"] >= 7]
    results = inside[inside["rest"] == "result.json"]
    outcomes = pd.read_csv(RESULTS / "outcomes_by_submission.csv").set_index("submission")

    missing = sorted(set(results["submission"]) - set(TIERS))
    if missing:
        raise SystemExit(f"no tier for: {missing}")
    rows = []
    for sub, (tier, pattern, fmt, tokens) in TIERS.items():
        g = inside[inside["submission"] == sub]
        n_trials = int((results["submission"] == sub).sum())
        log = g[g["rest"].str.match(pattern)] if pattern else g.iloc[0:0]
        rows.append({
            "submission": sub, "tier": tier, "format": fmt, "tokens": tokens,
            "trials": n_trials, "trials_with_log": log.groupby(["job", "trial"]).ngroups if len(log) else 0,
            "log_files": len(log), "log_mb": log["size"].sum() / 1e6, "result_json_mb": g.loc[g["rest"] == "result.json", "size"].sum() / 1e6,
            "submission_mb": g["size"].sum() / 1e6,
            "mean_reward": outcomes["mean_reward"].get(sub),
        })
    out = pd.DataFrame(rows)
    out["log_coverage"] = out["trials_with_log"] / out["trials"]
    out.to_csv(RESULTS / "usability.csv", index=False)
    pd.set_option("display.width", 220)
    pd.set_option("display.max_rows", 100)
    show = out.assign(submission=out["submission"].str.slice(0, 40))
    print(show[["submission", "tier", "trials", "trials_with_log", "log_mb", "mean_reward", "format"]]
          .round(3).to_string(index=False))
    summary = out.groupby("tier").agg(submissions=("submission", "size"), trials=("trials", "sum"),
                                      trials_with_log=("trials_with_log", "sum"), log_files=("log_files", "sum"),
                                      log_gb=("log_mb", lambda s: s.sum() / 1e3),
                                      full_gb=("submission_mb", lambda s: s.sum() / 1e3),
                                      reward_min=("mean_reward", "min"), reward_max=("mean_reward", "max"))
    print("\n" + summary.round(3).to_string())
    print(f"\nall trial result.json: {out['result_json_mb'].sum():.0f} MB; "
          f"tier 1+2 primary logs: {out.loc[out['tier'] <= 2, 'log_mb'].sum() / 1e3:.2f} GB; "
          f"largest tier 1+2 log set: {out.loc[out['tier'] <= 2, 'log_mb'].max():.0f} MB; files to fetch: "
          f"{int(out.loc[out['tier'] <= 2, 'log_files'].sum()) + int(out['trials'].sum())} "
          f"({int(out.loc[out['tier'] <= 2, 'log_files'].sum())} logs + {int(out['trials'].sum())} result.json)")
    print(f"wrote {RESULTS / 'usability.csv'}")


if __name__ == "__main__":
    main()
