"""Prototype: ATIF trajectories (Harbor's agent/trajectory.json) into the shared step format.

    .venv/bin/python -I terminal_bench/convert_atif.py data/tb2_sample --out data/tb2_sample/steps_sample

Phase 1 runs this on the downloaded sample only, to check that the conversion works and to see
which of predictor/step_features.py's counts fire on Terminal-Bench logs. In phase 2 it is the
ATIF part of the full converter (23 of the 43 submissions with usable steps are ATIF).

One shared step is one model call: an ATIF step with source "agent". Its action is the tool
calls rewritten as the shell command with the same effect (as predictor/convert_rebench_lb.py
does), its observation the tool output (clipped to 3,000 characters at each end), prefixed with
<returncode>N</returncode> when the log shows the exit code. CodeBrain's nested ATIF v1.4 puts
the output in the next "system" step; it is paired with the call before it.

Tokens: tokens_in is the step's prompt tokens (plus cached_tokens when the agent reports only the
uncached part, as vix does), tokens_out its completion tokens. For submissions whose logged
tokens are missing, zero or partial (tier 2 in usability.py), both are the characters/4
estimate of the context so far and of the step's own text, scaled to the trial's logged total
when final_metrics or result.json has one.

task_id is "<task>@<trial suffix>", agent the submission name, outcome the verifier reward with
a missing reward counted as 0 (the leaderboard's rule). Extra fields: trial, elapsed_s (seconds
since the first step), tokens_logged.

The input files are untrusted data: parsed as JSON, never executed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import re
import sys
from datetime import datetime
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "predictor"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from convert_rebench_lb import clip, shell_command
from usability import ATIF, ATIF_SUMMARIES, TIERS

EXIT = re.compile(r"(?:exit[_ ]?code|returncode|exited with code)[\"'=:\s]+(-?\d+)", re.IGNORECASE)


def as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(as_text(v.get("text", v.get("content", v)) if isinstance(v, dict) else v) for v in value)
    return json.dumps(value, ensure_ascii=False)


def command_of(name: str, args) -> str:
    """The shell command a tool call amounts to."""
    args = args if isinstance(args, dict) else {"command": as_text(args)}
    n = (name or "").lower()
    if n == "bash_command" or "keystrokes" in args:  # Terminus: keystrokes typed into tmux
        return as_text(args.get("keystrokes")).rstrip("\n")
    if n in {"terminal", "run_shell_command", "exec", "shell_exec", "run_command", "execute_command"}:
        return as_text(args.get("command") or args.get("cmd") or args.get("script"))
    cmd = shell_command(name, args)
    return cmd or f"{name} {json.dumps(args, ensure_ascii=False)[:300]}"


def observation_text(obs) -> str:
    if not obs:
        return ""
    if isinstance(obs, dict):
        if "results" in obs:
            return "\n".join(as_text(r.get("content")) for r in obs["results"] if isinstance(r, dict))
        return as_text(obs.get("content"))
    return as_text(obs)


def with_returncode(text: str) -> str:
    codes = EXIT.findall(text)
    return f"<returncode>{codes[-1]}</returncode>\n{text}" if codes else text


def seconds(ts: str | None) -> float | None:
    if not ts:
        return None
    try:
        return datetime.fromisoformat(ts.replace("Z", "+00:00")).timestamp()
    except ValueError:
        return None


def atif_steps(d: dict) -> list[dict]:
    """[{action, observation, prompt, completion, cached, chars_in, chars_out, t}] per model call."""
    nested = "atif_trajectory" in d
    steps = (d["atif_trajectory"] if nested else d).get("steps") or []
    out, context = [], 0
    for i, s in enumerate(steps):
        text = as_text(s.get("message") if "message" in s else s.get("content"))
        if s.get("source") != "agent":
            if not (nested and s.get("observation") and out):
                context += len(text)
            continue
        calls = s.get("tool_calls") or []
        action = "\n".join(command_of(tc.get("function_name") or tc.get("tool_name"),
                                      tc.get("arguments") if "arguments" in tc else tc.get("parameters"))
                           for tc in calls) or text
        obs = observation_text(s.get("observation"))
        if nested:  # CodeBrain: the output is in the following system step(s)
            j = i + 1
            while j < len(steps) and steps[j].get("source") == "system" and steps[j].get("observation"):
                obs += observation_text(steps[j]["observation"])
                j += 1
        m = s.get("metrics") or {}
        own = len(text) + len(as_text(s.get("reasoning_content"))) + len(action)
        out.append({"action": action, "observation": with_returncode(clip(obs)),
                    "prompt": m.get("prompt_tokens") or 0, "completion": m.get("completion_tokens") or 0,
                    "cached": m.get("cached_tokens") or 0, "chars_in": context, "chars_out": own,
                    "t": seconds(s.get("timestamp"))})
        context += own + len(obs)
    return out


def trial_rows(trial: Path, submission: str, logged: bool) -> list[dict] | None:
    path = trial / "agent" / "trajectory.json"
    if not path.exists():
        return None
    try:
        d = json.loads(path.read_text(errors="replace"))
        res = json.loads((trial / "result.json").read_text(errors="replace"))
    except (json.JSONDecodeError, OSError):
        return None
    steps = atif_steps(d)
    if not steps:
        return None
    reward = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    outcome = int(reward is not None and float(reward) >= 1.0)
    task = res.get("task_name") or trial.name.rsplit("__", 1)[0]
    if logged:
        tin = [s["prompt"] + s["cached"] if s["cached"] > s["prompt"] else s["prompt"] for s in steps]
        tout = [s["completion"] for s in steps]
    else:
        tin = [s["chars_in"] / 4 for s in steps]
        tout = [s["chars_out"] / 4 for s in steps]
        fm = (d.get("atif_trajectory") or d).get("final_metrics") or {}
        ar = res.get("agent_result") or {}
        total = ((fm.get("total_prompt_tokens") or 0) + (fm.get("total_completion_tokens") or 0)
                 or (ar.get("n_input_tokens") or 0) + (ar.get("n_output_tokens") or 0))
        scale = total / (sum(tin) + sum(tout)) if total and sum(tin) + sum(tout) > 0 else 1.0
        tin, tout = [x * scale for x in tin], [x * scale for x in tout]
    t0 = next((s["t"] for s in steps if s["t"] is not None), None)
    return [{"task_id": f"{task}@{trial.name.rsplit('__', 1)[-1]}", "agent": submission, "step": k + 1,
             "tokens_in": int(a), "tokens_out": int(b), "action": s["action"], "observation": s["observation"],
             "outcome": outcome, "trial": trial.name, "tokens_logged": logged,
             "elapsed_s": None if s["t"] is None or t0 is None else round(s["t"] - t0, 1)}
            for k, (s, a, b) in enumerate(zip(steps, tin, tout))]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path, help="data/tb2_sample")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    base = args.root / "submissions" / "terminal-bench" / "2.0"
    atif = {s: v for s, v in TIERS.items() if v[1] in (ATIF, ATIF_SUMMARIES)}
    args.out.mkdir(parents=True, exist_ok=True)
    for submission, (tier, _, fmt, _) in sorted(atif.items()):
        trials = sorted(p.parent for p in base.glob(f"{submission}/*/*/result.json"))
        rows, done = [], 0
        for trial in trials:
            r = trial_rows(trial, submission, logged=tier == 1)
            if r:
                rows += r
                done += 1
        with gzip.open(args.out / f"{submission}.jsonl.gz", "wt") as f:
            for row in rows:
                f.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{submission}: {done}/{len(trials)} trials, {len(rows)} steps, tier {tier}, {fmt}")


if __name__ == "__main__":
    main()
