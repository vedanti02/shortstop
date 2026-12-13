"""Terminal-Bench 2.0 leaderboard runs into the shared step format (Step 8, phase 2a).

    .venv/bin/python -I terminal_bench/convert_tb2.py outcomes             # every trial's pass/fail
    .venv/bin/python -I terminal_bench/convert_tb2.py sample [NAME ...]    # parsers on data/tb2_sample only
    .venv/bin/python -I terminal_bench/convert_tb2.py run NAME [NAME ...]  # download, convert, check, delete raw
    .venv/bin/python -I terminal_bench/convert_tb2.py run --all            # tiers 1-2 except BashAgent, Simplai
    .venv/bin/python -I terminal_bench/convert_tb2.py limits               # task time limits from converted trials

outcomes  One row per listed trial (32,803): the reward from the job-level result.json (via
          data/tb2_sample/outcomes_from_jobs.parquet, outcomes.py) and, for the 975 trials those
          miss, from the trial's own result.json. A missing reward is a failure (the leaderboard's
          rule). Output: data/tb2/outcomes.parquet.
run       For each submission, one at a time: check the disk (stop below 8 GB free; raw data at
          most 2 GB; all new data at most 4 GB), download its trials' result.json and primary log
          (the SPECS table below) into data/tb2_raw/<submission>/, convert, build the step features
          (step_features_tb2.py), run the checks, print a few steps to eyeball, and delete the raw
          folder. Outputs in data/tb2/: steps/<submission>.jsonl.gz (the shared format of README.md),
          trials/<submission>.parquet (one row per trial), features/<submission>.pkl,
          logs/<submission>.txt, and one row per submission in status.csv.

Steps. One step is one model call (Codex transcripts and LemonCode logs: one tool call). The
action is the tool calls rewritten as the equivalent shell command; the observation is the tool
output, clipped to 3,000 characters at each end, prefixed with <returncode>N</returncode> when the
log shows the exit code. task_id is "<task>@<trial id>", agent the submission name, outcome 1 if
the trial's reward is 1, else 0. Extra fields: trial, job, elapsed_s (seconds from the agent's
start), tokens_logged, placeholder.

Tokens (SPECS, per submission):
    logged     tokens in = the call's input including cache reads and writes, out = its output
               (including reasoning). Calls without usage get the characters/4 estimate scaled by
               the trial's logged/estimated ratio. Terminus 2's summarization calls are not steps:
               their tokens (the trial total minus the steps' sum) go to the step after each one.
    logged_in  input logged; output estimated as characters/4 of the step's own text, scaled to the
               log's total output (Claude Code streams log output only partially per message).
    estimate   characters/4 of the context so far and of the step, scaled to the trial's logged
               totals when the log or result.json has them (scale=True) and they are positive.
A trial without a usable log stays as one placeholder step costing its logged total (else the
submission's median), so each agent's true score stays the leaderboard's.

Downloaded files are untrusted data: parsed as JSON or text, never executed.
"""

from __future__ import annotations

import argparse
import gzip
import json
import random
import re
import shutil
import sys
import time
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from step_features_tb2 import features
from usability import TIERS

REPO = "harborframework/terminal-bench-2-leaderboard"
REVISION = "572b2614be2c0cb2527e14f5b1e4026f1072e6c1"  # main on 2026-05-15, frozen since
ROOT = Path(__file__).resolve().parents[1]
SAMPLE = ROOT / "data" / "tb2_sample"
RAW = ROOT / "data" / "tb2_raw"
OUT = ROOT / "data" / "tb2"
RESULTS = Path(__file__).parent / "results"
KEEP = 3000
RAW_MAX_GB, NEW_MAX_GB, FREE_MIN_GB = 2.0, 4.0, 8.0
LATER = {"BashAgent__TermiGen-32B", "Simplai-Agent__Claude-Sonnet-4.6"}  # the user decides on these
FLAGS = {"Wecode__GPT-5.5": "task tests copied under agent/task-meta/tests; excluded by the user (Dec 12, 2026)"}
# Left out of everything (not development, test or task history), by the user's decision of Dec 12, 2026
EXCLUDE = {"Wecode__GPT-5.5": "its trial folders hold copies of the task's tests (agent/task-meta/tests/)"}

ATIF = r"^agent/trajectory\.json$"
EPISODES = r"^agent/episode-\d+/(prompt|response)\.txt$"
MUX = r"^agent/command-0/stdout\.txt$"
# submission: (parser, primary log regex, tokens, scale estimates to logged totals, exit codes logged)
SPECS = {
    "Terminus2__Claude-Opus-4.6": ("atif", ATIF, "logged", False, False),
    "Terminus2__DeepSeek-V3.2": ("atif", ATIF, "logged", False, False),
    "Terminus2__GLM-4.7": ("atif", ATIF, "logged", False, False),
    "Terminus2__GPT-5.3-Codex": ("atif", ATIF, "logged", False, False),
    "Terminus2__Kimi-k2.5": ("atif", ATIF, "logged", False, False),
    "terminus-2__AfterQuery-GPT-OSS-20B": ("atif", ATIF, "logged", False, False),
    "Terminus-KIRA__Claude-Opus-4.6": ("atif", ATIF, "logged", False, False),
    "Terminus-KIRA__Gemini-3.1-Pro-Preview": ("atif", ATIF, "logged", False, False),
    "Meta-Harness__Claude-Opus-4.6": ("atif", ATIF, "logged", False, False),
    "Judy__Claude-Opus-4.6": ("atif", ATIF, "logged", False, True),
    "Judy__Gemini-3.1-Pro-Preview": ("atif", ATIF, "logged", False, True),
    "Gemini_CLI__Gemini-3.1-Pro-Preview": ("atif", ATIF, "logged", False, True),
    "WozCode__Claude-Opus-4.6": ("atif", ATIF, "logged", False, True),
    "vix__claude-opus-4-7": ("atif", ATIF, "logged", False, True),
    "Gemini_CLI__Gemini-3-Flash-Preview": ("gemini", r"^agent/gemini-cli\.trajectory\.json$", "logged", False, True),
    "ClaudeCode__GLM-4.7": ("claude", r"^agent/claude-code\.txt$", "estimate", True, True),
    "WOZCODE__Claude-Opus-4-7": ("claude", r"^agent/command-1/stdout\.txt$", "logged_in", True, True),
    "cchuter__minimax-m2.5": ("claude", r"^agent/blobfish-output\.txt$", "logged_in", True, True),
    "Polaris__Claude-Opus-4.7-GPT-5.5-Gemini-3.1-Pro": ("claude", r"^agent/polaris\.txt$", "logged_in", True, True),
    "grok-cli__grok-4.20-0309-reasoning": ("grok", r"^agent/runtime/stdout\.txt$", "logged", False, True),
    "Mux__GPT-5.3-Codex": ("mux", MUX, "logged", False, True),
    "Mux__Claude-Opus-4.6": ("mux", MUX, "logged", False, True),
    "Mux__GPT-5.2": ("mux", MUX, "logged", False, True),
    "Mux__Claude-Opus-4.5": ("mux", MUX, "logged", False, True),
    "hookele__gpt5.1-codex-mini": ("hookele", r"^agent/\.hookele/traj\.jsonl$", "logged", False, True),
    "OpenCode__Claude-Opus-4.5": ("opencode", r"^agent/opencode\.txt$", "logged", False, True),
    "clnkr__GPT-5.5": ("clnkr", r"^artifacts/clnkr-events\.jsonl$", "logged", False, True),
    "Capy__GPT-5.5": ("capy", r"^agent/command-0/stdout\.txt$", "logged", False, True),
    "Terminus2__GLM-5": ("atif", ATIF, "estimate", False, False),
    "Terminus2__Minimax-m2.5": ("atif", ATIF, "estimate", False, False),
    "JJAgent__Multiple": ("atif", ATIF, "estimate", True, True),
    "Deep-Agents__GPT-5.2-Codex": ("atif", ATIF, "estimate", True, True),
    "NexAU-AHE__gpt-5.5": ("atif", ATIF, "estimate", True, True),
    "Wecode__GPT-5.5": ("atif", ATIF, "estimate", True, True),
    "CodeBrain-1__GPT-5.3-Codex": ("atif", ATIF, "estimate", True, True),
    "CodeBrain-1__Gemini-3-Pro-Preview": ("atif", ATIF, "estimate", True, True),
    "CodeBrain-1.5__GPT-5.3-Codex": ("atif", ATIF, "estimate", True, True),
    "Simple-Codex__GPT-5.3-Codex": ("codex", r"^agent/codex\.txt$", "estimate", True, True),
    "dakou__qwen3-coder-480b": ("dakou", r"^agent/trial\.log$", "estimate", True, False),
    "LemonCode__GPT-5.3-Codex": ("lemon", r"^agent/stdout\.txt$", "estimate", True, True),
    "LemonHarness_GPT-5.3-CodeX": ("lemon", r"^agent/stdout\.txt$", "estimate", True, True),
    "BashAgent__TermiGen-32B": ("episodes", EPISODES, "estimate", True, True),
    "Simplai-Agent__Claude-Sonnet-4.6": ("episodes", EPISODES, "estimate", True, False),
}

EXIT = re.compile(r"(?:exit[_ ]?code|returncode|exited with code)[\"'=:\s>]+(-?\d+)", re.IGNORECASE)
SHELL_TOOLS = {"bash", "bash_command", "bash_run", "shell", "terminal", "run_shell_command", "run_command",
               "execute_bash", "execute_command", "exec", "exec_command", "shell_exec", "run_terminal_cmd",
               "execute", "cmd", "command"}
PATH_KEYS = ("file_path", "filePath", "path", "absolute_path", "filename", "file", "target_file", "notebook_path")


# ---------------------------------------------------------------- helpers

def clip(text: str) -> str:
    return text if len(text) <= 2 * KEEP else text[:KEEP] + "\n[...]\n" + text[-KEEP:]


def as_text(value) -> str:
    if value is None:
        return ""
    if isinstance(value, str):
        return value
    if isinstance(value, list):
        return "\n".join(as_text(v.get("text", v.get("content", v)) if isinstance(v, dict) else v) for v in value)
    if isinstance(value, dict) and set(value) <= {"type", "text"}:
        return as_text(value.get("text"))
    return json.dumps(value, ensure_ascii=False)


def maybe_json(text):
    if not isinstance(text, str):
        return text
    try:
        return json.loads(text)
    except (json.JSONDecodeError, ValueError):
        return None


def read_json(path: Path):
    try:
        return json.loads(path.read_text(errors="replace"))
    except (json.JSONDecodeError, OSError, ValueError):
        return None


def json_lines(path: Path) -> list[dict]:
    out = []
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if line.startswith("{"):
            r = maybe_json(line)
            if isinstance(r, dict):
                out.append(r)
    return out


def iso(ts) -> float | None:
    if not ts or not isinstance(ts, str):
        return None
    try:
        d = datetime.fromisoformat(ts.replace("Z", "+00:00"))
    except ValueError:
        return None
    if d.tzinfo is None:
        d = d.replace(tzinfo=timezone.utc)
    return d.timestamp()


def local_ts(ts: str | None) -> float | None:
    """Naive 'YYYY-MM-DD HH:MM:SS[,ms]' log times, for differences within one log only."""
    if not ts:
        return None
    try:
        return datetime.strptime(ts.replace(",", ".")[:23], "%Y-%m-%d %H:%M:%S.%f" if "," in ts or "." in ts
                                 else "%Y-%m-%d %H:%M:%S").replace(tzinfo=timezone.utc).timestamp()
    except ValueError:
        return None


def exit_code(text: str) -> int | None:
    codes = EXIT.findall(text or "")
    return int(codes[-1]) if codes else None


def path_of(args: dict) -> str:
    for k in PATH_KEYS:
        if args.get(k):
            return as_text(args[k])
    return ""


def command_of(name, args) -> str:
    """The shell command a tool call amounts to."""
    if isinstance(args, str):
        args = maybe_json(args) if args.strip().startswith("{") else {"command": args}
    args = args if isinstance(args, dict) else {}
    n = (name or "").lower()
    if "keystrokes" in args:  # Terminus: keys typed into tmux
        return as_text(args.get("keystrokes")).rstrip("\n")
    cmd = args.get("command") or args.get("cmd") or args.get("script")
    if n in SHELL_TOOLS or (cmd and not path_of(args)):
        return " ".join(cmd) if isinstance(cmd, list) else as_text(cmd)
    path = path_of(args)
    patch = as_text(args.get("input") or args.get("patch") or "")
    if "patch" in n:
        files = re.findall(r"\*\*\* (?:Update|Add|Delete) File: (\S+)", patch)
        return "\n".join(f"str_replace {f}" for f in files) or "apply_patch"
    if any(w in n for w in ("edit", "replace", "str_replace", "multiedit", "notebookedit")):
        return f"str_replace {path}"
    if any(w in n for w in ("write", "create", "save_file")):
        body = as_text(args.get("content") or args.get("file_text") or args.get("text") or "")[:KEEP]
        return f"cat > {path} <<'EOF'\n{body}\nEOF"
    if any(w in n for w in ("read", "view", "open", "cat")):
        return f"cat {path}"
    if "grep" in n or "search" in n:
        return f'grep -rn "{as_text(args.get("pattern") or args.get("query") or "")}" {path}'
    if "glob" in n or n in ("find", "list", "ls", "list_directory", "list_dir"):
        return f'find {path or "."} -name "{as_text(args.get("pattern") or "*")}"'
    return f"{name} {json.dumps(args, ensure_ascii=False)[:300]}"


def new_step(**kw) -> dict:
    step = {"actions": [], "outs": [], "rc": None, "tin": None, "tout": None, "t": None, "elapsed": None,
            "own": 0, "pre": 0, "reset": False}
    step.update(kw)
    return step


def close(step: dict) -> dict:
    action = "\n".join(a for a in step.pop("actions") if a)
    obs = "\n".join(o for o in step.pop("outs") if o)
    step.update(action=action, obs=obs, own=step["own"] + len(action))
    return step


# ---------------------------------------------------------------- parsers: path -> {steps, in_total, out_total}

def parse_atif(path: Path) -> dict:
    d = read_json(path)
    if not isinstance(d, dict):
        raise TypeError("not a JSON object")
    nested = "atif_trajectory" in d  # CodeBrain wraps ATIF v1.4 in its own JSON
    traj = d["atif_trajectory"] if nested else d
    steps, pre, reset, markers = [], 0, False, []
    for s in traj.get("steps") or []:
        src = s.get("source")
        text = as_text(s.get("message") if "message" in s else s.get("content"))
        if src != "agent":
            if nested and s.get("observation") and steps:  # output of the previous call
                o = as_text((s["observation"] or {}).get("content") if isinstance(s["observation"], dict)
                            else s["observation"])
                steps[-1]["outs"].append(o)
                rc = exit_code(o)
                if rc is not None:
                    steps[-1]["rc"] = rc
                continue
            if src == "system" and "context summarization" in text.lower():
                reset, pre = True, 0
                continue
            pre += len(text)
            continue
        calls = s.get("tool_calls") or []
        st = new_step(pre=pre, reset=reset, t=iso(s.get("timestamp")),
                      own=len(text) + len(as_text(s.get("reasoning_content"))))
        for tc in calls:
            st["actions"].append(command_of(tc.get("function_name") or tc.get("tool_name"),
                                            tc.get("arguments") if "arguments" in tc else tc.get("parameters")))
        obs = s.get("observation") or {}
        out = ("\n".join(as_text(r.get("content")) for r in obs.get("results") or [] if isinstance(r, dict))
               if isinstance(obs, dict) and "results" in obs else as_text(obs.get("content") if isinstance(obs, dict) else obs))
        st["outs"].append(out)
        st["rc"] = exit_code(out)
        m = s.get("metrics") or {}
        pt, cached = m.get("prompt_tokens"), m.get("cached_tokens") or 0
        if pt is not None:
            created = (m.get("extra") or {}).get("cache_creation_input_tokens") or 0
            st["tin"] = pt + cached + created if cached > pt else pt
            st["tout"] = m.get("completion_tokens")
        steps.append(st)
        if reset:
            markers.append(len(steps) - 1)
        pre, reset = 0, False
    fm = traj.get("final_metrics") or {}
    tp, tcache = fm.get("total_prompt_tokens") or 0, fm.get("total_cached_tokens") or 0
    in_total = (tp + tcache if tcache > tp else tp) or None
    return {"steps": [close(s) for s in steps], "in_total": in_total,
            "out_total": fm.get("total_completion_tokens") or None, "markers": markers}


def parse_claude(path: Path) -> dict:
    msgs, order, owner, result = {}, [], {}, None
    for r in json_lines(path):
        t = r.get("type")
        if t == "assistant":
            m = r.get("message") or {}
            mid = m.get("id") or f"anon-{len(order)}"
            if mid not in msgs:
                msgs[mid] = new_step(names={})
                order.append(mid)
            st = msgs[mid]
            u = m.get("usage") or {}
            tin = sum(u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
            if tin and (st["tin"] is None or tin > st["tin"]):
                st["tin"] = tin
            for b in m.get("content") or []:
                if not isinstance(b, dict):
                    continue
                if b.get("type") == "tool_use":
                    st["actions"].append(command_of(b.get("name"), b.get("input") or {}))
                    st["names"][b.get("id")] = (b.get("name") or "").lower()
                    owner[b.get("id")] = mid
                elif b.get("type") in ("text", "thinking"):
                    st["own"] += len(as_text(b.get("text") or b.get("thinking")))
        elif t == "user":
            content = (r.get("message") or {}).get("content")
            for b in content if isinstance(content, list) else []:
                if not (isinstance(b, dict) and b.get("type") == "tool_result"):
                    continue
                mid = owner.get(b.get("tool_use_id"))
                if mid is None:
                    continue
                st, txt = msgs[mid], as_text(b.get("content"))
                st["outs"].append(txt)
                if st["names"].get(b.get("tool_use_id")) == "bash":
                    code = exit_code(txt)
                    st["rc"] = code if code is not None else (1 if b.get("is_error") else 0)
        elif t == "result":
            result = r
    steps = []
    for mid in order:
        st = msgs[mid]
        st.pop("names")
        steps.append(close(st))
    in_total = out_total = None
    if result and isinstance(result.get("usage"), dict):
        u = result["usage"]
        in_total = sum(u.get(k) or 0 for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")) or None
        out_total = u.get("output_tokens") or None
    return {"steps": steps, "in_total": in_total, "out_total": out_total}


def gemini_output(result) -> str:
    outs = []
    for item in result if isinstance(result, list) else [result]:
        resp = ((item or {}).get("functionResponse") or {}).get("response") if isinstance(item, dict) else None
        if isinstance(resp, dict):
            outs.append(as_text(resp.get("output") if "output" in resp else resp.get("error", resp)))
        elif item is not None:
            outs.append(as_text(item))
    return "\n".join(outs)


def parse_gemini(path: Path) -> dict:
    d = read_json(path)
    msgs = d.get("messages") if isinstance(d, dict) else None
    if not isinstance(msgs, list):
        raise TypeError("no messages")
    steps, pre = [], 0
    for m in msgs:
        if m.get("type") == "user":
            pre += len(as_text(m.get("content")))
            continue
        if m.get("type") != "gemini":
            continue
        thoughts = sum(len(as_text(t.get("subject"))) + len(as_text(t.get("description")))
                       for t in m.get("thoughts") or [] if isinstance(t, dict))
        st = new_step(pre=pre, t=iso(m.get("timestamp")), own=len(as_text(m.get("content"))) + thoughts)
        for c in m.get("toolCalls") or []:
            name = c.get("name") or ""
            st["actions"].append(command_of(name, c.get("args") or {}))
            out = gemini_output(c.get("result"))
            st["outs"].append(out)
            if name == "run_shell_command":
                code = exit_code(out)
                if code is None and "Exit Code: (none)" in out:
                    code = 0
                if code is not None:
                    st["rc"] = code
        tok = m.get("tokens") or {}
        if tok:
            st["tin"] = tok.get("input")
            st["tout"] = (tok.get("output") or 0) + (tok.get("thoughts") or 0)
        steps.append(close(st))
        pre = 0
    return {"steps": steps, "in_total": None, "out_total": None}


def parse_grok(path: Path) -> dict:
    by, order = {}, []
    for r in json_lines(path):
        n = r.get("stepNumber")
        if n is None:
            continue
        if n not in by:
            by[n] = new_step()
            order.append(n)
        st, t = by[n], r.get("type")
        if t == "tool_use":
            fn = (r.get("toolCall") or {}).get("function") or {}
            name = fn.get("name") or ""
            st["actions"].append(command_of(name, maybe_json(fn.get("arguments")) or {}))
            tr = r.get("toolResult") or {}
            out = as_text(tr.get("output")) + ("\n" + as_text(tr.get("error")) if tr.get("error") else "")
            st["outs"].append(out)
            if name.lower() in SHELL_TOOLS:
                code = exit_code(out)
                st["rc"] = code if code is not None else (0 if tr.get("success", True) else 1)
        elif t == "text":
            st["own"] += len(as_text(r.get("text")))
        elif t == "step_finish":
            u = r.get("usage") or {}
            st["tin"], st["tout"] = u.get("inputTokens"), u.get("outputTokens")
        if r.get("timestamp"):
            st["t"] = r["timestamp"] / 1000
    return {"steps": [close(by[n]) for n in order], "in_total": None, "out_total": None}


def parse_mux(path: Path) -> dict:
    steps, cur, pre, in_total, out_total = [], new_step(), 0, 0, 0
    for r in json_lines(path):
        p = r.get("payload") or {}
        t = p.get("type") or r.get("type")
        if p.get("timestamp"):
            cur["t"] = p["timestamp"] / 1000
        if t == "message" and p.get("role") == "user":
            pre += len(as_text(p.get("parts")))
        elif t in ("reasoning-delta", "stream-delta"):
            cur["own"] += len(as_text(p.get("delta")))
        elif t == "tool-call-start":
            cur["actions"].append(command_of(p.get("toolName"), p.get("args") or {}))
        elif t == "tool-call-end":
            res = p.get("result")
            out = as_text(res.get("output") if isinstance(res, dict) and "output" in res else res)
            if isinstance(res, dict) and res.get("error"):
                out += "\n" + as_text(res["error"])
            cur["outs"].append(out)
            if isinstance(res, dict) and res.get("exitCode") is not None:
                cur["rc"] = int(res["exitCode"])
        elif t == "usage-delta":
            u = p.get("usage") or {}
            cur.update(tin=u.get("inputTokens"), tout=u.get("outputTokens"), pre=pre)
            steps.append(close(cur))
            cur, pre = new_step(), 0
        elif t == "stream-end":
            u = (p.get("metadata") or {}).get("usage") or {}
            in_total += u.get("inputTokens") or 0
            out_total += u.get("outputTokens") or 0
    if cur["actions"] or cur["outs"] or cur["own"]:
        cur["pre"] = pre
        steps.append(close(cur))
    return {"steps": steps, "in_total": in_total or None, "out_total": out_total or None}


def parse_hookele(path: Path) -> dict:
    steps, cur, pre = [], None, 0
    for r in json_lines(path):
        t = r.get("type")
        if t == "start":
            pre += len(as_text(r.get("instruction")))
        elif t == "llm_call":
            if cur:
                steps.append(close(cur))
            cur, pre = new_step(pre=pre, t=iso(r.get("ts"))), 0
        elif cur is None:
            continue
        elif t in ("stream_summary", "raw_response"):
            u = r.get("usage") or {}
            if u.get("input_tokens") is not None:
                cur["tin"], cur["tout"] = u["input_tokens"], u.get("output_tokens")
            if t == "raw_response":
                cur["own"] += len(as_text(r.get("content")))
        elif t == "tool_execution":
            cur["actions"].append(command_of(r.get("name"), r.get("args") or {}))
            parsed = maybe_json(r.get("output"))
            if isinstance(parsed, dict):
                out, code = as_text(parsed.get("output")), (parsed.get("metadata") or {}).get("exit_code")
            else:
                out = as_text(r.get("output"))
                code = exit_code(out)
            cur["outs"].append(out)
            if code is not None:
                cur["rc"] = int(code)
    if cur:
        steps.append(close(cur))
    return {"steps": steps, "in_total": None, "out_total": None}


def parse_opencode(path: Path) -> dict:
    steps, cur, pre = [], None, 0
    for r in json_lines(path):
        t, part = r.get("type"), r.get("part") or {}
        if t == "step_start":
            if cur:
                steps.append(close(cur))
            cur = new_step(pre=pre)
            pre = 0
            continue
        if cur is None:
            cur = new_step()
        if t == "tool_use":
            state = part.get("state") or {}
            cur["actions"].append(command_of(part.get("tool"), state.get("input") or {}))
            cur["outs"].append(as_text(state.get("output")))
            meta = state.get("metadata") or {}
            if isinstance(meta, dict) and meta.get("exit") is not None:
                cur["rc"] = int(meta["exit"])
        elif t == "text":
            cur["own"] += len(as_text(part.get("text")))
        elif t == "step_finish":
            tok = part.get("tokens") or {}
            cache = tok.get("cache") or {}
            cur["tin"] = (tok.get("input") or 0) + (cache.get("read") or 0) + (cache.get("write") or 0)
            cur["tout"] = (tok.get("output") or 0) + (tok.get("reasoning") or 0)
            steps.append(close(cur))
            cur = None
        if r.get("timestamp") and cur is not None:
            cur["t"] = r["timestamp"] / 1000
        elif r.get("timestamp") and steps:
            steps[-1]["t"] = r["timestamp"] / 1000
    if cur and (cur["actions"] or cur["own"]):
        steps.append(close(cur))
    return {"steps": steps, "in_total": None, "out_total": None}


def parse_clnkr(path: Path) -> dict:
    steps, cur = [], None
    for r in json_lines(path):
        t, p = r.get("type"), r.get("payload") or {}
        if t == "response":
            if cur:
                steps.append(close(cur))
            u = p.get("usage") or {}
            raw = maybe_json(p.get("raw")) or {}
            text = sum(len(as_text(c.get("text"))) for o in raw.get("output") or [] if isinstance(o, dict)
                       for c in o.get("content") or [] if isinstance(c, dict))
            cur = new_step(tin=u.get("input_tokens"), tout=u.get("output_tokens"), own=text)
        elif cur is None:
            continue
        elif t == "command_start":
            cur["actions"].append(as_text(p.get("command")))
        elif t == "command_done":
            out = as_text(p.get("stdout")) + ("\n" + as_text(p.get("stderr")) if p.get("stderr") else "")
            cur["outs"].append(out)
            if p.get("exit_code") is not None:
                cur["rc"] = int(p["exit_code"])
    if cur:
        steps.append(close(cur))
    return {"steps": steps, "in_total": None, "out_total": None}


CAPY = re.compile(r"^\[capy-agent\] (\S+) event=(\S+)(.*)$")


def parse_capy(path: Path) -> dict:
    by, order, names, pre = {}, [], {}, 0
    for line in path.read_text(errors="replace").splitlines():
        m = CAPY.match(line)
        if not m:
            continue
        ts, event, rest = m.groups()
        if event == "agent.process.start":
            c = re.search(r"\binstruction_chars=(\d+)", rest)
            pre = int(c.group(1)) if c else 0
        it = re.search(r"\biteration=(\d+)", rest)
        if not it:
            continue
        n = int(it.group(1))
        if n not in by:
            by[n] = new_step(pre=pre, req_in=0, req_out=0)
            order.append(n)
            pre = 0
        st = by[n]
        st["t"] = iso(ts)
        if event == "agent.llm.request.end":
            nums = dict(re.findall(r"\b(input_tokens|output_tokens|cache_read_input_tokens|cache_creation_input_tokens)=(\d+)", rest))
            st["req_in"] += sum(int(nums.get(k, 0)) for k in ("input_tokens", "cache_read_input_tokens", "cache_creation_input_tokens"))
            st["req_out"] += int(nums.get("output_tokens", 0))
            txt = re.search(r"\bassistant_text_preview=(.*)$", rest)
            st["own"] += len(txt.group(1)) if txt else 0
        elif event == "agent.tool.start":
            name = (re.search(r"\btool_name=(\S+)", rest) or [None, ""])[1]
            call = (re.search(r"\btool_call_id=(\S+)", rest) or [None, ""])[1]
            names[call] = name
            cmd = re.search(r"\bcommand_preview=(.*?)(?: timeout=\d+ run_in_background=|$)", rest)
            args = re.search(r"\bargs_preview=(.*)$", rest)
            if cmd:
                st["actions"].append(cmd.group(1))
            else:
                parsed = maybe_json(args.group(1)) if args else None
                st["actions"].append(command_of(name, parsed if isinstance(parsed, dict) else {}))
        elif event == "agent.tool.end":
            call = (re.search(r"\btool_call_id=(\S+)", rest) or [None, ""])[1]
            res = re.search(r"\bresult_preview=(.*)$", rest)
            st["outs"].append(res.group(1) if res else "")
            code = re.search(r"\bsystem=exit code (-?\d+)", rest)
            if code:
                st["rc"] = int(code.group(1))
            elif names.get(call, "").startswith("bash") and re.search(r"\berror=true\b", rest):
                st["rc"] = 1
    steps = []
    for n in order:
        st = by[n]
        req_in, req_out = st.pop("req_in"), st.pop("req_out")
        if req_in:
            st["tin"], st["tout"] = req_in, req_out
        steps.append(close(st))
    return {"steps": steps, "in_total": None, "out_total": None}


def parse_codex(path: Path) -> dict:
    """Simple-Codex transcripts: one step per 'Calling function' block."""
    steps, cur, mode, text, elapsed = [], None, None, 0, 0.0
    for line in path.read_text(errors="replace").splitlines():
        if line.startswith("Calling function: "):
            if cur:
                steps.append(close(cur))
            cur = new_step(name=line.split(": ", 1)[1].strip(), own=text)
            text, mode = 0, "args"
            continue
        m = re.match(r"Model thought for ([\d.]+)s", line)
        if m:
            elapsed += float(m.group(1))
            if cur:
                steps.append(close(cur))
            cur, mode = None, None
            continue
        if cur is None or line.startswith("Reasoning: "):
            text += len(line)
            continue
        if mode == "args":
            args = maybe_json(line)
            cur["actions"].append(command_of(cur["name"], args if isinstance(args, dict) else {"command": line}))
            mode = "meta"
            continue
        m = re.match(r"Wall time: ([\d.]+) seconds", line)
        if m:
            elapsed += float(m.group(1))
            cur["elapsed"] = round(elapsed, 1)
            continue
        m = re.match(r"Process exited with code (-?\d+)", line)
        if m:
            cur["rc"] = int(m.group(1))
            continue
        if line == "Output:":
            mode = "out"
            continue
        if mode == "out":
            cur["outs"].append(line)
    if cur:
        steps.append(close(cur))
    for st in steps:
        st.pop("name", None)
    return {"steps": steps, "in_total": None, "out_total": None}


TOOL_BLOCK = re.compile(r"<(\w+)\.(\w+)>(.*?)</\1\.\2>", re.DOTALL)


def parse_dakou(path: Path) -> dict:
    msgs = read_json(path)
    if not isinstance(msgs, list):
        raise TypeError("not a message list")
    steps, cur, pre, first = [], None, 0, None
    for m in msgs:
        if not isinstance(m, dict):
            continue
        role, content = m.get("role"), as_text(m.get("content"))
        t = local_ts(m.get("logTime"))
        first = first if first is not None else t
        if role == "assistant":
            if cur:
                steps.append(close(cur))
            cur = new_step(pre=pre, own=len(content),
                           elapsed=None if t is None or first is None else round(t - first, 1))
            pre = 0
            for group, verb, body in TOOL_BLOCK.findall(content):
                cmd = re.search(r"<command>(.*?)</command>", body, re.DOTALL)
                path_ = re.search(r"<(?:path|file_path|file)>(.*?)</", body, re.DOTALL)
                p = path_.group(1).strip() if path_ else ""
                if cmd:
                    cur["actions"].append(cmd.group(1).strip())
                elif any(w in verb for w in ("write", "edit", "replace", "create", "insert")):
                    cur["actions"].append(f"str_replace {p}")
                elif any(w in verb for w in ("read", "view", "open")):
                    cur["actions"].append(f"cat {p}")
                else:
                    cur["actions"].append(f"{group}.{verb}")
        elif cur is None:
            pre += len(content)
        else:
            cur["outs"].append(content)
    if cur:
        steps.append(close(cur))
    return {"steps": steps, "in_total": None, "out_total": None}


LEMON_CALL = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) \w+ turn\[(\d+)\]: tool_call\[id\](\S+) \[name\]:(\S+) \[arguments\]:(.*)$")
LEMON_RESULT = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) \w+ turn\[(\d+)\]: \[id\](\S+) tool_re\w*[：:](.*)$")
LEMON_LINE = re.compile(r"^(\d{4}-\d\d-\d\d \d\d:\d\d:\d\d,\d+) \w+ (.*)$")


def parse_lemon(path: Path) -> dict:
    by, order, names, first, last = {}, [], {}, None, None
    for line in path.read_text(errors="replace").splitlines():
        m = LEMON_CALL.match(line)
        if m:
            ts, n, call, name, args = m.groups()
            t = local_ts(ts)
            first = first if first is not None else t
            if n not in by:
                by[n] = new_step(elapsed=None if t is None or first is None else round(t - first, 1))
                order.append(n)
            parsed = maybe_json(args)
            by[n]["actions"].append(command_of(name, parsed if isinstance(parsed, dict) else {"command": args}))
            names[call] = name.lower()
            last = by[n]
            continue
        m = LEMON_RESULT.match(line)
        if m:
            ts, n, call, payload = m.groups()
            if n not in by:
                by[n] = new_step()
                order.append(n)
            res = maybe_json(payload)
            if isinstance(res, dict):
                out = as_text(res.get("output")) + ("\n" + as_text(res.get("error")) if res.get("error") else "")
                code = exit_code(as_text(res.get("error")))
                if code is None and names.get(call) in SHELL_TOOLS:
                    code = 0 if res.get("success") else 1
            else:
                out, code = payload, exit_code(payload)
            by[n]["outs"].append(out)
            if code is not None:
                by[n]["rc"] = code
            last = by[n]
            continue
        m = LEMON_LINE.match(line)
        if m:  # another log line: HTTP requests, the final answer
            ts, msg = m.groups()
            first = first if first is not None else local_ts(ts)
            last = None
            if msg.startswith("final_answer"):
                last = by["final"] = new_step(own=len(msg))
                order.append("final")
            continue
        if last is not None:  # continuation of a multi-line message
            if last is by.get("final"):
                last["own"] += len(line)
            else:
                last["outs"].append(line)
    return {"steps": [close(by[n]) for n in order], "in_total": None, "out_total": None}


def parse_episodes(agent_dir: Path) -> dict:
    eps = sorted((p for p in agent_dir.glob("episode-*") if p.is_dir()), key=lambda p: int(p.name.split("-")[1]))
    steps = []
    for i, ep in enumerate(eps):
        resp = (ep / "response.txt").read_text(errors="replace") if (ep / "response.txt").exists() else ""
        prompt = (ep / "prompt.txt").read_text(errors="replace") if (ep / "prompt.txt").exists() else ""
        parsed = maybe_json(resp.strip()) if resp.strip().startswith("{") else None
        calls = [maybe_json(c.strip()) for c in re.findall(r"<tool_call>(.*?)</tool_call>", resp, re.DOTALL)]
        if isinstance(parsed, dict) and parsed.get("commands"):  # Terminus-1 style JSON
            action = "\n".join(command_of("bash_command", c) for c in parsed["commands"] if isinstance(c, dict))
        elif any(isinstance(c, dict) for c in calls):  # Qwen-style <tool_call>{"name", "arguments"}</tool_call>
            action = "\n".join(command_of(c.get("name"), c.get("arguments") or {}) for c in calls if isinstance(c, dict))
        else:
            blocks = re.findall(r"```(?:bash|sh)?[ \t]*\n(.*?)```", resp, re.DOTALL)
            action = "\n".join(b.strip() for b in blocks)
        st = new_step(pre=len(prompt) if i == 0 else 0, own=len(resp))
        st["actions"].append(action)
        if i + 1 < len(eps) and (eps[i + 1] / "prompt.txt").exists():
            out = (eps[i + 1] / "prompt.txt").read_text(errors="replace")
            st["outs"].append(out)
            st["rc"] = exit_code(out)
        steps.append(close(st))
    return {"steps": steps, "in_total": None, "out_total": None}


PARSERS = {"atif": parse_atif, "claude": parse_claude, "gemini": parse_gemini, "grok": parse_grok,
           "mux": parse_mux, "hookele": parse_hookele, "opencode": parse_opencode, "clnkr": parse_clnkr,
           "capy": parse_capy, "codex": parse_codex, "dakou": parse_dakou, "lemon": parse_lemon}


# ---------------------------------------------------------------- one trial

def result_totals(res: dict) -> tuple[float | None, float | None]:
    ar = res.get("agent_result") or {}
    n_in, n_cache, n_out = ar.get("n_input_tokens") or 0, ar.get("n_cache_tokens") or 0, ar.get("n_output_tokens") or 0
    return ((n_in + n_cache if n_cache > n_in else n_in) or None), (n_out or None)


def tokens(steps: list[dict], mode: str, scale: bool, in_total, out_total, markers) -> tuple[list, list, list, str]:
    est_in = [s["est_in"] for s in steps]
    est_out = [s["est_out"] for s in steps]
    logged_in = [s["tin"] if s["tin"] else None for s in steps]
    used = mode
    if mode in ("logged", "logged_in") and not any(logged_in):
        used = "estimate"
    if used == "estimate":
        tin, tout = list(est_in), list(est_out)
        if scale and in_total and sum(tin) > 0:
            tin = [x * in_total / sum(est_in) for x in tin]
        if scale and out_total and sum(tout) > 0:
            tout = [x * out_total / sum(est_out) for x in tout]
        return tin, tout, [False] * len(steps), used
    pairs = [(a, e) for a, e in zip(logged_in, est_in) if a and e > 0]
    ratio = float(np.median([a / e for a, e in pairs])) if pairs else 1.0
    tin = [a if a else e * ratio for a, e in zip(logged_in, est_in)]
    flags = [bool(a) for a in logged_in]
    if used == "logged":
        tout = [s["tout"] if s["tout"] is not None else e for s, e in zip(steps, est_out)]
    else:  # logged_in: outputs estimated, scaled to the log's total
        tout = list(est_out)
        if scale and out_total and sum(tout) > 0:
            tout = [x * out_total / sum(est_out) for x in tout]
    if markers and in_total:  # summarization calls between steps
        rest_in, rest_out = in_total - sum(tin), (out_total or 0) - sum(tout)
        for i in markers:
            tin[i] += max(rest_in, 0) / len(markers)
            tout[i] += max(rest_out, 0) / len(markers)
    return tin, tout, flags, used


def convert_trial(name: str, trial: Path, spec: tuple) -> tuple[list[dict], dict]:
    parser, files, mode, scale, _ = spec
    res = read_json(trial / "result.json") or {}
    reward = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
    outcome = int(reward is not None and float(reward) >= 1.0)
    task = res.get("task_name") or trial.name.rsplit("__", 1)[0]
    exc = (res.get("exception_info") or {}).get("exception_type")
    r_in, r_out = result_totals(res)
    ae = res.get("agent_execution") or {}
    t0 = iso(ae.get("started_at"))
    exec_s = (iso(ae.get("finished_at")) - t0) if t0 and iso(ae.get("finished_at")) else None
    meta = {"submission": name, "job": trial.parent.name, "trial": trial.name, "task": task,
            "task_id": f"{task}@{trial.name.rsplit('__', 1)[-1]}", "reward": reward, "outcome": outcome,
            "exception": exc, "agent_exec_s": exec_s,
            "n_episodes": ((res.get("agent_result") or {}).get("metadata") or {}).get("n_episodes")
            if isinstance((res.get("agent_result") or {}).get("metadata"), dict) else None,
            "has_log": False, "parse_error": None, "placeholder": False, "n_steps": 0, "tokens_mode": None,
            "in_total": r_in, "out_total": r_out, "flag": FLAGS.get(name)}
    rx = re.compile(files)
    found = [p for p in trial.rglob("*") if p.is_file() and rx.match(p.relative_to(trial).as_posix())]
    parsed = None
    if found:
        meta["has_log"] = True
        try:
            parsed = parse_episodes(trial / "agent") if parser == "episodes" else PARSERS[parser](min(found))
        except Exception as err:  # noqa: BLE001 - one bad file must not stop the submission
            meta["parse_error"] = f"{type(err).__name__}: {str(err)[:200]}"
    steps = parsed["steps"] if parsed else []
    if not steps:
        meta["placeholder"] = True
        row = {"task_id": meta["task_id"], "agent": name, "step": 1, "tokens_in": r_in, "tokens_out": r_out or 0,
               "action": "", "observation": "", "outcome": outcome, "trial": trial.name, "job": meta["job"],
               "elapsed_s": None, "tokens_logged": False, "placeholder": True}
        return [row], meta
    ctx = 0
    for s in steps:
        if s.get("reset"):
            ctx = 0
        ctx += s.get("pre", 0)
        s["est_in"], s["est_out"] = ctx / 4, s["own"] / 4
        ctx += s["own"] + len(s["obs"])
    in_total = parsed.get("in_total") or r_in
    out_total = parsed.get("out_total") or r_out
    tin, tout, logged, used = tokens(steps, mode, scale, in_total, out_total, parsed.get("markers") or [])
    rows = []
    for k, (s, a, b, lg) in enumerate(zip(steps, tin, tout, logged)):
        obs = clip(s["obs"])
        if s["rc"] is not None:
            obs = f"<returncode>{s['rc']}</returncode>\n{obs}"
        if s.get("elapsed") is not None:
            el = s["elapsed"]
        elif s.get("t") is not None and t0 is not None:
            el = round(max(s["t"] - t0, 0.0), 1)
        else:
            el = None
        rows.append({"task_id": meta["task_id"], "agent": name, "step": k + 1, "tokens_in": round(float(a)),
                     "tokens_out": round(float(b)), "action": clip(s["action"]), "observation": obs,
                     "outcome": outcome, "trial": trial.name, "job": meta["job"], "elapsed_s": el,
                     "tokens_logged": lg, "placeholder": False})
    meta.update(n_steps=len(rows), tokens_mode=used, in_total=in_total, out_total=out_total,
                tokens_in=sum(r["tokens_in"] for r in rows), tokens_out=sum(r["tokens_out"] for r in rows),
                rc_steps=sum(s["rc"] is not None for s in steps), elapsed_last=rows[-1]["elapsed_s"])
    return rows, meta


# ---------------------------------------------------------------- one submission

def convert_submission(name: str, base: Path) -> tuple[list[dict], pd.DataFrame]:
    spec = SPECS[name]
    trials = sorted(p.parent for p in (base / "submissions" / "terminal-bench" / "2.0" / name).glob("*/*/result.json"))
    rows, metas = [], []
    for trial in trials:
        r, m = convert_trial(name, trial, spec)
        rows += r
        metas.append(m)
    meta = pd.DataFrame(metas)
    dup = meta["task_id"].duplicated(keep=False)
    if dup.any():  # the same trial id in two jobs: make task_id unique with the job
        fix = dict(zip(meta.loc[dup, "trial"] + "|" + meta.loc[dup, "job"],
                       meta.loc[dup, "task_id"] + "#" + meta.loc[dup, "job"]))
        for r in rows:
            r["task_id"] = fix.get(r["trial"] + "|" + r["job"], r["task_id"])
        meta.loc[dup, "task_id"] = meta.loc[dup, "task_id"] + "#" + meta.loc[dup, "job"]
    # placeholders without a logged total cost the submission's median run
    totals = [m.get("tokens_in", 0) + m.get("tokens_out", 0) for m in metas if not m["placeholder"]]
    median = float(np.median(totals)) if totals else 0.0
    for r in rows:
        if r["placeholder"] and not r["tokens_in"]:
            r["tokens_in"] = int(median)
        r["tokens_in"] = int(r["tokens_in"] or 0)
    return rows, meta


def spot_check(rows: list[dict], n_trials: int = 2, n_steps: int = 3, seed: int = 0) -> str:
    rng = random.Random(seed)
    ids = sorted({r["task_id"] for r in rows if not r["placeholder"]})
    lines = []
    for tid in rng.sample(ids, min(n_trials, len(ids))):
        run = [r for r in rows if r["task_id"] == tid]
        picks = sorted(rng.sample(range(len(run)), min(n_steps, len(run))))
        lines.append(f"  trial {tid}: {len(run)} steps, outcome {run[0]['outcome']}")
        for i in picks:
            r = run[i]
            esc = lambda s, n: "".join(c if c.isprintable() else " " for c in s[:n])
            lines.append(f"    step {r['step']}: in {r['tokens_in']} out {r['tokens_out']} t {r['elapsed_s']} | "
                         f"action: {esc(r['action'], 110)!r} | obs: {esc(r['observation'], 110)!r}")
    return "\n".join(lines)


def checks(name: str, rows: list[dict], meta: pd.DataFrame, outcomes: pd.DataFrame | None) -> dict:
    real = meta[~meta["placeholder"]]
    steps = real["n_steps"]
    st = {"submission": name, "tier": TIERS[name][0], "parser": SPECS[name][0], "tokens": SPECS[name][2],
          "exit_codes_logged": SPECS[name][4], "trials": len(meta), "with_log": int(meta["has_log"].sum()),
          "parsed": len(real), "placeholders": int(meta["placeholder"].sum()),
          "parse_errors": int(meta["parse_error"].notna().sum()), "steps": len(rows),
          "steps_median": float(steps.median()) if len(steps) else np.nan,
          "steps_max": int(steps.max()) if len(steps) else 0,
          "mean_outcome": float(meta["outcome"].mean()), "flag": FLAGS.get(name)}
    if outcomes is not None:
        ref = outcomes[outcomes["submission"] == name].set_index(["job", "trial"])
        joined = meta.set_index(["job", "trial"]).join(ref[["outcome"]].rename(columns={"outcome": "outcome_ref"}))
        st["outcome_checked"] = int(joined["outcome_ref"].notna().sum())
        st["outcome_mismatch"] = int(((joined["outcome"] != joined["outcome_ref"]) & joined["outcome_ref"].notna()).sum())
    if len(real):
        ratio_in = real["tokens_in"] / real["in_total"]
        ok = ratio_in.dropna()
        st["in_total_known"] = int(ok.shape[0])
        st["ratio_in_median"] = float(ok.median()) if len(ok) else np.nan
        st["ratio_in_within_10pct"] = float(((ok > 0.9) & (ok < 1.1)).mean()) if len(ok) else np.nan
        st["tokens_logged_share"] = float(np.mean([r["tokens_logged"] for r in rows if not r["placeholder"]]))
        st["rc_share"] = float(real["rc_steps"].sum() / max(real["n_steps"].sum(), 1))
        st["elapsed_known_share"] = float(np.mean([r["elapsed_s"] is not None for r in rows if not r["placeholder"]]))
        st["tokens_per_trial_median"] = float((real["tokens_in"] + real["tokens_out"]).median())
        st["zero_cost_steps"] = int(sum(1 for r in rows if r["tokens_in"] + r["tokens_out"] == 0))
        eps = real[real["n_episodes"].fillna(0) > 0]  # 0 when the agent timed out before finishing
        if len(eps):
            st["episodes_match"] = float((eps["n_episodes"] == eps["n_steps"]).mean())
    return st


def write_outputs(name: str, rows: list[dict], meta: pd.DataFrame, status: dict, log: str) -> None:
    for sub in ("steps", "trials", "features", "logs"):
        (OUT / sub).mkdir(parents=True, exist_ok=True)
    with gzip.open(OUT / "steps" / f"{name}.jsonl.gz", "wt") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    meta.to_parquet(OUT / "trials" / f"{name}.parquet")
    feats = features(rows, exit_codes_logged=SPECS[name][4])
    feats.to_pickle(OUT / "features" / f"{name}.pkl")
    status["feature_rows"] = len(feats)
    (OUT / "logs" / f"{name}.txt").write_text(log)
    path = OUT / "status.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    if len(old):
        old = old[old["submission"] != name]
    pd.concat([old, pd.DataFrame([status])], ignore_index=True).to_csv(path, index=False)


# ---------------------------------------------------------------- downloads and the disk

def folder_bytes(path: Path) -> int:
    return sum(p.stat().st_size for p in path.rglob("*") if p.is_file()) if path.exists() else 0


def tree() -> pd.DataFrame:
    t = pd.read_parquet(SAMPLE / "tree.parquet")
    t = t[t["branch"] == "main"]
    parts = t["path"].str.split("/")
    return t.assign(depth=parts.str.len(), submission=parts.str[3], job=parts.str[4], trial=parts.str[5],
                    rest=parts.str[6:].str.join("/"))


def plan(t: pd.DataFrame, name: str) -> pd.DataFrame:
    g = t[(t["submission"] == name) & (t["depth"] >= 7)]
    keep = (g["rest"] == "result.json") | g["rest"].str.match(SPECS[name][1])
    g = g[keep]
    return g[~g["path"].map(lambda p: p.startswith("/") or ".." in p.split("/"))]


def disk_ok(extra_bytes: int) -> tuple[bool, str]:
    free = shutil.disk_usage(OUT.parent).free / 1e9
    new = (folder_bytes(OUT) + folder_bytes(RAW) + folder_bytes(SAMPLE) + extra_bytes) / 1e9
    raw = (folder_bytes(RAW) + extra_bytes) / 1e9
    msg = f"free {free:.1f} GB, raw after download {raw:.2f} GB, all new data {new:.2f} GB"
    if free < FREE_MIN_GB:
        return False, "STOP: free space below 8 GB; " + msg
    if raw > RAW_MAX_GB:
        return False, "SKIP: raw data would exceed 2 GB; " + msg
    if new > NEW_MAX_GB:
        return False, "STOP: new data would exceed 4 GB; " + msg
    return True, msg


def download(paths: list[str], dest: Path, workers: int = 4) -> int:
    from huggingface_hub import get_session, hf_hub_url

    session = get_session()

    def one(path: str) -> int:
        target = dest / path
        if target.exists():
            return 0
        url = hf_hub_url(REPO, path, repo_type="dataset", revision=REVISION)
        for attempt in range(40):  # anonymous Hub limit: 3,000 requests per 5 minutes per IP
            try:
                r = session.get(url, follow_redirects=True, timeout=120)
            except Exception:  # noqa: BLE001 - network hiccup: back off and retry
                time.sleep(min(5 * 2 ** attempt, 300))
                continue
            if r.status_code == 200:
                target.parent.mkdir(parents=True, exist_ok=True)
                target.write_bytes(r.content)
                return 1
            if r.status_code in (429, 500, 502, 503, 504):
                wait = r.headers.get("Retry-After")
                time.sleep(float(wait) if wait and wait.replace(".", "").isdigit() else min(10 * 2 ** attempt, 300))
                continue
            raise RuntimeError(f"HTTP {r.status_code} for {path}")
        raise RuntimeError(f"gave up on {path}")

    done = 0
    with ThreadPoolExecutor(workers) as pool:
        for i, n in enumerate(pool.map(one, paths), 1):
            done += n
            if i % 2000 == 0:
                print(f"    {i}/{len(paths)} files", flush=True)
    return done


# ---------------------------------------------------------------- commands

def canonical_tasks(tasks: pd.Series) -> pd.Series:
    """Trial folders of a few submissions spell 'install-windows-3.11' as 'install-windows-3-11'."""
    dotted = {t.replace(".", "-"): t for t in tasks.dropna().unique() if "." in t}
    return tasks.map(lambda t: dotted.get(t, t))


def cmd_outcomes() -> None:
    jobs = pd.read_parquet(SAMPLE / "outcomes_from_jobs.parquet")
    have = jobs[jobs["eval"].notna()].copy()
    have["source"] = "job"
    missing = jobs[jobs["eval"].isna()][["submission", "job", "trial", "task"]]
    paths = [f"submissions/terminal-bench/2.0/{r.submission}/{r.job}/{r.trial}/result.json" for r in missing.itertuples()]
    dest = RAW / "_outcomes"
    ok, msg = disk_ok(5_000_000)
    print(f"{len(have)} outcomes from job files; fetching {len(paths)} trial result.json ({msg})")
    if not ok:
        raise SystemExit(msg)
    t = time.time()
    download(paths, dest)
    filled = []
    for r in missing.itertuples():
        res = read_json(dest / f"submissions/terminal-bench/2.0/{r.submission}/{r.job}/{r.trial}/result.json") or {}
        reward = ((res.get("verifier_result") or {}).get("rewards") or {}).get("reward")
        filled.append({"submission": r.submission, "job": r.job, "trial": r.trial, "task": r.task,
                       "reward": reward, "exception": (res.get("exception_info") or {}).get("exception_type"),
                       "source": "trial" if res else "missing"})
    out = pd.concat([have[["submission", "job", "trial", "task", "reward", "exception", "source"]],
                     pd.DataFrame(filled)], ignore_index=True)
    out["task"] = canonical_tasks(out["task"])
    out["outcome"] = (out["reward"] == 1.0).astype(int)
    out["tier"] = out["submission"].map(lambda s: TIERS[s][0])
    out["flag"] = out["submission"].map(FLAGS)
    OUT.mkdir(parents=True, exist_ok=True)
    out.to_parquet(OUT / "outcomes.parquet")
    shutil.rmtree(dest, ignore_errors=True)
    print(f"wrote {OUT / 'outcomes.parquet'}: {len(out)} trials, {out['submission'].nunique()} submissions, "
          f"sources {out['source'].value_counts().to_dict()}, reward missing {int(out['reward'].isna().sum())} "
          f"(counted as failures), {time.time() - t:.0f}s")


def record_failure(name: str, error: str) -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / "failures.csv"
    old = pd.read_csv(path) if path.exists() else pd.DataFrame()
    row = pd.DataFrame([{"submission": name, "error": error, "time": datetime.now(timezone.utc).isoformat()}])
    pd.concat([old, row], ignore_index=True).to_csv(path, index=False)


def cmd_run(names: list[str], from_sample: bool) -> None:
    outcomes = pd.read_parquet(OUT / "outcomes.parquet") if (OUT / "outcomes.parquet").exists() else None
    t_all = tree() if not from_sample else None
    for name in names:
        t0 = time.time()
        if from_sample:
            base, dl_s, raw_mb = SAMPLE, 0.0, 0.0
        else:
            files = plan(t_all, name)
            ok, msg = disk_ok(int(files["size"].sum()))
            print(f"== {name}: {len(files)} files, {files['size'].sum() / 1e6:.0f} MB; {msg}", flush=True)
            if not ok:
                print(msg, flush=True)
                if msg.startswith("STOP"):
                    raise SystemExit(msg)
                continue
            base = RAW / name
            try:
                download(files["path"].tolist(), base)
            except Exception as err:  # noqa: BLE001 - record it and go on with the next submission
                print(f"   FAILED download: {type(err).__name__}: {err}", flush=True)
                record_failure(name, f"download: {type(err).__name__}: {str(err)[:200]}")
                shutil.rmtree(base, ignore_errors=True)
                continue
            dl_s, raw_mb = time.time() - t0, folder_bytes(base) / 1e6
        t1 = time.time()
        try:
            rows, meta = convert_submission(name, base)
        except Exception as err:  # noqa: BLE001
            print(f"   FAILED conversion: {type(err).__name__}: {err}", flush=True)
            if not from_sample:
                record_failure(name, f"convert: {type(err).__name__}: {str(err)[:200]}")
                shutil.rmtree(base, ignore_errors=True)
            continue
        status = checks(name, rows, meta, outcomes)
        log = spot_check(rows)
        status.update(raw_mb=round(raw_mb, 1), download_s=round(dl_s), convert_s=round(time.time() - t1))
        if from_sample:
            print(f"== {name} (sample): {json.dumps({k: v for k, v in status.items() if k in ('trials', 'parsed', 'parse_errors', 'steps', 'ratio_in_median', 'tokens_logged_share', 'rc_share', 'elapsed_known_share', 'episodes_match')}, default=str)}")
            print(log)
            continue
        write_outputs(name, rows, meta, status, log)
        shutil.rmtree(base, ignore_errors=True)
        print(f"   converted: {status['parsed']}/{status['trials']} trials parsed, {status['steps']} steps, "
              f"outcome mismatches {status.get('outcome_mismatch')}, tokens in/logged total median "
              f"{status.get('ratio_in_median', float('nan')):.3f}, {status['download_s']}s download, "
              f"{status['convert_s']}s convert; raw deleted", flush=True)
        print(log, flush=True)


def cmd_limits() -> None:
    """Each task's agent time limit: the longest agent run among trials that hit it."""
    frames = [pd.read_parquet(p) for p in sorted((OUT / "trials").glob("*.parquet"))]
    meta = pd.concat(frames, ignore_index=True)
    hit = meta[meta["exception"] == "AgentTimeoutError"].dropna(subset=["agent_exec_s"])
    lim = hit.groupby("task")["agent_exec_s"].agg(limit_s="median", spread_s=lambda s: s.max() - s.min(), n="size")
    lim.reset_index().to_csv(OUT / "task_time_limits.csv", index=False)
    print(f"wrote {OUT / 'task_time_limits.csv'}: {len(lim)} of {meta['task'].nunique()} tasks")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("command", choices=["outcomes", "sample", "run", "limits"])
    parser.add_argument("names", nargs="*")
    parser.add_argument("--all", action="store_true", help="run: every tier-1-2 submission except BashAgent, Simplai")
    args = parser.parse_args()
    if args.command == "outcomes":
        cmd_outcomes()
    elif args.command == "limits":
        cmd_limits()
    else:
        names = args.names
        if args.all or not names:
            names = [n for n in SPECS if n not in LATER and n not in EXCLUDE]
            if args.command == "run":
                t = tree()
                sizes = {n: plan(t, n)["size"].sum() for n in names}
                done = set(pd.read_csv(OUT / "status.csv")["submission"]) if (OUT / "status.csv").exists() else set()
                names = sorted((n for n in names if n not in done), key=sizes.get)
        unknown = [n for n in names if n not in SPECS]
        if unknown:
            raise SystemExit(f"unknown submissions: {unknown}")
        cmd_run(names, from_sample=args.command == "sample")


if __name__ == "__main__":
    main()
