"""Which per-step log each submission has, and what it holds, from the downloaded sample trials.

    .venv/bin/python -I terminal_bench/formats.py data/tb2_sample               # one table row per trial
    .venv/bin/python -I terminal_bench/formats.py data/tb2_sample --heads       # first bytes of each log

For every sampled trial: the outcome and token totals from result.json, then every agent log
it has, parsed as far as its format allows. Formats recognized:

    atif          agent/trajectory.json (Harbor's Agent Trajectory Interchange Format, ATIF-v1.x):
                  steps with source user/agent/system, message, tool_calls, observation, and
                  per-step metrics (prompt_tokens, completion_tokens, cached_tokens, cost_usd)
    episodes      agent/episode-<n>/prompt.txt + response.txt (Terminus-1 style): one model call
                  per episode, text only
    claude_stream agent/claude-code.txt: Claude Code stream-json, one JSON event per line, with
                  per-message usage
    claude_session agent/sessions/projects/*/<id>.jsonl: Claude Code session file
    gemini        agent/gemini-cli.trajectory.json: Gemini CLI messages with per-message tokens
    jsonl         any other JSON-lines log (codex.txt, traj.jsonl, events.jsonl, ...): counted by
                  event type
    text          free text (forge-output.txt, polaris.txt, stdout.txt, ...): size only

The files are untrusted data: they are parsed as JSON or measured, never executed.

Output: terminal_bench/results/format_probe.csv (one row per sampled trial and log file)
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

import pandas as pd

RESULTS = Path(__file__).parent / "results"
SKIP = re.compile(r"(^|/)(install\.sh|setup/|command-\d+/command\.txt|return-code\.txt|\.claim_)")


def safe(text: str) -> str:
    return "".join(c if c.isprintable() else "?" for c in text)


def read_json(path: Path):
    try:
        return json.loads(path.read_text(errors="replace"))
    except (json.JSONDecodeError, OSError, UnicodeDecodeError):
        return None


def read_jsonl(path: Path) -> list | None:
    records, bad = [], 0
    for line in path.read_text(errors="replace").splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            records.append(json.loads(line))
        except json.JSONDecodeError:
            bad += 1
    return records if records and bad <= len(records) else None


def trial_summary(trial: Path) -> dict:
    res = read_json(trial / "result.json") or {}
    ar = res.get("agent_result") or {}
    vr = res.get("verifier_result") or {}
    exc = res.get("exception_info") or {}
    meta = ar.get("metadata") or {}
    return {
        "reward": (vr.get("rewards") or {}).get("reward"),
        "n_input_tokens": ar.get("n_input_tokens"), "n_cache_tokens": ar.get("n_cache_tokens"),
        "n_output_tokens": ar.get("n_output_tokens"), "cost_usd": ar.get("cost_usd"),
        "exception": exc.get("exception_type"),
        "agent_name": (res.get("agent_info") or {}).get("name"),
        "model": ((res.get("agent_info") or {}).get("model_info") or {}).get("name"),
        "meta_keys": ",".join(sorted(meta.keys()))[:120] if isinstance(meta, dict) else "",
        "n_episodes_meta": meta.get("n_episodes") if isinstance(meta, dict) else None,
    }


def probe_atif(path: Path) -> dict:
    d = read_json(path)
    if not isinstance(d, dict) or "steps" not in d:
        return {"format": "json?", "ok": False}
    steps = d.get("steps") or []
    agent = [s for s in steps if s.get("source") == "agent"]
    with_tokens = [s for s in agent if (s.get("metrics") or {}).get("prompt_tokens") is not None]
    with_tools = [s for s in agent if s.get("tool_calls")]
    with_obs = [s for s in agent if s.get("observation")]
    fn = Counter(tc.get("function_name") for s in agent for tc in (s.get("tool_calls") or []))
    obs_text = json.dumps([s.get("observation") for s in agent])[:200000]
    return {"format": "atif", "schema": d.get("schema_version"), "ok": True,
            "steps": len(steps), "agent_steps": len(agent), "steps_with_tokens": len(with_tokens),
            "steps_with_tool_calls": len(with_tools), "steps_with_observation": len(with_obs),
            "tools": ";".join(f"{k}:{v}" for k, v in fn.most_common(6)),
            "exit_code_visible": bool(re.search(r"exit[_ ]code|returncode|Exit code", obs_text)),
            "final_prompt_tokens": (d.get("final_metrics") or {}).get("total_prompt_tokens")}


def probe_episodes(agent_dir: Path) -> dict:
    eps = [p for p in agent_dir.glob("episode-*") if p.is_dir()]
    resp = [p for p in eps if (p / "response.txt").exists()]
    chars = sum((p / "response.txt").stat().st_size for p in resp)
    return {"format": "episodes", "ok": bool(resp), "steps": len(eps), "agent_steps": len(resp),
            "response_chars": chars}


def probe_jsonl(path: Path, kind: str) -> dict:
    records = read_jsonl(path)
    if records is None:
        return {"format": "text", "ok": False}
    types = Counter()
    usage = 0
    for r in records:
        if not isinstance(r, dict):
            types[type(r).__name__] += 1
            continue
        t = r.get("type") or r.get("event") or r.get("kind") or r.get("role") or "?"
        types[str(t)[:30]] += 1
        blob = json.dumps(r)[:5000]
        if re.search(r'"(usage|input_tokens|prompt_tokens|token_count|tokens)"', blob):
            usage += 1
    return {"format": kind, "ok": True, "steps": len(records),
            "tools": ";".join(f"{k}:{v}" for k, v in types.most_common(8)),
            "records_with_usage": usage}


def probe_gemini(path: Path) -> dict:
    d = read_json(path)
    if d is None:
        return {"format": "gemini?", "ok": False}
    msgs = d.get("messages") if isinstance(d, dict) else d
    if not isinstance(msgs, list):
        return {"format": "gemini?", "ok": False, "tools": ",".join(list(d)[:10]) if isinstance(d, dict) else ""}
    types = Counter(str(m.get("type") or m.get("role")) for m in msgs if isinstance(m, dict))
    tokens = sum(1 for m in msgs if isinstance(m, dict) and m.get("tokens"))
    return {"format": "gemini", "ok": True, "steps": len(msgs),
            "tools": ";".join(f"{k}:{v}" for k, v in types.most_common(6)), "records_with_usage": tokens}


def probe_file(path: Path, rel: str) -> dict:
    name = path.name
    if name == "trajectory.json" or name.endswith("-trajectory.json") and "gemini" not in name:
        return probe_atif(path)
    if name == "gemini-cli.trajectory.json":
        return probe_gemini(path)
    if name == "claude-code.txt":
        return probe_jsonl(path, "claude_stream")
    if "/sessions/projects/" in rel and name.endswith(".jsonl"):
        return probe_jsonl(path, "claude_session")
    if name.endswith(".jsonl") or name in {"codex.txt", "opencode.txt", "blobfish-output.txt"}:
        out = probe_jsonl(path, "jsonl")
        if out["ok"]:
            return out
    return {"format": "text", "ok": True, "steps": None}


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("root", type=Path)
    parser.add_argument("--heads", action="store_true", help="print the first bytes of each main log")
    parser.add_argument("--chars", type=int, default=300)
    args = parser.parse_args()
    base = args.root / "submissions" / "terminal-bench" / "2.0"
    rows = []
    for result in sorted(base.glob("*/*/*/result.json")):
        trial = result.parent
        submission = trial.parts[-3]
        summary = {"submission": submission, "trial": trial.name, **trial_summary(trial)}
        logs = [p for p in sorted(trial.rglob("*")) if p.is_file()
                and p.relative_to(trial).parts[0] in ("agent", "artifacts") or p.name == "agent_output.txt"]
        logs = [p for p in logs if not SKIP.search(str(p.relative_to(trial)))]
        episode_dirs = (trial / "agent").glob("episode-*")
        if any(True for _ in episode_dirs):
            rows.append({**summary, "file": "agent/episode-*/", "mb": None, **probe_episodes(trial / "agent")})
            logs = [p for p in logs if "/episode-" not in str(p)]
        for p in logs:
            rel = str(p.relative_to(trial))
            row = {**summary, "file": rel, "mb": p.stat().st_size / 1e6, **probe_file(p, rel)}
            rows.append(row)
            if args.heads and p.stat().st_size > 2000:
                head = safe(p.read_text(errors="replace")[: args.chars])
                print(f"--- {submission} | {rel} ({p.stat().st_size:,} B): {head}")
        if not logs:
            rows.append({**summary, "file": None, "format": "none", "ok": False})
    out = pd.DataFrame(rows)
    RESULTS.mkdir(parents=True, exist_ok=True)
    out.to_csv(RESULTS / "format_probe.csv", index=False)
    print(f"wrote {RESULTS / 'format_probe.csv'}: {len(out)} rows, {out['trial'].nunique()} trials")


if __name__ == "__main__":
    main()
