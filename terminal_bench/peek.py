"""Print a downloaded file safely: text with control characters escaped, or the shape of JSON.

    .venv/bin/python -I terminal_bench/peek.py <file> [--chars 3000] [--tail]
    .venv/bin/python -I terminal_bench/peek.py <file.json|.jsonl> --shape [--depth 4]
    .venv/bin/python -I terminal_bench/peek.py <file.json> --get stats.evals

The files come from a public dataset and are untrusted: this only reads them. Escaping control
characters keeps terminal escape sequences in agent logs from acting on the terminal.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path


def safe(text: str) -> str:
    return "".join(c if (c.isprintable() or c in "\n\t") else f"\\x{ord(c):02x}" if ord(c) < 256
                   else f"\\u{ord(c):04x}" for c in text)


def shape(value, depth: int, indent: int = 0, key: str = "") -> list[str]:
    pad = "  " * indent
    label = f"{key}: " if key else ""
    if isinstance(value, dict):
        lines = [f"{pad}{label}dict({len(value)})"]
        if depth > 0:
            for i, (k, v) in enumerate(value.items()):
                if i >= 40:
                    lines.append(f"{pad}  ... {len(value) - 40} more keys")
                    break
                lines += shape(v, depth - 1, indent + 1, safe(str(k))[:60])
        return lines
    if isinstance(value, list):
        lines = [f"{pad}{label}list({len(value)})"]
        if depth > 0 and value:
            lines += shape(value[0], depth - 1, indent + 1, "[0]")
            if len(value) > 1 and type(value[-1]) is not type(value[0]):
                lines += shape(value[-1], depth - 1, indent + 1, "[-1]")
        return lines
    text = safe(repr(value))
    return [f"{pad}{label}{type(value).__name__} = {text[:100]}{'...' if len(text) > 100 else ''}"]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("file", type=Path)
    parser.add_argument("--chars", type=int, default=3000)
    parser.add_argument("--tail", action="store_true", help="show the end instead of the start")
    parser.add_argument("--shape", action="store_true", help="structure of a JSON or JSONL file")
    parser.add_argument("--depth", type=int, default=4)
    parser.add_argument("--get", help="dotted path into a JSON file, printed as JSON")
    parser.add_argument("--lines", type=int, default=3, help="JSONL records to show with --shape")
    args = parser.parse_args()
    raw = args.file.read_bytes()
    text = raw.decode("utf-8", errors="replace")
    print(f"# {args.file} ({len(raw):,} bytes)")
    if args.get or args.shape:
        if args.file.suffix == ".jsonl":
            records = [json.loads(line) for line in text.splitlines() if line.strip()]
            print(f"{len(records)} records")
            for r in records[: args.lines]:
                print("\n".join(shape(r, args.depth)))
            return
        value = json.loads(text)
        if args.get:
            for part in args.get.split("."):
                value = value[int(part)] if isinstance(value, list) else value[part]
            out = json.dumps(value, indent=1, ensure_ascii=True)
            print(safe(out[: args.chars]))
            return
        print("\n".join(shape(value, args.depth)))
        return
    part = text[-args.chars:] if args.tail else text[: args.chars]
    print(safe(part))


if __name__ == "__main__":
    main()
