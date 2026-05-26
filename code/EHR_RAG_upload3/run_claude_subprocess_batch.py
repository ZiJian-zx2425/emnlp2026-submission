#!/usr/bin/env python3
"""
Process clinical outcome prompts by calling `claude --print` once per row.

Usage:
    python run_claude_subprocess_batch.py \
        --prompts <prompts.jsonl> \
        --raw <raw_output.jsonl> \
        [--start <int>]  # resume from this line index (default: count existing)

Each row in prompts.jsonl has fields: task, split, index, patient_id,
encounter_id, gold, system_prompt, user_prompt.

For each row, appends ONE jsonl line to raw with:
  task, split, index, patient_id, encounter_id, gold,
  parsed: {"probability": float} or null,
  reasoning: str,
  raw_text: str
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

CLAUDE_BIN = os.path.expanduser("~/.bun/bin/claude")
if not os.path.exists(CLAUDE_BIN):
    CLAUDE_BIN = "claude"

MODEL = "claude-sonnet-4-6"
TIMEOUT = 180  # seconds per prompt call


def call_claude(system_prompt: str, user_prompt: str) -> str:
    """Pipe system + user prompt to claude --print; return stdout."""
    combined = f"System instructions: {system_prompt}\n\n{user_prompt}"
    result = subprocess.run(
        [
            CLAUDE_BIN,
            "--print",
            "--model", MODEL,
            "--permission-mode", "bypassPermissions",
            "--output-format", "text",
        ],
        input=combined,
        capture_output=True,
        text=True,
        timeout=TIMEOUT,
        env={**os.environ, "PATH": os.path.expanduser("~/.bun/bin") + ":" + os.environ.get("PATH", "")},
    )
    return result.stdout.strip()


def parse_response(text: str):
    """Return (probability_float_or_None, reasoning_str, raw_text_str)."""
    raw_text = text

    # Find the last JSON object containing "probability"
    json_match = None
    for m in re.finditer(r'\{[^{}]*"probability"\s*:\s*([0-9.]+)[^{}]*\}', text):
        json_match = m

    if json_match is None:
        return None, text, raw_text

    prob = float(json_match.group(1))
    reasoning = text[: json_match.start()].strip()
    return prob, reasoning, raw_text


def count_lines(path: str) -> int:
    if not os.path.exists(path):
        return 0
    with open(path) as f:
        return sum(1 for line in f if line.strip())


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts", required=True)
    ap.add_argument("--raw", required=True)
    ap.add_argument("--start", type=int, default=None,
                    help="Line index to start from. Defaults to existing row count.")
    args = ap.parse_args()

    os.makedirs(os.path.dirname(args.raw), exist_ok=True)
    if not os.path.exists(args.raw):
        open(args.raw, "w").close()

    n_done = count_lines(args.raw) if args.start is None else args.start
    start = n_done

    with open(args.prompts) as f:
        all_rows = [json.loads(line) for line in f if line.strip()]

    n_total = len(all_rows)
    remaining = all_rows[start:]
    print(f"[runner] total={n_total}  already_done={start}  remaining={len(remaining)}", flush=True)

    if not remaining:
        print("[runner] nothing to do.", flush=True)
        return

    with open(args.raw, "a") as out_f:
        for i, row in enumerate(remaining, start=start):
            pid = row["patient_id"]
            split = row["split"]
            print(f"[runner] row {i+1}/{n_total}  patient={pid}  split={split}", flush=True)

            try:
                response = call_claude(row["system_prompt"], row["user_prompt"])
                prob, reasoning, raw_text = parse_response(response)
                parsed = {"probability": round(prob, 4)} if prob is not None else None
            except subprocess.TimeoutExpired:
                reasoning = "claude --print timed out"
                raw_text = ""
                parsed = None
            except Exception as e:
                reasoning = f"Error: {e}"
                raw_text = ""
                parsed = None

            out_line = {
                "task": row["task"],
                "split": row["split"],
                "index": row["index"],
                "patient_id": row["patient_id"],
                "encounter_id": row["encounter_id"],
                "gold": row["gold"],
                "parsed": parsed,
                "reasoning": reasoning,
                "raw_text": raw_text,
            }
            out_f.write(json.dumps(out_line) + "\n")
            out_f.flush()

    final_count = count_lines(args.raw)
    print(f"[runner] done. raw_jsonl has {final_count} lines.", flush=True)


if __name__ == "__main__":
    main()
