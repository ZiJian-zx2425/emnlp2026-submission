#!/usr/bin/env python3
"""
Process a prompts JSONL file row-by-row via the Claude CLI (claude --print).
Each row's user_prompt is piped to `claude --print --model sonnet`; the
response is parsed for reasoning and a JSON probability block, then appended
as one JSONL line to the raw output file.

Usage:
    python run_claude_proba_long_rowbyrow.py \
        --prompts  <path>/prompts_val0_200_test0_200.jsonl \
        --raw      <path>/raw_val0_200_test0_200.jsonl \
        --start    0
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time

# ─────────────────────────── helpers ────────────────────────────

CLAUDE_BIN = os.path.expanduser("~/.bun/bin/claude")


def _find_claude() -> str:
    for candidate in [CLAUDE_BIN,
                      os.path.expanduser("~/.bun/install/global/bin/claude"),
                      "/usr/local/bin/claude"]:
        if os.path.isfile(candidate):
            return candidate
    # fall back to PATH
    return "claude"


def extract_probability(text: str):
    """Return last float after '"probability":' in text, or None."""
    hits = re.findall(r'"probability"\s*:\s*([0-9]+(?:\.[0-9]*)?)', text)
    if hits:
        try:
            return round(float(hits[-1]), 6)
        except ValueError:
            pass
    return None


def split_reasoning_and_json(text: str):
    """
    Split response into (reasoning, raw_text).
    reasoning = prose before the final JSON block.
    raw_text   = full response (prose + JSON).
    """
    # Find the last '{' that starts a JSON block containing "probability"
    idx = text.rfind('{"probability"')
    if idx < 0:
        idx = text.rfind('{')
    if idx > 0:
        reasoning = text[:idx].strip()
    else:
        reasoning = text.strip()
    raw_text = text.strip()
    return reasoning, raw_text


def call_claude(user_prompt: str, system_prompt: str,
                claude_bin: str, timeout: int = 180) -> str:
    """
    Pipe user_prompt (with system_prompt prepended) into
    `claude --print --model sonnet` and return stdout.
    """
    # Prepend system context so Claude respects the role even via stdin.
    full_input = user_prompt if not system_prompt else (
        f"[System instruction: {system_prompt}]\n\n{user_prompt}"
    )

    result = subprocess.run(
        [
            claude_bin,
            "--print",
            "--model", "sonnet",
            "--permission-mode", "bypassPermissions",
            "--output-format", "text",
        ],
        input=full_input,
        capture_output=True,
        text=True,
        timeout=timeout,
    )
    return result.stdout.strip()


# ─────────────────────────── main ────────────────────────────────

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True, help="Path to prompts JSONL")
    parser.add_argument("--raw",     required=True, help="Path to raw output JSONL (append)")
    parser.add_argument("--start",   type=int, default=0,
                        help="Row index to start from (0-based). Rows before this are skipped.")
    args = parser.parse_args()

    claude_bin = _find_claude()
    print(f"[claude-long] claude binary: {claude_bin}", flush=True)

    # Resume: count already-written rows and advance start if needed.
    n_done_file = 0
    if os.path.exists(args.raw) and os.path.getsize(args.raw) > 0:
        with open(args.raw) as f:
            n_done_file = sum(1 for _ in f)
    start_idx = max(args.start, n_done_file)
    print(f"[claude-long] raw rows on disk: {n_done_file}, effective start: {start_idx}", flush=True)

    # Load prompts
    with open(args.prompts) as f:
        rows = [json.loads(line) for line in f]
    n_total = len(rows)
    print(f"[claude-long] total prompts: {n_total}", flush=True)

    if start_idx >= n_total:
        print(f"[claude-long] nothing to do (start_idx={start_idx} >= n_total={n_total}).", flush=True)
        sys.exit(0)

    os.makedirs(os.path.dirname(args.raw), exist_ok=True)

    with open(args.raw, "a") as out_f:
        for row in rows[start_idx:]:
            idx = row["index"]
            split = row["split"]
            print(f"[claude-long] → row {start_idx+1}/{n_total}  "
                  f"split={split} index={idx}", flush=True)

            try:
                raw_text = call_claude(
                    user_prompt=row["user_prompt"],
                    system_prompt=row.get("system_prompt", ""),
                    claude_bin=claude_bin,
                )
                prob = extract_probability(raw_text)
                reasoning, raw_text_clean = split_reasoning_and_json(raw_text)
                parsed = {"probability": prob} if prob is not None else None

            except subprocess.TimeoutExpired:
                err_msg = "TimeoutExpired: claude did not respond within 180 s"
                print(f"[claude-long] WARNING {err_msg}", flush=True)
                reasoning = err_msg
                raw_text_clean = err_msg
                parsed = None

            except Exception as exc:
                err_msg = f"Exception: {exc}"
                print(f"[claude-long] ERROR {err_msg}", flush=True)
                reasoning = err_msg
                raw_text_clean = err_msg
                parsed = None

            out_line = {
                "task":         row["task"],
                "split":        row["split"],
                "index":        row["index"],
                "patient_id":   row["patient_id"],
                "encounter_id": row["encounter_id"],
                "gold":         row["gold"],
                "parsed":       parsed,
                "reasoning":    reasoning,
                "raw_text":     raw_text_clean,
            }
            out_f.write(json.dumps(out_line) + "\n")
            out_f.flush()
            start_idx += 1

    final = sum(1 for _ in open(args.raw))
    print(f"[claude-long] Done. {args.raw} has {final} lines.", flush=True)


if __name__ == "__main__":
    main()
