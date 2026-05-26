#!/usr/bin/env python3
"""
Call `claude --print --model sonnet` for each row in a prompts JSONL file.
Appends one JSONL line per row to the raw output file. Resume-safe.

Usage:
    python run_claude_inference_rows.py \
        --prompts <prompts.jsonl> \
        --raw <raw.jsonl> \
        [--start-idx 0] \
        [--max-rows 9999]
"""
import argparse
import json
import os
import re
import subprocess
import sys
import tempfile
import time

CLAUDE_BIN = os.path.expanduser("~/.bun/bin/claude")
MODEL = "claude-sonnet-4-6"
MAX_TOKENS = 1024
RETRY_LIMIT = 3
RETRY_DELAY = 15  # seconds between retries


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", required=True)
    p.add_argument("--raw", required=True)
    p.add_argument("--start-idx", type=int, default=0)
    p.add_argument("--max-rows", type=int, default=999999)
    return p.parse_args()


def load_prompts(path, start_idx, max_rows):
    rows = []
    with open(path) as f:
        for i, line in enumerate(f):
            if i < start_idx:
                continue
            if len(rows) >= max_rows:
                break
            rows.append((i, json.loads(line)))
    return rows


def extract_probability(text):
    """Extract probability from the last JSON block in the response."""
    # Try to find the last {"probability": ...} block
    matches = list(re.finditer(r'\{[^{}]*"probability"\s*:\s*([0-9]*\.?[0-9]+)[^{}]*\}', text))
    if matches:
        m = matches[-1]
        val = float(m.group(1))
        return max(0.0, min(1.0, val))
    return None


def extract_reasoning(text):
    """Return the prose before the final JSON block."""
    # Find last occurrence of {"probability"
    idx = text.rfind('{"probability"')
    if idx == -1:
        # Try lowercase
        idx = text.rfind('"probability"')
    if idx > 0:
        return text[:idx].strip()
    return text.strip()


def call_claude(user_prompt):
    """Run claude --print with user_prompt piped via stdin. Returns response text."""
    env = os.environ.copy()
    env["PATH"] = os.path.expanduser("~/.bun/bin") + ":" + env.get("PATH", "")

    cmd = [
        CLAUDE_BIN,
        "--print",
        "--model", MODEL,
        "--output-format", "text",
        "--permission-mode", "bypassPermissions",
    ]

    result = subprocess.run(
        cmd,
        input=user_prompt,
        capture_output=True,
        text=True,
        env=env,
        timeout=120,
    )
    if result.returncode != 0:
        raise RuntimeError(f"claude exited {result.returncode}: {result.stderr[:300]}")
    return result.stdout.strip()


def process_row(row_idx, row):
    user_prompt = row["user_prompt"]
    last_err = None
    for attempt in range(RETRY_LIMIT):
        try:
            raw_text = call_claude(user_prompt)
            prob = extract_probability(raw_text)
            reasoning = extract_reasoning(raw_text)
            parsed = {"probability": round(prob, 4)} if prob is not None else None
            return {
                "task": row.get("task"),
                "split": row.get("split"),
                "index": row.get("index"),
                "patient_id": row.get("patient_id"),
                "encounter_id": row.get("encounter_id"),
                "gold": row.get("gold"),
                "parsed": parsed,
                "reasoning": reasoning,
                "raw_text": raw_text,
            }
        except Exception as e:
            last_err = e
            print(f"  [row {row_idx}] attempt {attempt+1} failed: {e}", flush=True)
            time.sleep(RETRY_DELAY)

    # All retries failed — write null row
    return {
        "task": row.get("task"),
        "split": row.get("split"),
        "index": row.get("index"),
        "patient_id": row.get("patient_id"),
        "encounter_id": row.get("encounter_id"),
        "gold": row.get("gold"),
        "parsed": None,
        "reasoning": f"ERROR after {RETRY_LIMIT} attempts: {last_err}",
        "raw_text": "",
    }


def main():
    args = parse_args()
    os.makedirs(os.path.dirname(args.raw), exist_ok=True)

    # Count already-done rows for resume
    n_done = 0
    if os.path.exists(args.raw):
        with open(args.raw) as f:
            n_done = sum(1 for _ in f)

    print(f"Prompts file : {args.prompts}", flush=True)
    print(f"Raw output   : {args.raw}", flush=True)
    print(f"Already done : {n_done}", flush=True)

    # Load remaining rows starting from args.start_idx, skip those already written
    effective_start = args.start_idx + n_done
    rows = load_prompts(args.prompts, effective_start, args.max_rows - n_done)
    print(f"Rows to process: {len(rows)}", flush=True)

    if not rows:
        print("Nothing to do.", flush=True)
        return

    with open(args.raw, "a") as out_f:
        for (file_idx, row) in rows:
            t0 = time.time()
            result = process_row(file_idx, row)
            elapsed = time.time() - t0
            out_f.write(json.dumps(result, ensure_ascii=False) + "\n")
            out_f.flush()
            prob_str = f"{result['parsed']['probability']:.3f}" if result["parsed"] else "NULL"
            print(
                f"  [row {file_idx:04d}] gold={row.get('gold')} pred={prob_str}  ({elapsed:.1f}s)",
                flush=True,
            )

    # Final count
    with open(args.raw) as f:
        final_count = sum(1 for _ in f)
    print(f"\nDone. raw file now has {final_count} lines.", flush=True)


if __name__ == "__main__":
    main()
