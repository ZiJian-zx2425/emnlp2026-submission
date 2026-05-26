#!/usr/bin/env python3
"""
Direct Claude API batch inference for clinical outcome prediction.
Reads prompts JSONL, calls claude --print for each row, writes raw JSONL.
Supports resume (skips rows already in raw output).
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


def call_claude(user_prompt: str, model: str = "claude-sonnet-4-6") -> str:
    """Run claude --print with the given user_prompt, return full text output."""
    with tempfile.NamedTemporaryFile(mode="w", suffix=".txt", delete=False) as f:
        f.write(user_prompt)
        prompt_path = f.name
    try:
        result = subprocess.run(
            [CLAUDE_BIN, "--print", "--model", model,
             "--permission-mode", "bypassPermissions",
             "--output-format", "text"],
            input=user_prompt,
            capture_output=True,
            text=True,
            timeout=120,
            env={**os.environ, "PATH": os.path.expanduser("~/.bun/bin") + ":" + os.environ.get("PATH", "")},
        )
        return result.stdout.strip()
    finally:
        os.unlink(prompt_path)


def parse_probability(text: str):
    """Extract probability from model output. Returns float or None."""
    # Try to find JSON block at end
    json_pattern = r'\{[^{}]*"probability"\s*:\s*([0-9]*\.?[0-9]+)[^{}]*\}'
    matches = re.findall(json_pattern, text, re.DOTALL)
    if matches:
        try:
            return float(matches[-1])
        except ValueError:
            pass
    # Fallback: find last occurrence of probability value
    prob_pattern = r'"probability"\s*:\s*([0-9]*\.?[0-9]+)'
    matches = re.findall(prob_pattern, text)
    if matches:
        try:
            return float(matches[-1])
        except ValueError:
            pass
    return None


def extract_reasoning(text: str) -> str:
    """Extract reasoning prose (everything before the final JSON block)."""
    # Find last JSON block
    json_pattern = r'\{[^{}]*"probability"\s*:\s*[0-9]*\.?[0-9]+[^{}]*\}'
    matches = list(re.finditer(json_pattern, text, re.DOTALL))
    if matches:
        last_match = matches[-1]
        reasoning = text[:last_match.start()].strip()
        return reasoning if reasoning else text.strip()
    return text.strip()


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts-jsonl", required=True)
    parser.add_argument("--raw-jsonl", required=True)
    parser.add_argument("--start-index", type=int, default=0)
    parser.add_argument("--n-rows", type=int, default=None)
    parser.add_argument("--model", default="claude-sonnet-4-6")
    parser.add_argument("--sleep", type=float, default=0.5,
                        help="Seconds to sleep between API calls")
    args = parser.parse_args()

    # Read all prompts
    with open(args.prompts_jsonl) as f:
        prompts = [json.loads(l) for l in f]

    # Count already-done rows
    os.makedirs(os.path.dirname(args.raw_jsonl), exist_ok=True)
    n_done = 0
    if os.path.exists(args.raw_jsonl):
        with open(args.raw_jsonl) as f:
            n_done = sum(1 for l in f if l.strip())

    start = max(args.start_index, n_done)
    end = len(prompts) if args.n_rows is None else min(start + args.n_rows, len(prompts))

    print(f"[batch] prompts={len(prompts)}  already_done={n_done}  "
          f"processing [{start}, {end})")
    sys.stdout.flush()

    n_success = 0
    n_fail = 0

    with open(args.raw_jsonl, "a") as out_f:
        for i in range(start, end):
            row = prompts[i]
            user_prompt = row["user_prompt"]

            print(f"[{i+1}/{end}] task={row['task']} split={row['split']} "
                  f"idx={row['index']} gold={row['gold']}", end=" ... ", flush=True)

            try:
                raw_text = call_claude(user_prompt, model=args.model)
                prob = parse_probability(raw_text)
                reasoning = extract_reasoning(raw_text)

                if prob is None:
                    print(f"WARN: could not parse probability from output")
                    parsed = None
                else:
                    parsed = {"probability": round(float(prob), 4)}
                    print(f"prob={prob:.3f}")

                out_row = {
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
                out_f.write(json.dumps(out_row) + "\n")
                out_f.flush()
                n_success += 1

            except subprocess.TimeoutExpired:
                print(f"TIMEOUT")
                out_row = {
                    "task": row["task"],
                    "split": row["split"],
                    "index": row["index"],
                    "patient_id": row["patient_id"],
                    "encounter_id": row["encounter_id"],
                    "gold": row["gold"],
                    "parsed": None,
                    "reasoning": "Claude CLI timed out after 120s",
                    "raw_text": "",
                }
                out_f.write(json.dumps(out_row) + "\n")
                out_f.flush()
                n_fail += 1

            except Exception as e:
                print(f"ERROR: {e}")
                out_row = {
                    "task": row["task"],
                    "split": row["split"],
                    "index": row["index"],
                    "patient_id": row["patient_id"],
                    "encounter_id": row["encounter_id"],
                    "gold": row["gold"],
                    "parsed": None,
                    "reasoning": f"Exception: {e}",
                    "raw_text": "",
                }
                out_f.write(json.dumps(out_row) + "\n")
                out_f.flush()
                n_fail += 1

            if args.sleep > 0:
                time.sleep(args.sleep)

    total = n_success + n_fail
    print(f"\n[batch] done. processed={total}  success={n_success}  fail={n_fail}")
    final_count = 0
    with open(args.raw_jsonl) as f:
        final_count = sum(1 for l in f if l.strip())
    print(f"[batch] raw_jsonl final row count: {final_count}")


if __name__ == "__main__":
    main()
