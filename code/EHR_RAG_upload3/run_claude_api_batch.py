#!/usr/bin/env python3
"""
Process clinical outcome prediction prompts by calling `claude --print` per row.
Reads prompts JSONL, appends one output line per row, supports resume.
Usage: python3 run_claude_api_batch.py <prompts_jsonl> <raw_jsonl> [start_index]
"""
import json
import os
import re
import subprocess
import sys
import time

CLAUDE_BIN = os.path.expanduser("~/.bun/bin/claude")
MODEL = "claude-sonnet-4-6"
RETRY_WAIT = 30
MAX_RETRIES = 4


def parse_probability(text: str):
    for pat in [r'\{"probability":\s*([\d.]+)\}', r'"probability":\s*([\d.]+)']:
        m = re.search(pat, text)
        if m:
            try:
                p = float(m.group(1))
                if 0.0 <= p <= 1.0:
                    return p
            except ValueError:
                pass
    return None


def split_reasoning_and_json(text: str):
    lines = text.strip().splitlines()
    json_idx = None
    for i in range(len(lines) - 1, -1, -1):
        stripped = lines[i].strip()
        if stripped.startswith('{') and stripped.endswith('}'):
            try:
                json.loads(stripped)
                json_idx = i
                break
            except json.JSONDecodeError:
                pass
    reasoning = '\n'.join(lines[:json_idx]).strip() if json_idx is not None else text.strip()
    return reasoning, text.strip()


def call_claude(system_prompt: str, user_prompt: str) -> str:
    # Pass user_prompt directly as stdin; system_prompt prepended as context line
    # The user_prompt already contains the full clinical context.
    full_input = user_prompt
    env = os.environ.copy()
    env["PATH"] = os.path.expanduser("~/.bun/bin") + ":" + env.get("PATH", "")

    for attempt in range(MAX_RETRIES):
        try:
            result = subprocess.run(
                [CLAUDE_BIN, "--print",
                 "--model", MODEL,
                 "--permission-mode", "bypassPermissions"],
                input=full_input,
                capture_output=True,
                text=True,
                timeout=180,
                env=env,
            )
            if result.returncode == 0:
                return result.stdout.strip()
            err = result.stderr.strip()
            print(f"  [attempt {attempt+1}] exit={result.returncode} stderr={err[:200]}", flush=True)
            if "rate" in err.lower() or "429" in err:
                time.sleep(RETRY_WAIT)
            elif attempt < MAX_RETRIES - 1:
                time.sleep(10 * (attempt + 1))
            else:
                raise RuntimeError(f"claude CLI failed: {err[:300]}")
        except subprocess.TimeoutExpired:
            print(f"  [attempt {attempt+1}] timeout", flush=True)
            if attempt >= MAX_RETRIES - 1:
                raise
            time.sleep(15)
    raise RuntimeError("Exhausted retries")


def main():
    if len(sys.argv) < 3:
        print("Usage: run_claude_api_batch.py <prompts_jsonl> <raw_jsonl> [start_index]")
        sys.exit(1)

    prompts_path = sys.argv[1]
    raw_path = sys.argv[2]
    forced_start = int(sys.argv[3]) if len(sys.argv) > 3 else None

    with open(prompts_path) as f:
        prompts = [json.loads(l) for l in f if l.strip()]

    os.makedirs(os.path.dirname(raw_path), exist_ok=True)
    open(raw_path, 'a').close()

    with open(raw_path) as f:
        n_done = sum(1 for l in f if l.strip())

    start = forced_start if forced_start is not None else n_done
    remaining = len(prompts) - start
    print(f"Prompts: {len(prompts)}  done: {n_done}  start: {start}  remaining: {remaining}", flush=True)

    if remaining <= 0:
        print("Nothing to do.", flush=True)
        return

    with open(raw_path, 'a') as out_f:
        for i, row in enumerate(prompts[start:], start=start):
            sys_prompt = row.get('system_prompt',
                'You are an experienced clinical outcome predictor. Return strict JSON only.')
            print(f"[{i+1}/{len(prompts)}] split={row['split']} index={row['index']} "
                  f"patient={row['patient_id']} gold={row['gold']}", flush=True)
            try:
                raw_text = call_claude(sys_prompt, row['user_prompt'])
                reasoning, raw_full = split_reasoning_and_json(raw_text)
                prob = parse_probability(raw_text)
                out = {
                    "task": row['task'],
                    "split": row['split'],
                    "index": row['index'],
                    "patient_id": row['patient_id'],
                    "encounter_id": row['encounter_id'],
                    "gold": row['gold'],
                    "parsed": {"probability": prob} if prob is not None else None,
                    "reasoning": reasoning,
                    "raw_text": raw_full,
                }
            except Exception as e:
                print(f"  ERROR: {e}", flush=True)
                out = {
                    "task": row['task'],
                    "split": row['split'],
                    "index": row['index'],
                    "patient_id": row['patient_id'],
                    "encounter_id": row['encounter_id'],
                    "gold": row['gold'],
                    "parsed": None,
                    "reasoning": f"CLI error: {e}",
                    "raw_text": "",
                }
            out_f.write(json.dumps(out) + '\n')
            out_f.flush()
            time.sleep(0.5)

    final_count = sum(1 for _ in open(raw_path) if _.strip())
    print(f"Done. {raw_path} now has {final_count} lines.", flush=True)


if __name__ == "__main__":
    main()
