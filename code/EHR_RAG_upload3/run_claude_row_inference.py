#!/usr/bin/env python3
"""
Row-by-row Claude Sonnet inference for clinical outcome prediction.

For each row in the prompts JSONL, calls:
    echo <user_prompt> | claude --print --model sonnet ...
Parses the output to extract reasoning and probability, then appends one
JSONL verdict line to the raw output file.

This script is designed to run inside a SLURM job (not login node).

Usage:
    CLAUDE_BIN=/path/to/claude python run_claude_row_inference.py \
        --prompts <prompts_jsonl> \
        --raw <raw_jsonl> \
        [--delay 1.0]
"""

import argparse
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path


def find_claude_bin() -> str:
    """Locate the claude CLI binary."""
    candidates = [
        os.environ.get("CLAUDE_BIN", ""),
        os.path.expanduser("~/.bun/bin/claude"),
        os.path.expanduser(
            "~/.bun/install/global/node_modules/@anthropic-ai/claude-code/bin/claude"
        ),
    ]
    for c in candidates:
        if c and Path(c).exists():
            return c
    # Try PATH
    import shutil
    found = shutil.which("claude")
    if found:
        return found
    raise RuntimeError("claude CLI not found. Set CLAUDE_BIN env var.")


def call_claude(claude_bin: str, user_prompt: str, model: str = "sonnet",
                timeout: int = 300) -> str:
    """
    Pipe user_prompt into `claude --print --model <model>` and return stdout.
    Returns empty string on failure.
    """
    cmd = [
        claude_bin,
        "--print",
        "--model", model,
        "--permission-mode", "bypassPermissions",
        "--output-format", "text",
    ]
    try:
        result = subprocess.run(
            cmd,
            input=user_prompt,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        if result.returncode != 0:
            print(f"  [warn] claude exit {result.returncode}: "
                  f"{result.stderr[:200]}", flush=True)
            return ""
        return result.stdout
    except subprocess.TimeoutExpired:
        print("  [warn] claude timed out", flush=True)
        return ""
    except Exception as e:
        print(f"  [warn] claude subprocess error: {e}", flush=True)
        return ""


def parse_response(raw_text: str) -> dict | None:
    """
    Extract reasoning and probability from Claude's raw text output.
    Handles both plain JSON and markdown code-block formats.
    Returns {"probability": float, "reasoning": str} or None.
    """
    raw_text = raw_text.strip()

    # Find JSON block — handles plain JSON or ```json ... ``` wrappers
    json_match = re.search(
        r'\{[^{}]*"probability"\s*:\s*([\d.]+)[^{}]*\}', raw_text
    )
    if not json_match:
        # Fallback: bare number after "probability"
        num_match = re.search(
            r'"?probability"?\s*[":]\s*([01]?\.[\d]+|[01]\b)', raw_text
        )
        if num_match:
            prob = float(num_match.group(1))
            reasoning = raw_text
        else:
            return None
    else:
        prob = float(json_match.group(1))
        # Everything before the JSON block is reasoning (strip code-fence markers)
        reasoning = raw_text[: json_match.start()]
        # Remove trailing ```json or ``` from reasoning
        reasoning = re.sub(r'```\w*\s*$', '', reasoning).strip()

    # Clamp
    prob = max(0.0, min(1.0, prob))

    return {"probability": round(prob, 4), "reasoning": reasoning}


def process_row(claude_bin: str, row: dict, model: str = "sonnet",
                max_retries: int = 2) -> dict:
    """Process one row: call Claude, parse response, return output dict."""
    user_prompt = row["user_prompt"]

    for attempt in range(max_retries + 1):
        raw_text = call_claude(claude_bin, user_prompt, model=model)

        if not raw_text:
            if attempt < max_retries:
                print(f"  [retry {attempt+1}] empty response, retrying...",
                      flush=True)
                time.sleep(3)
                continue
            else:
                return {
                    "task": row["task"],
                    "split": row["split"],
                    "index": row["index"],
                    "patient_id": row["patient_id"],
                    "encounter_id": row["encounter_id"],
                    "gold": row["gold"],
                    "parsed": None,
                    "reasoning": "Claude returned empty response after retries.",
                    "raw_text": "",
                }

        parsed = parse_response(raw_text)

        if parsed is None:
            if attempt < max_retries:
                print(f"  [retry {attempt+1}] parse failed, retrying...",
                      flush=True)
                time.sleep(3)
                continue
            else:
                return {
                    "task": row["task"],
                    "split": row["split"],
                    "index": row["index"],
                    "patient_id": row["patient_id"],
                    "encounter_id": row["encounter_id"],
                    "gold": row["gold"],
                    "parsed": None,
                    "reasoning": f"Could not parse probability from: {raw_text[:200]}",
                    "raw_text": raw_text,
                }

        # Success
        final_json = json.dumps({"probability": parsed["probability"]})
        full_raw = (parsed["reasoning"] + "\n\n" + final_json).strip()

        return {
            "task": row["task"],
            "split": row["split"],
            "index": row["index"],
            "patient_id": row["patient_id"],
            "encounter_id": row["encounter_id"],
            "gold": row["gold"],
            "parsed": {"probability": parsed["probability"]},
            "reasoning": parsed["reasoning"],
            "raw_text": full_raw,
        }

    # Should not reach here
    return {
        "task": row["task"],
        "split": row["split"],
        "index": row["index"],
        "patient_id": row["patient_id"],
        "encounter_id": row["encounter_id"],
        "gold": row["gold"],
        "parsed": None,
        "reasoning": "Unexpected failure.",
        "raw_text": "",
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--model", default="sonnet",
                        help="Claude model alias or full ID (e.g. claude-opus-4-7)")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Seconds to sleep between API calls (rate limit)")
    args = parser.parse_args()

    prompts_path = Path(args.prompts)
    raw_path = Path(args.raw)
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    claude_bin = find_claude_bin()
    print(f"[inference] claude CLI: {claude_bin}", flush=True)
    print(f"[inference] model: {args.model}", flush=True)
    print(f"[inference] HOME (account): {os.environ.get('HOME','?')}", flush=True)

    # Count rows already written (resume support)
    n_done = 0
    if raw_path.exists():
        with open(raw_path) as f:
            n_done = sum(1 for _ in f)

    # Load all prompts
    with open(prompts_path) as f:
        rows = [json.loads(l) for l in f]

    n_total = len(rows)
    print(f"[inference] total={n_total}  already_done={n_done}  "
          f"remaining={n_total - n_done}", flush=True)

    if n_done >= n_total:
        print("[inference] nothing to do.", flush=True)
        return

    with open(raw_path, "a") as out_f:
        for i, row in enumerate(rows[n_done:], start=n_done):
            t0 = time.time()
            print(f"[inference] row {i}/{n_total-1}  "
                  f"idx={row['index']}  gold={row['gold']}", flush=True)

            out = process_row(claude_bin, row, model=args.model)
            out_f.write(json.dumps(out) + "\n")
            out_f.flush()

            elapsed = time.time() - t0
            print(f"  -> prob={out['parsed']['probability'] if out['parsed'] else 'null'}"
                  f"  ({elapsed:.1f}s)", flush=True)

            # Rate limiting: sleep between calls
            if args.delay > 0 and i < n_total - 1:
                time.sleep(args.delay)

    with open(raw_path) as f:
        final_count = sum(1 for _ in f)
    print(f"[inference] done. raw file has {final_count}/{n_total} lines.",
          flush=True)


if __name__ == "__main__":
    main()
