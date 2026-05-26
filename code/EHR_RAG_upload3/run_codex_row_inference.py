#!/usr/bin/env python3
"""
Row-by-row Codex CLI (GPT-5.5) inference for clinical outcome prediction.

For each row in prompts JSONL, calls:
    echo <user_prompt> | codex exec --full-auto --skip-git-repo-check ...

Parses response → reasoning + probability → appends one JSONL verdict line.

This is the per-row analogue of run_ehrshot_codex_exec_batch.sh which runs
a single codex session over all 500 prompts (and tends to template the
responses). Per-row gives each prompt its own independent LLM call.

Usage:
    python run_codex_row_inference.py \
        --prompts <prompts_jsonl> \
        --raw <raw_jsonl> \
        [--delay 1.0]
"""

import argparse
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path


def find_codex_bin() -> str:
    """Prefer the newer codex bundled with VSCode's OpenAI ChatGPT extension."""
    candidates = sorted(
        Path("<LOCAL_HOME>/.vscode-server/extensions").glob(
            "openai.chatgpt-*/bin/linux-x86_64/codex"
        ),
        key=lambda p: str(p),
    )
    if candidates:
        return str(candidates[-1])
    # Fallback to conda-env codex
    conda_codex = "/path/to/workspace/aki_data_processing/codex_cli/bin/codex"
    if os.path.exists(conda_codex):
        return conda_codex
    found = shutil.which("codex")
    if found:
        return found
    raise RuntimeError("codex CLI not found")


def call_codex(codex_bin: str, user_prompt: str, model: str,
               timeout: int = 240) -> str:
    """
    Pipe user_prompt as a single-shot prompt to `codex exec`, capture stdout.
    Returns the raw stdout (codex CLI banner + response). We'll parse the
    response section out in parse_response().
    """
    cmd = [
        codex_bin, "exec",
        "--full-auto",
        "--skip-git-repo-check",
        "-C", "/path/to/project",
        "-m", model,
        "-",  # read prompt from stdin
    ]
    try:
        result = subprocess.run(
            cmd,
            input=user_prompt,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return result.stdout
    except subprocess.TimeoutExpired:
        return ""
    except Exception as e:
        print(f"  [warn] codex subprocess error: {e}", flush=True)
        return ""


# Codex CLI banner sections we want to skip
_BANNER_END = re.compile(r"--------\s*$", re.MULTILINE)


def extract_codex_response(stdout: str) -> str:
    """
    Codex CLI prints:
        --------
        workdir: ...
        model: ...
        ...
        --------
        user
        <user prompt>
        codex
        <RESPONSE>     ← this is what we want
        tokens used
        N
    Find content between 'codex\n' and 'tokens used'.
    """
    # Find last occurrence of 'codex' followed by content + 'tokens used'
    m = re.search(r"\ncodex\n(.+?)\ntokens used\n", stdout, re.DOTALL)
    if m:
        return m.group(1).strip()
    # Fallback: everything after the LAST '--------'
    parts = stdout.split("--------")
    if len(parts) > 1:
        return parts[-1].strip()
    return stdout.strip()


def parse_response(stdout: str, binary: bool = False) -> dict | None:
    """Extract probability/decision + reasoning from codex response."""
    response = extract_codex_response(stdout)
    if not response:
        return None

    if binary:
        # Force a single integer 0 or 1 from {"decision": 0|1}
        m = re.search(r'\{[^{}]*"decision"\s*:\s*([01])\b[^{}]*\}', response)
        if m:
            dec = int(m.group(1))
            reasoning = response[: m.start()].strip()
            reasoning = re.sub(r'```\w*\s*$', '', reasoning).strip()
        else:
            # Fallback: bare "decision: 0" / "decision: 1"
            m2 = re.search(r'"?decision"?\s*[:\s]\s*([01])\b', response)
            if m2:
                dec = int(m2.group(1))
                reasoning = response
            else:
                return None
        return {"decision": dec, "probability": float(dec),
                "reasoning": reasoning, "raw_response": response}

    # Find JSON block with probability
    m = re.search(r'\{[^{}]*"probability"\s*:\s*([\d.]+)[^{}]*\}', response)
    if m:
        prob = float(m.group(1))
        reasoning = response[: m.start()].strip()
        # Remove markdown code fences from reasoning end
        reasoning = re.sub(r'```\w*\s*$', '', reasoning).strip()
    else:
        # Fallback: bare "probability: X" or "X.XX"
        m2 = re.search(r'"?probability"?\s*[:\s]\s*([01]?\.[\d]+|[01]\b)', response)
        if m2:
            prob = float(m2.group(1))
            reasoning = response
        else:
            return None

    prob = max(0.0, min(1.0, prob))
    return {"probability": round(prob, 4), "reasoning": reasoning,
            "raw_response": response}


def process_row(codex_bin: str, row: dict, model: str,
                max_retries: int = 2, binary: bool = False) -> dict:
    user_prompt = row["user_prompt"]
    for attempt in range(max_retries + 1):
        stdout = call_codex(codex_bin, user_prompt, model)
        if not stdout:
            if attempt < max_retries:
                print(f"  [retry {attempt+1}] empty stdout, retrying...", flush=True)
                time.sleep(3)
                continue
            return {
                "task": row["task"], "split": row["split"], "index": row["index"],
                "patient_id": row["patient_id"], "encounter_id": row["encounter_id"],
                "gold": row["gold"],
                "parsed": None,
                "reasoning": "Codex returned empty after retries.",
                "raw_text": "",
            }
        parsed = parse_response(stdout, binary=binary)
        if parsed is None:
            if attempt < max_retries:
                print(f"  [retry {attempt+1}] parse failed, retrying...", flush=True)
                time.sleep(3)
                continue
            return {
                "task": row["task"], "split": row["split"], "index": row["index"],
                "patient_id": row["patient_id"], "encounter_id": row["encounter_id"],
                "gold": row["gold"],
                "parsed": None,
                "reasoning": f"Could not parse {'decision' if binary else 'probability'} from: {stdout[:200]}",
                "raw_text": stdout[:1000],
            }
        # Success
        if binary:
            final_json = json.dumps({"decision": parsed["decision"]})
            parsed_out = {"decision": parsed["decision"],
                          "probability": parsed["probability"]}
        else:
            final_json = json.dumps({"probability": parsed["probability"]})
            parsed_out = {"probability": parsed["probability"]}
        full_raw = parsed["reasoning"] + "\n\n" + final_json
        return {
            "task": row["task"], "split": row["split"], "index": row["index"],
            "patient_id": row["patient_id"], "encounter_id": row["encounter_id"],
            "gold": row["gold"],
            "parsed": parsed_out,
            "reasoning": parsed["reasoning"],
            "raw_text": full_raw,
        }
    # Unreachable
    return {}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--raw", required=True)
    parser.add_argument("--model", default="gpt-5.5")
    parser.add_argument("--delay", type=float, default=1.0,
                        help="Seconds between API calls.")
    parser.add_argument("--binary", action="store_true",
                        help="Parse {\"decision\": 0|1} instead of {\"probability\": float}.")
    parser.add_argument("--start-idx", type=int, default=None,
                        help="Process prompts[start:end] (0-based, half-open). For sharding.")
    parser.add_argument("--end-idx", type=int, default=None,
                        help="Process prompts[start:end] (0-based, half-open). For sharding.")
    args = parser.parse_args()

    prompts_path = Path(args.prompts)
    raw_path = Path(args.raw)
    raw_path.parent.mkdir(parents=True, exist_ok=True)

    codex_bin = find_codex_bin()
    print(f"[inference] codex CLI: {codex_bin}", flush=True)
    print(f"[inference] model: {args.model}", flush=True)
    # Show version for debug
    try:
        v = subprocess.check_output([codex_bin, "--version"],
                                    text=True, timeout=10).strip()
        print(f"[inference] codex version: {v}", flush=True)
    except Exception:
        pass

    # Resume: count rows already in raw
    n_done = 0
    if raw_path.exists():
        with raw_path.open() as f:
            n_done = sum(1 for _ in f)

    with prompts_path.open() as f:
        rows = [json.loads(l) for l in f]
    n_full = len(rows)
    if args.start_idx is not None or args.end_idx is not None:
        s = args.start_idx if args.start_idx is not None else 0
        e = args.end_idx if args.end_idx is not None else n_full
        s = max(0, min(s, n_full))
        e = max(s, min(e, n_full))
        rows = rows[s:e]
        print(f"[inference] sharded slice prompts[{s}:{e}] of {n_full} → "
              f"this shard has {len(rows)} rows", flush=True)
    n_total = len(rows)
    print(f"[inference] this_shard_total={n_total}  already_done={n_done}  "
          f"remaining={n_total - n_done}", flush=True)

    if n_done >= n_total:
        print("[inference] nothing to do.", flush=True)
        return

    with raw_path.open("a") as out_f:
        for i, row in enumerate(rows[n_done:], start=n_done):
            t0 = time.time()
            print(f"[inference] row {i}/{n_total-1}  idx={row['index']}  "
                  f"gold={row['gold']}", flush=True)
            out = process_row(codex_bin, row, model=args.model, binary=args.binary)
            out_f.write(json.dumps(out) + "\n")
            out_f.flush()
            elapsed = time.time() - t0
            if out.get("parsed"):
                if args.binary:
                    out_str = f"decision={out['parsed']['decision']}"
                else:
                    out_str = f"prob={out['parsed']['probability']}"
            else:
                out_str = "null"
            print(f"  -> {out_str}  ({elapsed:.1f}s)", flush=True)
            if args.delay > 0 and i < n_total - 1:
                time.sleep(args.delay)

    with raw_path.open() as f:
        final = sum(1 for _ in f)
    print(f"[inference] done. raw has {final}/{n_total} rows.", flush=True)


if __name__ == "__main__":
    main()
