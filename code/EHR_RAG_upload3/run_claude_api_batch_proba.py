#!/usr/bin/env python3
"""
Batch clinical outcome prediction via direct HTTPS (OAuth Bearer token).
Reads prompts from a JSONL file, calls Claude API, appends one output line per row.
Supports resume: skips rows already present in raw_jsonl.
"""
import argparse
import json
import os
import re
import time
import traceback

import httpx


ANTHROPIC_API_URL = "https://api.anthropic.com/v1/messages"
ANTHROPIC_VERSION = "2023-06-01"


def load_credentials():
    """Return the OAuth access token from ~/.claude/.credentials.json."""
    cred_path = os.path.expanduser("~/.claude/.credentials.json")
    with open(cred_path) as f:
        d = json.load(f)
    return d["claudeAiOauth"]["accessToken"]


def parse_probability(text: str):
    """Extract probability float from model response."""
    patterns = [
        r'\{[^{}]*"probability"\s*:\s*([0-9]*\.?[0-9]+)[^{}]*\}',
        r'"probability"\s*:\s*([0-9]*\.?[0-9]+)',
    ]
    for pat in patterns:
        m = re.search(pat, text, re.DOTALL)
        if m:
            val = float(m.group(1))
            if 0.0 <= val <= 1.0:
                return val
    floats = re.findall(r'\b(0\.\d+|1\.0+|0|1)\b', text)
    if floats:
        val = float(floats[-1])
        if 0.0 <= val <= 1.0:
            return val
    return None


def split_reasoning_and_raw(text: str):
    """Return (reasoning_prose, full_raw_text)."""
    json_match = list(re.finditer(r'\{[^{}]*"probability"[^{}]*\}', text, re.DOTALL))
    if json_match:
        last_json = json_match[-1]
        reasoning = text[:last_json.start()].strip()
        if not reasoning:
            reasoning = text.strip()
    else:
        reasoning = text.strip()
    return reasoning, text.strip()


def call_claude_http(token: str, system_prompt: str, user_prompt: str,
                     model: str, timeout: float = 120.0) -> str:
    """Call Anthropic API with OAuth Bearer token via httpx. Returns response text."""
    headers = {
        "Authorization": f"Bearer {token}",
        "anthropic-version": ANTHROPIC_VERSION,
        "content-type": "application/json",
        "anthropic-beta": "oauth-2025-04-20",
    }
    payload: dict = {
        "model": model,
        "max_tokens": 1024,
        "messages": [{"role": "user", "content": user_prompt}],
    }
    if system_prompt:
        payload["system"] = system_prompt

    for attempt in range(5):
        try:
            resp = httpx.post(
                ANTHROPIC_API_URL,
                headers=headers,
                json=payload,
                timeout=timeout,
            )
            if resp.status_code == 429 or resp.status_code == 529:
                wait = 2 ** attempt * 15
                print(f"  [rate-limit {resp.status_code}] waiting {wait}s ...", flush=True)
                time.sleep(wait)
                continue
            resp.raise_for_status()
            return resp.json()["content"][0]["text"]
        except httpx.TimeoutException:
            wait = 2 ** attempt * 10
            print(f"  [timeout] waiting {wait}s ...", flush=True)
            time.sleep(wait)
        except httpx.HTTPStatusError as e:
            print(f"  [http-error] {e.response.status_code}: {e.response.text[:200]}", flush=True)
            if e.response.status_code in (400, 401, 403):
                raise
            wait = 2 ** attempt * 10
            time.sleep(wait)
    raise RuntimeError("Exhausted retries calling Claude API")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--prompts-jsonl", required=True)
    parser.add_argument("--raw-jsonl",     required=True)
    parser.add_argument("--start-idx",     type=int, default=0)
    parser.add_argument("--model",         default="claude-sonnet-4-6")
    args = parser.parse_args()

    prompts_path = args.prompts_jsonl
    raw_path     = args.raw_jsonl
    model        = args.model

    os.makedirs(os.path.dirname(os.path.abspath(raw_path)), exist_ok=True)

    with open(prompts_path) as f:
        prompts = [json.loads(line) for line in f]
    n_total = len(prompts)

    n_done = 0
    if os.path.exists(raw_path):
        with open(raw_path) as f:
            n_done = sum(1 for line in f if line.strip())
    start = max(args.start_idx, n_done)

    print(f"[batch] total={n_total}  already_done={n_done}  starting_at={start}", flush=True)
    if start >= n_total:
        print("[batch] nothing to do.", flush=True)
        return

    token = load_credentials()
    print(f"[batch] token loaded (first 20 chars): {token[:20]}...", flush=True)

    with open(raw_path, "a") as out_f:
        for i in range(start, n_total):
            row          = prompts[i]
            task         = row.get("task", "")
            split        = row.get("split", "")
            idx          = row.get("index", i)
            patient_id   = row.get("patient_id", "")
            encounter_id = row.get("encounter_id", "")
            gold         = row.get("gold", None)
            sys_prompt   = row.get("system_prompt", "")
            user_prompt  = row.get("user_prompt", "")

            t0 = time.time()
            try:
                raw_text_full = call_claude_http(token, sys_prompt, user_prompt, model)
                prob = parse_probability(raw_text_full)
                reasoning, raw_text = split_reasoning_and_raw(raw_text_full)

                if prob is None:
                    parsed = None
                    reasoning = reasoning or "Could not parse probability from model response."
                else:
                    parsed = {"probability": round(prob, 4)}

                out_row = {
                    "task":         task,
                    "split":        split,
                    "index":        idx,
                    "patient_id":   patient_id,
                    "encounter_id": encounter_id,
                    "gold":         gold,
                    "parsed":       parsed,
                    "reasoning":    reasoning,
                    "raw_text":     raw_text,
                }
            except Exception as e:
                tb = traceback.format_exc()
                out_row = {
                    "task":         task,
                    "split":        split,
                    "index":        i,
                    "patient_id":   patient_id,
                    "encounter_id": encounter_id,
                    "gold":         gold,
                    "parsed":       None,
                    "reasoning":    f"Exception: {e}",
                    "raw_text":     tb,
                }

            out_f.write(json.dumps(out_row, ensure_ascii=False) + "\n")
            out_f.flush()

            elapsed = time.time() - t0
            prob_str = f"{out_row['parsed']['probability']:.3f}" if out_row['parsed'] else "None"
            print(f"  [{i+1}/{n_total}] idx={idx} gold={gold} prob={prob_str}  ({elapsed:.1f}s)", flush=True)

            time.sleep(0.3)

    with open(raw_path) as f:
        n_final = sum(1 for line in f if line.strip())
    print(f"[batch] done. raw file now has {n_final} rows.", flush=True)


if __name__ == "__main__":
    main()
