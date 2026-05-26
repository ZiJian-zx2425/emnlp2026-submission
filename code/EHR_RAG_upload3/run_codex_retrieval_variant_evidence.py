#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


def find_codex_bin() -> str:
    candidates = sorted(
        Path("<LOCAL_HOME>/.vscode-server/extensions").glob("openai.chatgpt-*/bin/linux-x86_64/codex"),
        key=lambda p: str(p),
    )
    if candidates:
        return str(candidates[-1])
    found = shutil.which("codex")
    if found:
        return found
    fallback = "/path/to/workspace/aki_data_processing/codex_cli/bin/codex"
    if os.path.exists(fallback):
        return fallback
    raise RuntimeError("codex CLI not found")


def call_codex(codex_bin: str, prompt: str, model: str, timeout: int) -> str:
    cmd = [
        codex_bin,
        "exec",
        "--full-auto",
        "--skip-git-repo-check",
        "-C",
        "/path/to/project",
        "-m",
        model,
        "-",
    ]
    try:
        r = subprocess.run(cmd, input=prompt, capture_output=True, text=True, timeout=timeout)
        return r.stdout
    except subprocess.TimeoutExpired:
        return ""


def extract_response(stdout: str) -> str:
    m = re.search(r"\ncodex\n(.+?)\ntokens used\n", stdout, re.DOTALL)
    if m:
        return m.group(1).strip()
    parts = stdout.split("--------")
    return parts[-1].strip() if len(parts) > 1 else stdout.strip()


def json_objects(text: str) -> list[dict[str, Any]]:
    objs: list[dict[str, Any]] = []
    stack = 0
    start = None
    in_str = False
    escape = False
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if stack == 0:
                start = i
            stack += 1
        elif ch == "}":
            stack -= 1
            if stack == 0 and start is not None:
                try:
                    obj = json.loads(text[start : i + 1])
                    if isinstance(obj, dict):
                        objs.append(obj)
                except Exception:
                    pass
                start = None
    return objs


def parse_evidence(stdout: str) -> tuple[dict[str, Any] | None, str]:
    response = extract_response(stdout)
    for obj in reversed(json_objects(response)):
        if isinstance(obj, dict) and obj:
            return obj, response
    return None, response


def process_row(codex_bin: str, row: dict[str, Any], model: str, timeout: int, max_retries: int) -> dict[str, Any]:
    last_response = ""
    for attempt in range(max_retries + 1):
        stdout = call_codex(codex_bin, row["user_prompt"], model, timeout)
        parsed, response = parse_evidence(stdout)
        last_response = response
        if parsed is not None:
            return {
                "experiment": row["experiment"],
                "stage": row["stage"],
                "variant": row["variant"],
                "task": row["task"],
                "split": row["split"],
                "index": row["index"],
                "patient_id": row["patient_id"],
                "encounter_id": row["encounter_id"],
                "gold": row["gold"],
                "parsed": parsed,
                "raw_text": response[:12000],
            }
        if attempt < max_retries:
            time.sleep(3)
    return {
        "experiment": row["experiment"],
        "stage": row["stage"],
        "variant": row["variant"],
        "task": row["task"],
        "split": row["split"],
        "index": row["index"],
        "patient_id": row["patient_id"],
        "encounter_id": row["encounter_id"],
        "gold": row["gold"],
        "parsed": None,
        "raw_text": last_response[:12000],
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--model", default="gpt-5.5")
    p.add_argument("--start-idx", type=int, default=None)
    p.add_argument("--end-idx", type=int, default=None)
    p.add_argument("--delay", type=float, default=1.0)
    p.add_argument("--timeout", type=int, default=300)
    p.add_argument("--max-retries", type=int, default=2)
    args = p.parse_args()

    args.raw.parent.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.prompts.open() if line.strip()]
    n_full = len(rows)
    s = args.start_idx if args.start_idx is not None else 0
    e = args.end_idx if args.end_idx is not None else n_full
    rows = rows[max(0, s) : min(n_full, e)]
    done = sum(1 for line in args.raw.open() if line.strip()) if args.raw.exists() else 0
    codex_bin = find_codex_bin()
    print(f"[retrieval-evidence] codex={codex_bin} rows={len(rows)} done={done} raw={args.raw}", flush=True)
    if done >= len(rows):
        return
    with args.raw.open("a") as out:
        for i, row in enumerate(rows[done:], start=done):
            t0 = time.time()
            rec = process_row(codex_bin, row, args.model, args.timeout, args.max_retries)
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            out.flush()
            print(
                f"[retrieval-evidence] row={i}/{len(rows)-1} idx={row['index']} variant={row['variant']} ok={rec.get('parsed') is not None} elapsed={time.time()-t0:.1f}s",
                flush=True,
            )
            if args.delay > 0 and i < len(rows) - 1:
                time.sleep(args.delay)


if __name__ == "__main__":
    main()
