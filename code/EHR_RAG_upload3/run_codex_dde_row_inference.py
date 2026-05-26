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
    conda_codex = "/path/to/workspace/aki_data_processing/codex_cli/bin/codex"
    if os.path.exists(conda_codex):
        return conda_codex
    found = shutil.which("codex")
    if found:
        return found
    raise RuntimeError("codex CLI not found")


def call_codex(codex_bin: str, user_prompt: str, model: str, timeout: int) -> str:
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
        r = subprocess.run(cmd, input=user_prompt, capture_output=True, text=True, timeout=timeout)
        return r.stdout
    except subprocess.TimeoutExpired:
        return ""


def extract_codex_response(stdout: str) -> str:
    m = re.search(r"\ncodex\n(.+?)\ntokens used\n", stdout, re.DOTALL)
    if m:
        return m.group(1).strip()
    parts = stdout.split("--------")
    return parts[-1].strip() if len(parts) > 1 else stdout.strip()


def parse_dde(stdout: str) -> dict[str, Any] | None:
    response = extract_codex_response(stdout)
    if not response:
        return None
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", response, re.S))):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        if not all(k in obj for k in ["support_higher", "support_lower", "insufficient"]):
            continue
        try:
            sh = float(obj["support_higher"])
            sl = float(obj["support_lower"])
            su = float(obj["insufficient"])
        except Exception:
            continue
        vals = [max(0.0, min(1.0, x)) for x in [sh, sl, su]]
        total = sum(vals)
        if total <= 0:
            vals = [0.0, 0.0, 1.0]
        else:
            vals = [x / total for x in vals]
        direction = str(obj.get("direction", "insufficient")).lower()
        if direction not in {"higher", "lower", "insufficient"}:
            direction = ["higher", "lower", "insufficient"][int(max(range(3), key=lambda i: vals[i]))]
        return {
            "direction": direction,
            "support_higher": round(vals[0], 6),
            "support_lower": round(vals[1], 6),
            "insufficient": round(vals[2], 6),
            "rationale": str(obj.get("rationale", ""))[:1000],
            "raw_response": response,
        }
    return None


def process_row(codex_bin: str, row: dict[str, Any], model: str, timeout: int, max_retries: int) -> dict[str, Any]:
    for attempt in range(max_retries + 1):
        stdout = call_codex(codex_bin, row["user_prompt"], model, timeout)
        parsed = parse_dde(stdout)
        if parsed is not None:
            return {
                "experiment": row.get("experiment", "readmission_dde"),
                "task": row["task"],
                "split": row["split"],
                "index": row["index"],
                "patient_id": row["patient_id"],
                "encounter_id": row["encounter_id"],
                "gold": row["gold"],
                "parsed": {k: parsed[k] for k in ["direction", "support_higher", "support_lower", "insufficient"]},
                "rationale": parsed["rationale"],
                "raw_text": parsed["raw_response"],
            }
        if attempt < max_retries:
            time.sleep(3)
    return {
        "experiment": row.get("experiment", "readmission_dde"),
        "task": row["task"],
        "split": row["split"],
        "index": row["index"],
        "patient_id": row["patient_id"],
        "encounter_id": row["encounter_id"],
        "gold": row["gold"],
        "parsed": None,
        "rationale": "Could not parse DDE JSON.",
        "raw_text": stdout[:2000] if "stdout" in locals() else "",
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--model", default="gpt-5.5")
    p.add_argument("--start-idx", type=int, default=None)
    p.add_argument("--end-idx", type=int, default=None)
    p.add_argument("--delay", type=float, default=1.0)
    p.add_argument("--timeout", type=int, default=240)
    p.add_argument("--max-retries", type=int, default=2)
    args = p.parse_args()

    args.raw.parent.mkdir(parents=True, exist_ok=True)
    codex_bin = find_codex_bin()
    print(f"[dde] codex={codex_bin} model={args.model}", flush=True)
    rows = [json.loads(line) for line in args.prompts.open() if line.strip()]
    n_full = len(rows)
    s = args.start_idx if args.start_idx is not None else 0
    e = args.end_idx if args.end_idx is not None else n_full
    s = max(0, min(s, n_full))
    e = max(s, min(e, n_full))
    rows = rows[s:e]
    n_done = 0
    if args.raw.exists():
        n_done = sum(1 for line in args.raw.open() if line.strip())
    print(f"[dde] slice={s}:{e} of {n_full} rows={len(rows)} already_done={n_done}", flush=True)
    if n_done >= len(rows):
        print("[dde] nothing to do", flush=True)
        return
    with args.raw.open("a") as out:
        for i, row in enumerate(rows[n_done:], start=n_done):
            t0 = time.time()
            rec = process_row(codex_bin, row, args.model, args.timeout, args.max_retries)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            parsed = rec.get("parsed")
            if parsed:
                msg = f"d={parsed['support_higher'] - parsed['support_lower']:.3f} u={parsed['insufficient']:.3f}"
            else:
                msg = "parse_failed"
            print(f"[dde] row={i}/{len(rows)-1} idx={row['index']} {msg} elapsed={time.time()-t0:.1f}s", flush=True)
            if args.delay > 0 and i < len(rows) - 1:
                time.sleep(args.delay)


if __name__ == "__main__":
    main()
