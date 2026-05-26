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


def call_codex(codex_bin: str, user_prompt: str, model: str, timeout: int) -> dict[str, Any]:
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
        return {
            "stdout": r.stdout,
            "stderr": r.stderr,
            "returncode": r.returncode,
            "timeout": False,
            "cmd": cmd,
        }
    except subprocess.TimeoutExpired:
        return {
            "stdout": "",
            "stderr": f"TimeoutExpired after {timeout}s",
            "returncode": None,
            "timeout": True,
            "cmd": cmd,
        }


def extract_codex_response(stdout: str) -> str:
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


def parse_output(stdout: str) -> dict[str, Any] | None:
    response = extract_codex_response(stdout)
    if not response:
        return None
    for obj in reversed(json_objects(response)):
        if "p_gpt" not in obj or "w" not in obj:
            continue
        try:
            p_gpt = float(obj["p_gpt"])
            w = float(obj["w"])
        except Exception:
            continue
        return {
            "p_gpt": round(max(0.0, min(1.0, p_gpt)), 6),
            "w": round(max(0.0, min(1.0, w)), 6),
            "reason": str(obj.get("reason", ""))[:1200],
            "raw_response": response,
        }
    return None


def process_row(codex_bin: str, row: dict[str, Any], model: str, timeout: int, max_retries: int) -> dict[str, Any]:
    result: dict[str, Any] = {"stdout": "", "stderr": "", "returncode": None, "timeout": False, "cmd": []}
    for attempt in range(max_retries + 1):
        result = call_codex(codex_bin, row["user_prompt"], model, timeout)
        stdout = str(result.get("stdout") or "")
        parsed = parse_output(stdout)
        if parsed is not None:
            return {
                "experiment": row["experiment"],
                "arm": row["arm"],
                "task": row["task"],
                "split": row["split"],
                "index": row["index"],
                "patient_id": row["patient_id"],
                "encounter_id": row["encounter_id"],
                "gold": row["gold"],
                "parsed": {
                    "p_gpt": parsed["p_gpt"],
                    "w": parsed["w"],
                    "reason": parsed["reason"],
                },
                "raw_text": parsed["raw_response"],
                "codex_returncode": result.get("returncode"),
                "codex_stderr": str(result.get("stderr") or "")[:2000],
                "codex_timeout": bool(result.get("timeout")),
            }
        if attempt < max_retries:
            time.sleep(3)
    return {
        "experiment": row["experiment"],
        "arm": row["arm"],
        "task": row["task"],
        "split": row["split"],
        "index": row["index"],
        "patient_id": row["patient_id"],
        "encounter_id": row["encounter_id"],
        "gold": row["gold"],
        "parsed": None,
        "raw_text": str(result.get("stdout") or "")[:4000],
        "codex_returncode": result.get("returncode"),
        "codex_stderr": str(result.get("stderr") or "")[:4000],
        "codex_timeout": bool(result.get("timeout")),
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

    if not args.raw.parent.exists():
        args.raw.parent.mkdir(parents=True, exist_ok=True)
    codex_bin = find_codex_bin()
    rows = [json.loads(line) for line in args.prompts.open() if line.strip()]
    n_full = len(rows)
    s = args.start_idx if args.start_idx is not None else 0
    e = args.end_idx if args.end_idx is not None else n_full
    s = max(0, min(s, n_full))
    e = max(s, min(e, n_full))
    rows = rows[s:e]
    done = sum(1 for line in args.raw.open() if line.strip()) if args.raw.exists() else 0
    print(f"[evidence-weight] codex={codex_bin} model={args.model} slice={s}:{e} rows={len(rows)} done={done}", flush=True)
    if done >= len(rows):
        return
    with args.raw.open("a") as out:
        for i, row in enumerate(rows[done:], start=done):
            t0 = time.time()
            rec = process_row(codex_bin, row, args.model, args.timeout, args.max_retries)
            out.write(json.dumps(rec) + "\n")
            out.flush()
            parsed = rec.get("parsed")
            if parsed:
                msg = f"p_gpt={parsed['p_gpt']:.3f} w={parsed['w']:.3f}"
            else:
                msg = "parse_failed"
            print(f"[evidence-weight] row={i}/{len(rows)-1} idx={row['index']} arm={row['arm']} {msg} elapsed={time.time()-t0:.1f}s", flush=True)
            if args.delay > 0 and i < len(rows) - 1:
                time.sleep(args.delay)


if __name__ == "__main__":
    main()
