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


ROOT = Path("/path/to/project")


def find_codex_bin() -> str:
    candidates = sorted(
        Path("<LOCAL_HOME>/.vscode-server/extensions").glob(
            "openai.chatgpt-*/bin/linux-x86_64/codex"
        ),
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


def extract_codex_response(stdout: str) -> str:
    m = re.search(r"\ncodex\n(.+?)\ntokens used\n", stdout, re.DOTALL)
    if m:
        return m.group(1).strip()
    parts = stdout.split("--------")
    if len(parts) > 1:
        return parts[-1].strip()
    return stdout.strip()


def call_codex(codex_bin: str, prompt: str, model: str, timeout: int) -> dict[str, Any]:
    cmd = [
        codex_bin,
        "exec",
        "--full-auto",
        "--skip-git-repo-check",
        "-C",
        str(ROOT),
        "-m",
        model,
        "-",
    ]
    try:
        result = subprocess.run(
            cmd,
            input=prompt,
            capture_output=True,
            text=True,
            timeout=timeout,
        )
        return {
            "stdout": result.stdout,
            "stderr": result.stderr,
            "returncode": result.returncode,
            "timeout": False,
        }
    except subprocess.TimeoutExpired as exc:
        return {
            "stdout": exc.stdout or "",
            "stderr": exc.stderr or "",
            "returncode": None,
            "timeout": True,
        }


def parse_json_response(stdout: str, variant: str) -> dict[str, Any] | None:
    response = extract_codex_response(stdout)
    if not response:
        return None
    json_candidates = re.findall(r"\{[^{}]+\}", response, flags=re.DOTALL)
    for candidate in reversed(json_candidates):
        try:
            obj = json.loads(candidate)
        except json.JSONDecodeError:
            continue
        if "p_gpt" not in obj:
            continue
        try:
            p_gpt = max(0.0, min(1.0, float(obj["p_gpt"])))
        except Exception:
            continue
        parsed: dict[str, Any] = {"p_gpt": round(p_gpt, 6)}
        if variant == "A":
            if "decision" not in obj or "certainty" not in obj:
                continue
            try:
                decision = int(obj["decision"])
                certainty = max(0.0, min(1.0, float(obj["certainty"])))
            except Exception:
                continue
            if decision not in (0, 1):
                continue
            parsed["decision"] = decision
            parsed["certainty"] = round(certainty, 6)
        if variant == "B":
            if "w" not in obj:
                continue
            try:
                w = max(0.0, min(1.0, float(obj["w"])))
            except Exception:
                continue
            parsed["w"] = round(w, 6)
        return {"parsed": parsed, "response": response}
    return None


def process_row(
    codex_bin: str,
    row: dict[str, Any],
    variant: str,
    model: str,
    timeout: int,
    max_retries: int,
) -> dict[str, Any]:
    for attempt in range(max_retries + 1):
        result = call_codex(codex_bin, row["user_prompt"], model, timeout)
        parsed = parse_json_response(result["stdout"], variant)
        if parsed is not None:
            return {
                **{k: row.get(k) for k in ["case_number", "source_test_index", "patient_id", "hadm_id", "gold", "p_lr", "clmbr_lr_logit"]},
                "variant": variant,
                "parse_ok": True,
                "parsed": parsed["parsed"],
                "raw_response": parsed["response"],
                "codex_returncode": result.get("returncode"),
                "codex_stderr": str(result.get("stderr") or "")[:2000],
                "codex_timeout": bool(result.get("timeout")),
                "attempt": attempt + 1,
            }
        if attempt < max_retries:
            print(f"[retry] case={row.get('case_number')} variant={variant} attempt={attempt + 1}", flush=True)
            time.sleep(3)
    return {
        **{k: row.get(k) for k in ["case_number", "source_test_index", "patient_id", "hadm_id", "gold", "p_lr", "clmbr_lr_logit"]},
        "variant": variant,
        "parse_ok": False,
        "parsed": None,
        "raw_response": extract_codex_response(result.get("stdout") or ""),
        "codex_returncode": result.get("returncode"),
        "codex_stderr": str(result.get("stderr") or "")[:4000],
        "codex_timeout": bool(result.get("timeout")),
        "attempt": max_retries + 1,
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--prompts", type=Path, required=True)
    p.add_argument("--raw", type=Path, required=True)
    p.add_argument("--variant", choices=["A", "B"], required=True)
    p.add_argument("--model", default="gpt-5.5")
    p.add_argument("--start-idx", type=int, default=0)
    p.add_argument("--end-idx", type=int, default=None)
    p.add_argument("--timeout", type=int, default=360)
    p.add_argument("--max-retries", type=int, default=2)
    p.add_argument("--delay", type=float, default=1.0)
    args = p.parse_args()

    with args.prompts.open(encoding="utf-8") as f:
        rows = [json.loads(line) for line in f if line.strip()]
    end = len(rows) if args.end_idx is None else min(args.end_idx, len(rows))
    start = max(0, min(args.start_idx, end))
    rows = rows[start:end]

    args.raw.parent.mkdir(parents=True, exist_ok=True)
    done = 0
    if args.raw.exists():
        with args.raw.open() as f:
            done = sum(1 for _ in f)
    rows = rows[done:]

    codex_bin = find_codex_bin()
    print(
        f"[afterconv] variant={args.variant} model={args.model} "
        f"slice={start}:{end} remaining={len(rows)} raw={args.raw}",
        flush=True,
    )
    print(f"[afterconv] codex={codex_bin}", flush=True)

    with args.raw.open("a", encoding="utf-8") as out:
        for i, row in enumerate(rows, start=done + 1):
            rec = process_row(
                codex_bin=codex_bin,
                row=row,
                variant=args.variant,
                model=args.model,
                timeout=args.timeout,
                max_retries=args.max_retries,
            )
            out.write(json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n")
            out.flush()
            parsed = rec.get("parsed") or {}
            print(
                f"[afterconv] {args.variant} row={i}/{done + len(rows)} "
                f"case={row.get('case_number')} ok={rec['parse_ok']} parsed={parsed}",
                flush=True,
            )
            if args.delay:
                time.sleep(args.delay)


if __name__ == "__main__":
    main()
