#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import os
import re
import shutil
import subprocess
import time
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/project")
PROMPT_PATH = ROOT / "results_all/s1_ehrshot/batch_0_19/Readmission30d/outcome_codex_gpt55_D_trace_A_top10_repLR500/prompts/prompts_test500.jsonl"
OUT_ROOT = ROOT / "paper/research/analyses/readmission_doc_verifier_v2"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, default=OUT_ROOT)
    p.add_argument("--prompt-path", type=Path, default=PROMPT_PATH)
    p.add_argument("--num-shards", type=int, default=10)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--model", default="gpt-5.5")
    p.add_argument("--codex-bin", default=None)
    p.add_argument("--timeout", type=int, default=360)
    p.add_argument("--delay", type=float, default=0.2)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def find_codex_bin() -> str:
    if os.environ.get("CODEX_BIN") and Path(os.environ["CODEX_BIN"]).exists():
        return os.environ["CODEX_BIN"]
    matches = sorted(glob.glob("<LOCAL_HOME>/.vscode-server/extensions/openai.chatgpt-*/bin/linux-x86_64/codex"))
    if matches:
        return matches[-1]
    found = shutil.which("codex")
    if found:
        return found
    raise RuntimeError("codex CLI not found")


def extract_response(stdout: str) -> str:
    m = re.search(r"\ncodex\n(.+?)\ntokens used\n", stdout, re.DOTALL)
    if m:
        return m.group(1).strip()
    parts = stdout.split("--------")
    if len(parts) > 1:
        return parts[-1].strip()
    return stdout.strip()


def call_codex(codex_bin: str, prompt: str, model: str, timeout: int) -> tuple[str, str, int]:
    cmd = [codex_bin, "exec", "--full-auto", "--skip-git-repo-check", "-C", str(ROOT), "-m", model, "-"]
    try:
        r = subprocess.run(cmd, input=prompt, text=True, capture_output=True, timeout=timeout)
        return extract_response(r.stdout), r.stderr, int(r.returncode)
    except subprocess.TimeoutExpired:
        return "", "TIMEOUT", 124


def parse_lr(prompt: str) -> float:
    m = re.search(r"CLMBR\+LR predicted risk for this patient:\s*([0-9.]+)", prompt)
    return float(m.group(1)) if m else 0.5


def parse_vote(prompt: str) -> float:
    vals = [int(x) for x in re.findall(r"Known outcome:\s*([01])", prompt)]
    return sum(vals) / len(vals) if vals else 0.5


def verifier_prompt(original: str) -> str:
    head = original.split("============================================================\n# YOUR TASK", 1)[0]
    return (
        head
        + "============================================================\n"
        "# YOUR TASK: DOCUMENT VERIFIER FOR ATTRIBUTION-GUIDED RESIDUAL CORRECTION\n"
        "============================================================\n"
        "Do NOT predict probability. CLMBR+LR is the risk prior. The trace attributors explain why that prior is high or low.\n"
        "Your task is to verify whether the query's attributor-directed risk/protective signals are active in the current admission document, and whether outcome-1 or outcome-0 evidence patients support those activated signals.\n\n"
        "Step 1: For the query, identify up to 5 active risk-increasing attribution signals and up to 5 active risk-decreasing/protective attribution signals.\n"
        "For each signal assign document_status:\n"
        "- active_current: explicitly supported by current admission details.\n"
        "- chronic_relevant: historical/chronic but clinically relevant to this admission.\n"
        "- not_supported: not visible in the current document.\n"
        "- contradicted: current document undermines it.\n\n"
        "Step 2: Separately score positive and negative evidence channels.\n"
        "- positive_channel_strength: outcome-1 evidence patients support activated risk-increasing query signals.\n"
        "- negative_channel_strength: outcome-0 evidence patients support activated protective/lower-risk query signals.\n"
        "- contradiction_strength: evidence points in the opposite direction or document contradicts attributors.\n\n"
        "Step 3: Decide a bounded residual direction relative to CLMBR+LR.\n"
        "Use increase only if positive activated evidence clearly dominates. Use decrease only if negative/protective activated evidence clearly dominates. Use no_change if mixed or weak.\n\n"
        "Return ONLY valid JSON:\n"
        "{\n"
        '  "query_active_risk_factors": [{"factor": "short", "sign": "risk_increasing|risk_decreasing", "document_status": "active_current|chronic_relevant|not_supported|contradicted", "confidence": 0.0}],\n'
        '  "positive_channel_strength": 0.0,\n'
        '  "negative_channel_strength": 0.0,\n'
        '  "contradiction_strength": 0.0,\n'
        '  "document_activation_score": 0.0,\n'
        '  "net_evidence_direction": "increase|decrease|no_change",\n'
        '  "net_evidence_strength": 0.0,\n'
        '  "confidence": 0.0,\n'
        '  "rationale": "short"\n'
        "}\n"
    )


def parse_response(text: str) -> dict[str, Any]:
    fallback = {
        "query_active_risk_factors": [],
        "positive_channel_strength": 0.0,
        "negative_channel_strength": 0.0,
        "contradiction_strength": 0.0,
        "document_activation_score": 0.0,
        "net_evidence_direction": "no_change",
        "net_evidence_strength": 0.0,
        "confidence": 0.0,
        "rationale": "parse_fallback",
    }
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return fallback
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return fallback
    out = dict(fallback)
    if isinstance(obj.get("query_active_risk_factors"), list):
        out["query_active_risk_factors"] = obj["query_active_risk_factors"][:10]
    for k in ["positive_channel_strength", "negative_channel_strength", "contradiction_strength", "document_activation_score", "net_evidence_strength", "confidence"]:
        try:
            out[k] = max(0.0, min(1.0, float(obj.get(k, 0.0))))
        except Exception:
            out[k] = 0.0
    d = str(obj.get("net_evidence_direction", "no_change")).lower()
    out["net_evidence_direction"] = d if d in {"increase", "decrease", "no_change"} else "no_change"
    out["rationale"] = str(obj.get("rationale", ""))[:900]
    return out


def main() -> None:
    args = parse_args()
    codex_bin = args.codex_bin or find_codex_bin()
    rows = sorted(read_jsonl(args.prompt_path), key=lambda r: int(r["index"]))
    shard = rows[args.shard_index * len(rows) // args.num_shards:(args.shard_index + 1) * len(rows) // args.num_shards]
    raw_dir = args.out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / f"doc_verifier_v2.shard_{args.shard_index}of{args.num_shards}.jsonl"
    done = set()
    if out_path.exists():
        done = {int(json.loads(l)["query_index"]) for l in out_path.open() if l.strip()}
    with out_path.open("a") as out:
        for r in shard:
            qidx = int(r["index"])
            if qidx in done:
                continue
            text, stderr, rc = call_codex(codex_bin, verifier_prompt(r["user_prompt"]), args.model, args.timeout)
            out.write(json.dumps({
                "query_index": qidx,
                "patient_id": int(r["patient_id"]),
                "encounter_id": int(r["encounter_id"]),
                "gold": int(r["gold"]),
                "q_lr_prob": parse_lr(r["user_prompt"]),
                "vote": parse_vote(r["user_prompt"]),
                "decision": parse_response(text),
                "returncode": rc,
                "response": text,
                "stderr_tail": stderr[-1000:],
            }) + "\n")
            out.flush()
            print(f"[doc_verifier_v2] query={qidx} rc={rc}", flush=True)
            if args.delay > 0:
                time.sleep(args.delay)


if __name__ == "__main__":
    main()
