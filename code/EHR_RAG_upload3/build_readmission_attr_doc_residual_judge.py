#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/project")
BASE = ROOT / "results_all/s1_ehrshot/batch_0_19"
CAER_MOD = Path(__file__).with_name("build_caer_retrieval_evidence.py")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--run-dir", type=Path, default=BASE / "Readmission30d/outcome_codex_gpt55_D_residual_pool_repLR500_test100")
    p.add_argument("--query-attr", type=Path, default=ROOT / "paper/research/analyses/attribution/readmission_repLR500_top100/readmission_repLR500_query_attr.jsonl")
    p.add_argument("--candidate-attr-glob", default=str(ROOT / "paper/research/analyses/attribution/readmission_repLR500_top100/readmission_repLR500_candidate_attr_index*.jsonl"))
    p.add_argument("--dataset-root", type=Path, default=BASE)
    p.add_argument("--out-dir", type=Path, default=ROOT / "paper/research/analyses/readmission_attr_doc_residual_v1")
    p.add_argument("--num-shards", type=int, default=10)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--candidate-k", type=int, default=10)
    p.add_argument("--model", default="gpt-5.5")
    p.add_argument("--codex-bin", default=None)
    p.add_argument("--timeout", type=int, default=360)
    p.add_argument("--delay", type=float, default=0.2)
    p.add_argument("--max-doc-chars-query", type=int, default=1400)
    p.add_argument("--max-doc-chars-candidate", type=int, default=650)
    return p.parse_args()


def load_caer_mod():
    spec = importlib.util.spec_from_file_location("caer_mod", str(CAER_MOD))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def read_jsonl_many(pattern: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        rows.extend(read_jsonl(Path(path)))
    return rows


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
        r = subprocess.run(cmd, input=prompt, text=True, capture_output=True, timeout=timeout)
        return extract_response(r.stdout), r.stderr, int(r.returncode)
    except subprocess.TimeoutExpired:
        return "", "TIMEOUT", 124


def clip_doc(doc: str, n: int) -> str:
    doc = re.sub(r"\s+", " ", doc or "").strip()
    if len(doc) <= n:
        return doc
    return doc[:n].rsplit(" ", 1)[0] + " ..."


def brief_events(events: list[dict[str, Any]], n: int) -> str:
    lines = []
    for ev in events[:n]:
        display = str(ev.get("display") or ev.get("code") or ev.get("token") or "unknown")
        val = float(ev.get("trace_contribution", ev.get("contribution", 0.0)))
        t = str(ev.get("relative_time_text") or ev.get("time") or "time unavailable")
        lines.append(f"- {display}; time {t}; contribution {val:+.4f}")
    return "\n".join(lines) if lines else "- none"


def load_train_docs(path: Path, needed_train_idx: set[int]) -> dict[int, str]:
    out: dict[int, str] = {}
    filtered_idx = -1
    with path.open() as f:
        for line in f:
            if '"history_clmbr_embedding"' not in line:
                continue
            filtered_idx += 1
            if filtered_idx not in needed_train_idx:
                continue
            r = json.loads(line)
            out[filtered_idx] = r.get("history_document", "")
            if len(out) >= len(needed_train_idx):
                break
    return out


def parse_decision(text: str) -> dict[str, Any]:
    fallback = {
        "attr_only": {"direction": "no_change", "strength": 0.0, "confidence": 0.0, "support": 0.0, "rationale": "parse_fallback"},
        "doc_only": {"direction": "no_change", "strength": 0.0, "confidence": 0.0, "support": 0.0, "rationale": "parse_fallback"},
        "attr_doc_interaction": {"direction": "no_change", "strength": 0.0, "confidence": 0.0, "support": 0.0, "rationale": "parse_fallback"},
    }
    m = re.search(r"\{.*\}", text, re.DOTALL)
    if not m:
        return fallback
    try:
        obj = json.loads(m.group(0))
    except Exception:
        return fallback
    out: dict[str, Any] = {}
    for key in fallback:
        rec = obj.get(key) if isinstance(obj, dict) else None
        if not isinstance(rec, dict):
            out[key] = fallback[key]
            continue
        direction = str(rec.get("direction", "no_change")).lower()
        if direction not in {"increase", "decrease", "no_change"}:
            direction = "no_change"
        cleaned = {"direction": direction}
        for k in ["strength", "confidence", "support"]:
            try:
                cleaned[k] = max(0.0, min(1.0, float(rec.get(k, 0.0))))
            except (TypeError, ValueError):
                cleaned[k] = 0.0
        cleaned["rationale"] = str(rec.get("rationale", ""))[:700]
        out[key] = cleaned
    for k in ["positive_channel_strength", "negative_channel_strength", "history_relevance", "current_doc_alignment"]:
        try:
            out[k] = max(0.0, min(1.0, float(obj.get(k, 0.0))))
        except Exception:
            out[k] = 0.0
    return out


def build_prompt(q_doc: str, q_attr: dict[str, Any], candidates: list[dict[str, Any]], q_lr: float, vote: float) -> str:
    blocks = []
    for i, c in enumerate(candidates, start=1):
        attr = c["attr"]
        ev = c["evidence"]
        blocks.append(
            f"Candidate C{i:02d}\n"
            f"Known readmission outcome: {int(ev['known_outcome'])}\n"
            f"Candidate LR probability: {float(ev['candidate_lr_prob']):.4f}\n"
            f"Original selected rank/order: {i}\n"
            "Candidate current-admission document:\n"
            f"{c['doc']}\n\n"
            "Candidate risk-increasing attributors:\n"
            f"{brief_events(attr.get('top_pos_events', []), 4)}\n"
            "Candidate risk-decreasing/protective attributors:\n"
            f"{brief_events(attr.get('top_neg_events', []), 4)}\n"
            "Candidate most recent influential attributors:\n"
            f"{brief_events(attr.get('most_recent_top_events', []), 3)}\n"
        )
    return (
        "You are a clinical evidence judge for a 30-day readmission residual correction experiment.\n"
        "Do NOT freely predict from scratch. CLMBR+LR is the primary risk prior. Your job is only to decide whether attribution-guided case evidence justifies a small logit correction.\n\n"
        "Interpretation:\n"
        "- Attributors are the reasons behind the CLMBR+LR logit. They summarize longitudinal history plus current information.\n"
        "- Risk-increasing attributors push readmission risk upward; risk-decreasing attributors pull risk downward.\n"
        "- The current-admission document is detailed information from this admission. It should confirm, qualify, or reject whether attributor signals are active for this admission.\n"
        "- Historical attributors are useful only when they are clinically connected to the current document; otherwise treat them as noise.\n"
        "- Candidate outcomes are allowed as case-based evidence, but you must stay near the CLMBR+LR prior and decide only direction/strength of a bounded residual.\n\n"
        f"CLMBR+LR prior probability for query: {q_lr:.4f}\n"
        f"Outcome vote among selected evidence candidates: {vote:.4f}\n\n"
        "Query current-admission document:\n"
        f"{q_doc}\n\n"
        "Query risk-increasing attributors:\n"
        f"{brief_events(q_attr.get('top_pos_events', []), 6)}\n"
        "Query risk-decreasing/protective attributors:\n"
        f"{brief_events(q_attr.get('top_neg_events', []), 6)}\n"
        "Query most recent influential attributors:\n"
        f"{brief_events(q_attr.get('most_recent_top_events', []), 5)}\n\n"
        "Candidates:\n\n"
        + "\n---\n".join(blocks)
        + "\n\nReturn ONLY valid JSON with this schema:\n"
        "{\n"
        '  "positive_channel_strength": 0.0,\n'
        '  "negative_channel_strength": 0.0,\n'
        '  "history_relevance": 0.0,\n'
        '  "current_doc_alignment": 0.0,\n'
        '  "attr_only": {"direction": "increase|decrease|no_change", "strength": 0.0, "confidence": 0.0, "support": 0.0, "rationale": "short"},\n'
        '  "doc_only": {"direction": "increase|decrease|no_change", "strength": 0.0, "confidence": 0.0, "support": 0.0, "rationale": "short"},\n'
        '  "attr_doc_interaction": {"direction": "increase|decrease|no_change", "strength": 0.0, "confidence": 0.0, "support": 0.0, "rationale": "short"}\n'
        "}\n\n"
        "Scoring guidance: strength/confidence/support are 0 to 1. Use no_change when evidence conflicts or only repeats the LR prior without additional support. "
        "attr_only should use attribution patterns and candidate outcomes, doc_only should use current documents and outcomes, attr_doc_interaction should require the document to support the attributor-directed story.\n"
    )


def main() -> None:
    args = parse_args()
    caer = load_caer_mod()
    codex_bin = args.codex_bin or find_codex_bin()
    rows = sorted(read_jsonl(args.run_dir / "rerank_decisions.jsonl"), key=lambda r: int(r["query_meta"].get("i", r["query_meta"].get("query_index", 0))))
    shard_rows = rows[args.shard_index * len(rows) // args.num_shards:(args.shard_index + 1) * len(rows) // args.num_shards]

    q_attrs = read_jsonl(args.query_attr)
    q_by_key = {(int(r["patient_id"]), int(r["encounter_id"])): r for r in q_attrs}
    c_attrs = read_jsonl_many(args.candidate_attr_glob)
    c_by_train = {int(r["train_index"]): r for r in c_attrs}

    need_q = {(int(r["query_meta"]["patient_id"]), int(r["query_meta"]["encounter_id"])) for r in shard_rows}
    need_train: set[int] = set()
    for r in shard_rows:
        for idx in r.get("selected_train_idx", [])[: args.candidate_k]:
            need_train.add(int(idx))
    test_docs = caer.load_test_docs(args.dataset_root / "Readmission30d/dataset_test.jsonl", need_q)
    train_docs = load_train_docs(args.dataset_root / "Readmission30d/dataset_train.jsonl", need_train)

    raw_dir = args.out_dir / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    out_path = raw_dir / f"attr_doc_residual_judge.shard_{args.shard_index}of{args.num_shards}.jsonl"
    done: set[int] = set()
    if out_path.exists():
        for line in out_path.read_text().splitlines():
            if line.strip():
                done.add(int(json.loads(line)["query_index"]))

    with out_path.open("a") as out:
        for r in shard_rows:
            qm = r["query_meta"]
            qidx = int(qm.get("i", qm.get("query_index", 0)))
            if qidx in done:
                continue
            qkey = (int(qm["patient_id"]), int(qm["encounter_id"]))
            q_attr = q_by_key.get(qkey)
            if q_attr is None:
                print(f"[skip] query={qidx} missing query attr", flush=True)
                continue
            cand_objs = []
            for idx, outcome, lr_prob in zip(r.get("selected_train_idx", []), r.get("selected_known_outcomes", []), r.get("selected_lr_probs", [])):
                train_idx = int(idx)
                c_attr = c_by_train.get(train_idx)
                if c_attr is None:
                    continue
                cand_objs.append({
                    "evidence": {"known_outcome": int(outcome), "candidate_lr_prob": float(lr_prob)},
                    "attr": c_attr,
                    "doc": clip_doc(train_docs.get(train_idx, ""), args.max_doc_chars_candidate),
                })
                if len(cand_objs) >= args.candidate_k:
                    break
            if len(cand_objs) < 5:
                print(f"[skip] query={qidx} candidates={len(cand_objs)}", flush=True)
                continue
            vote = sum(int(c["evidence"]["known_outcome"]) for c in cand_objs) / len(cand_objs)
            prompt = build_prompt(
                clip_doc(test_docs.get(qkey, ""), args.max_doc_chars_query),
                q_attr,
                cand_objs,
                float(r["q_lr_prob"]),
                vote,
            )
            text, stderr, rc = call_codex(codex_bin, prompt, args.model, args.timeout)
            decision = parse_decision(text)
            out.write(json.dumps({
                "query_index": qidx,
                "patient_id": int(qm["patient_id"]),
                "encounter_id": int(qm["encounter_id"]),
                "gold": int(qm["gold"]),
                "q_lr_prob": float(r["q_lr_prob"]),
                "vote": float(vote),
                "n_candidates": len(cand_objs),
                "selected_train_idx": [int(x) for x in r.get("selected_train_idx", [])[:len(cand_objs)]],
                "selected_known_outcomes": [int(x["evidence"]["known_outcome"]) for x in cand_objs],
                "returncode": rc,
                "decision": decision,
                "response": text,
                "stderr_tail": stderr[-1000:],
            }) + "\n")
            out.flush()
            print(f"[attr_doc] query={qidx} rc={rc}", flush=True)
            if args.delay > 0:
                time.sleep(args.delay)


if __name__ == "__main__":
    main()
