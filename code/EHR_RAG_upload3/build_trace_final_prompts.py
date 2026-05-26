#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).parent))
from run_outcome_codex_proba_short import _clean_history_doc, TASK_LABELS  # noqa: E402


SYSTEM_PROMPT = "You are an experienced clinical outcome predictor. Return strict JSON only."


def compress_patient_doc(doc: str, max_chars: int = 400) -> str:
    out_parts = []
    demo = re.search(r"(?:Race: \S+).*?(?:Gender: \S)", doc, re.DOTALL)
    if demo:
        out_parts.append(demo.group(0).replace("\n", " ").strip())
    m = re.search(r"Diagnoses:\n((?:  - .+\n?){1,8})", doc)
    if m:
        items = [l.strip() for l in m.group(1).splitlines() if l.strip()][:5]
        if items:
            out_parts.append("Dx: " + "; ".join(s.lstrip("- ").strip() for s in items))
    m = re.search(r"Procedures:\n((?:  - .+\n?){1,5})", doc)
    if m:
        items = [l.strip() for l in m.group(1).splitlines() if l.strip()][:3]
        if items:
            out_parts.append("Proc: " + "; ".join(s.lstrip("- ").strip() for s in items))
    m = re.search(r"Medications:\n((?:  - .+\n?){1,10})", doc)
    if m:
        meds = []
        for line in m.group(1).splitlines()[:5]:
            mm = re.match(r"  - (.+)", line.rstrip())
            if mm:
                med = re.sub(r"^\d+\s*M?L?\s+", "", mm.group(1), flags=re.IGNORECASE)
                base = re.split(r"\s+\d", med, maxsplit=1)[0].strip().lower()
                if base:
                    meds.append(base)
        if meds:
            out_parts.append("Med: " + "; ".join(meds))
    m = re.search(r"Abnormal lab measurements:\n((?:  - .+\n?){1,8})", doc)
    if m:
        labs = []
        for line in m.group(1).splitlines()[:5]:
            mm = re.match(r"  - ([^:]+):", line.rstrip())
            if mm:
                labs.append(mm.group(1).strip())
        if labs:
            out_parts.append("Abn lab: " + "; ".join(labs))
    text = " | ".join(out_parts)
    return text[:max_chars]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(
        "/path/to/project/results_all/s1_ehrshot/batch_0_19"
    ))
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--evidence-jsonl", type=Path, required=True)
    p.add_argument("--out-prompts", type=Path, required=True)
    p.add_argument("--arm", required=True)
    p.add_argument("--query-history-chars", type=int, default=2200)
    p.add_argument("--candidate-history-chars", type=int, default=1200)
    return p.parse_args()


def meta(r: dict[str, Any]) -> dict[str, Any]:
    return r.get("metadata") or {}


def key_of_row(r: dict[str, Any]) -> tuple[int, int]:
    m = meta(r)
    return int(m["patient_id"]), int(m["encounter_id"])


def load_test_rows(test_path: Path) -> dict[tuple[int, int], dict[str, Any]]:
    out = {}
    with test_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out[key_of_row(r)] = r
    return out


def load_selected_train_rows(train_path: Path, needed_train_idx: set[int]) -> dict[int, dict[str, Any]]:
    out = {}
    filtered_idx = -1
    with train_path.open() as f:
        for line in f:
            if '"history_clmbr_embedding"' not in line:
                continue
            filtered_idx += 1
            if filtered_idx not in needed_train_idx:
                continue
            out[filtered_idx] = json.loads(line)
            if len(out) >= len(needed_train_idx):
                break
    return out


def short_list(items: list[Any], n: int = 5) -> str:
    vals = [str(x) for x in items[:n] if str(x)]
    return "; ".join(vals) if vals else "none identified"


def format_candidate(
    j: int,
    ev: dict[str, Any],
    train_row: dict[str, Any],
    *,
    neg: str,
    pos: str,
    max_history_chars: int,
) -> str:
    label = int(ev["known_outcome"])
    outcome = pos if label == 1 else neg
    pred_time = meta(train_row).get("prediction_time")
    clean_doc = _clean_history_doc(train_row.get("history_document", ""), pred_time)
    history = compress_patient_doc(clean_doc, max_chars=max_history_chars)
    lines = [
        f"--- EVIDENCE PATIENT {j} ({ev['evidence_role']}) ---",
        f"Known outcome: {label} ({outcome})",
        f"Candidate CLMBR+LR risk: {float(ev['candidate_lr_prob']):.3f}",
        f"Absolute risk difference from query: {float(ev['abs_delta_lr']):.4f}",
        "Trace evidence match to the query:",
        f"- Overall signed trace overlap: {float(ev['signed_trace_overlap']):.3f}",
        f"- Recent trace overlap: {float(ev['recent_trace_overlap']):.3f}",
        f"- Remote/chronic trace overlap: {float(ev['remote_trace_overlap']):.3f}",
        f"- Opposing trace overlap: {float(ev['opposing_trace_overlap']):.3f}",
        f"- Shared risk-increasing codes: {short_list(ev.get('matched_positive_codes', []))}",
        f"- Shared risk-decreasing codes: {short_list(ev.get('matched_negative_codes', []))}",
        f"- Shared recent codes: {short_list(ev.get('matched_recent_codes', []))}",
        "Candidate trace factors:",
        f"- Risk-increasing: {short_list(ev.get('candidate_top_risk_increasing', []), 4)}",
        f"- Risk-decreasing: {short_list(ev.get('candidate_top_risk_decreasing', []), 4)}",
        f"- Most recent trace factors: {short_list(ev.get('candidate_most_recent_trace', []), 4)}",
        "Compact clinical history support:",
        history,
    ]
    return "\n".join(lines)


def build_prompt(evidence: dict[str, Any], query_row: dict[str, Any],
                 train_by_idx: dict[int, dict[str, Any]], task: str,
                 arm: str, query_history_chars: int, cand_history_chars: int) -> str:
    neg, pos = TASK_LABELS[task]
    q_pred_time = meta(query_row).get("prediction_time")
    q_doc = _clean_history_doc(query_row.get("history_document", ""), q_pred_time)
    q_hist = q_doc[:query_history_chars]
    q_summary = evidence.get("query_trace_summary", {})
    ref_blocks = []
    for j, ev in enumerate(evidence["selected_evidence"], start=1):
        tr = train_by_idx.get(int(ev["train_index"]))
        if tr is None:
            continue
        ref_blocks.append(format_candidate(
            j, ev, tr, neg=neg, pos=pos, max_history_chars=cand_history_chars
        ))
    bar = "=" * 60
    parts = [
        bar,
        "# OVERALL TASK",
        bar,
        f"Clinical Outcome Prediction: {task}",
        "",
        "Label Definition:",
        f"- 0 = {neg}",
        f"- 1 = {pos}",
        "",
        bar,
        "# SAME-MODEL CLMBR+LR DECISION TRACE FOR THE PATIENT TO PREDICT",
        bar,
        f"CLMBR+LR predicted risk for this patient: {float(evidence['q_lr_prob']):.3f}",
        "The trace factors below come from the same CLMBR+LR decision maker: "
        "each event-level hidden-state update is projected onto the LR risk direction.",
        "Use trace factors as the primary evidence. Use clinical histories only to contextualize and verify them.",
        "",
        "Query risk-increasing trace factors:",
        "\n".join(f"- {x}" for x in q_summary.get("risk_increasing", [])[:8]) or "- none",
        "",
        "Query risk-decreasing trace factors:",
        "\n".join(f"- {x}" for x in q_summary.get("risk_decreasing", [])[:8]) or "- none",
        "",
        "Query most recent trace factors:",
        "\n".join(f"- {x}" for x in q_summary.get("most_recent", [])[:8]) or "- none",
        "",
        bar,
        "# REFERENCE: TRACE-SELECTED EVIDENCE PATIENTS",
        bar,
        f"Route: {arm}. These are not the patient to predict. They are selected from CLMBR+LR risk-near train patients using trace-evidence filtering.",
        "",
        "\n\n".join(ref_blocks),
        "",
        bar,
        "# THE PATIENT TO PREDICT",
        bar,
        q_hist,
        "",
        bar,
        "# YOUR TASK",
        bar,
        f"Estimate the probability that the patient has outcome 1 ({pos}).",
        "Use the CLMBR+LR risk score and the trace-selected evidence patients, but make your own calibrated probability judgment.",
        "Output ONLY valid JSON with one key: probability. Example: {\"probability\": 0.73}",
    ]
    return "\n".join(parts)


def main() -> None:
    args = parse_args()
    evidence_rows = [json.loads(l) for l in args.evidence_jsonl.open() if l.strip()]
    needed = {
        int(ev["train_index"])
        for r in evidence_rows
        for ev in r.get("selected_evidence", [])
    }
    test_rows = load_test_rows(args.root / args.task / "dataset_test.jsonl")
    train_rows = load_selected_train_rows(args.root / args.task / "dataset_train.jsonl", needed)
    args.out_prompts.parent.mkdir(parents=True, exist_ok=True)
    with args.out_prompts.open("w") as f:
        for out_i, evrow in enumerate(sorted(evidence_rows, key=lambda r: int(r["query_meta"]["query_index"]))):
            qm = evrow["query_meta"]
            qkey = (int(qm["patient_id"]), int(qm["encounter_id"]))
            qrow = test_rows[qkey]
            prompt = build_prompt(
                evrow, qrow, train_rows, args.task, args.arm,
                args.query_history_chars, args.candidate_history_chars,
            )
            rec = {
                "task": args.task,
                "split": "test",
                "index": int(qm["query_index"]),
                "patient_id": int(qm["patient_id"]),
                "encounter_id": int(qm["encounter_id"]),
                "gold": int(qm["gold"]),
                "arm": args.arm,
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": prompt,
            }
            f.write(json.dumps(rec) + "\n")
    print(f"[done] wrote {len(evidence_rows)} prompts to {args.out_prompts}")


if __name__ == "__main__":
    main()
