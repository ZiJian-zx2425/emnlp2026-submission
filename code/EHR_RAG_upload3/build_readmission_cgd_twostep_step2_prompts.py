#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/project")

STEP2_INSTRUCTIONS = """You are given a TARGET patient, a fixed list of grounded evidence FOR and AGAINST 30-day readmission (already extracted by comparison to similar patients), and the outcome distribution of the similar patients.

Do NOT re-extract or revise the evidence. Treat the provided evidence list as fixed input. Your job is to JUDGE based on this evidence.

Output STRICT JSON only:
{
  "uncertainty_assessment": {
    "regime": "clearly_positive" | "clearly_negative" | "genuinely_uncertain",
    "reason": "<one sentence>"
  },
  "risk_judgment": {
    "readmission_likelihood": "very_low" | "low" | "moderate" | "high" | "very_high",
    "direction": "higher" | "lower" | "uncertain",
    "confidence": <0.0-1.0>,
    "uncertainty_score": <0.0-1.0>
  }
}
Base your judgment only on the provided evidence and the similar-patient outcome distribution. Do not introduce new clinical evidence not present in the provided lists.

You must always choose one readmission_likelihood category, even when regime is genuinely_uncertain. If genuinely uncertain, readmission_likelihood will often be moderate.

uncertainty_score is your uncertainty about your own readmission judgment based on the already analyzed two-sided evidence: 1 = completely unsure, 0 = very certain. It is NOT the probability of readmission."""


def meta(row: dict[str, Any]) -> dict[str, Any]:
    return row.get("metadata") or {}


def clean_doc(doc: str) -> str:
    text = str(doc)
    text = re.sub(r"Admission ID:\s*\S+\n?", "", text)
    text = re.sub(r"Patient ID:\s*\S+\n?", "", text)
    text = re.sub(r"Encounter ID:\s*\S+\n?", "", text)
    return text.strip()


def clip_doc(doc: str, max_chars: int) -> str:
    text = clean_doc(doc)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n[truncated]"


def label(row: dict[str, Any]) -> int:
    return int((row.get("labels") or {}).get("Readmission30d", 0) or 0)


def build_prompt(target_doc: str, step1_json: dict[str, Any], neighbor_outcome: list[int], max_doc_chars: int) -> str:
    n_pos = int(sum(neighbor_outcome))
    n_neg = int(len(neighbor_outcome) - n_pos)
    parts = [
        STEP2_INSTRUCTIONS,
        "",
        "# TARGET patient structured record",
        clip_doc(target_doc, max_doc_chars),
        "",
        "# Similar-patient outcome distribution",
        f"Among 5 similar patients: {n_pos} readmitted, {n_neg} not readmitted.",
        f"Individual similar-patient outcomes in order: {neighbor_outcome}",
        "",
        "# Frozen grounded evidence from STEP 1",
        json.dumps(step1_json, ensure_ascii=False, indent=2),
    ]
    return "\n".join(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=ROOT / "results_all/s1_ehrshot/batch_0_19/Readmission30d/dataset_all.jsonl")
    p.add_argument("--root", type=Path, default=ROOT / "paper/research/analyses/readmission_cgd_twostep_500")
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--max-doc-chars", type=int, default=5000)
    args = p.parse_args()

    rows = [json.loads(line) for line in args.dataset.open() if line.strip()]
    test = [r for r in rows if meta(r).get("split") == "test"][: args.n_test]
    step1_path = args.root / "results/step1_readmission_500.jsonl"
    step1_rows = [json.loads(line) for line in step1_path.open() if line.strip()]
    step1_by_idx = {int(r["index"]): r for r in step1_rows}
    out_path = args.root / "prompts/step2_prompts_test500.jsonl"
    out_path.parent.mkdir(parents=True, exist_ok=True)

    with out_path.open("w") as f:
        for idx, row in enumerate(test):
            s1 = step1_by_idx[idx]
            neighbor_outcome = [int(x) for x in s1["neighbor_outcome"]]
            md = meta(row)
            rec = {
                "experiment": "confidence_gate_deference_twostep",
                "step": "step2",
                "task": "Readmission30d",
                "split": "test",
                "index": idx,
                "patient_id": md.get("patient_id"),
                "encounter_id": md.get("encounter_id"),
                "gold": label(row),
                "p_lr": float(s1["p_lr"]),
                "logit_lr": float(s1["logit_lr"]),
                "e": float(s1["e"]),
                "neighbor_outcome": neighbor_outcome,
                "step1_json": s1["step1_json"],
                "system_prompt": "Return strict JSON only.",
                "user_prompt": build_prompt(row.get("history_document", ""), s1["step1_json"], neighbor_outcome, args.max_doc_chars),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    manifest = json.loads((args.root / "manifest.json").read_text())
    manifest["step2"] = {
        "prompts": str(out_path),
        "n": len(test),
        "important": "p_lr/logit_lr are stored in prompt records for later analysis only and are not included in the GPT user prompt.",
    }
    (args.root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(f"[wrote] {out_path}")


if __name__ == "__main__":
    main()
