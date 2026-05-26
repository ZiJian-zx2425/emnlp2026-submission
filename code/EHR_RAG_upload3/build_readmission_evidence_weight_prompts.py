#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path("/path/to/project")


def meta(row: dict[str, Any]) -> dict[str, Any]:
    return row.get("metadata") or {}


def label(row: dict[str, Any], task: str) -> int:
    return int((row.get("labels") or {}).get(task, 0) or 0)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: float) -> float:
    p = min(max(float(p), 1e-7), 1 - 1e-7)
    return math.log(p / (1.0 - p))


def norm_rows(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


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


def build_prompt(
    *,
    arm: str,
    current: dict[str, Any],
    neighbors: list[dict[str, Any]],
    step1_json: dict[str, Any] | None,
    current_doc_chars: int,
    neighbor_doc_chars: int,
) -> str:
    parts = [
        "# Clinical Prediction Task",
        "You are estimating 30-day unplanned readmission risk at hospital discharge.",
        "",
        "Outcome 0: no unplanned hospital readmission within 30 days of discharge.",
        "Outcome 1: unplanned hospital readmission within 30 days of discharge.",
        "",
        "# Strong Hidden Baseline",
        (
            "A strong CLMBR-LR clinical baseline exists, but its numeric probability is hidden from you. "
            "You must output p_gpt, your own probability for outcome 1, and w, the weight that should be "
            "assigned to CLMBR-LR in the final formula: p_final = w * p_lr + (1 - w) * p_gpt."
        ),
        "Interpretation of w: w=1 means fully trust CLMBR-LR; w=0 means fully trust your p_gpt.",
        "",
        "# Target Patient Structured EHR Document",
        clip_doc(current.get("history_document", ""), current_doc_chars),
        "",
        "# Similar Patients",
        "These 5 prior patients were retrieved by CLMBR history-embedding cosine similarity.",
    ]
    for i, nb in enumerate(neighbors, start=1):
        parts += [
            "",
            f"## Similar Patient {i}",
            f"Cosine similarity: {nb['similarity']:.6f}",
            f"Known outcome: {nb['outcome']}",
            "Structured EHR document:",
            clip_doc(nb["row"].get("history_document", ""), neighbor_doc_chars),
        ]
    if arm == "B":
        parts += [
            "",
            "# Step 1 Grounded Evidence",
            (
                "The following two-sided evidence was previously extracted by comparing the target patient "
                "against the 5 similar patients. Treat it as supporting evidence for deciding p_gpt and w; "
                "do not recompute or compress it."
            ),
            json.dumps(step1_json, ensure_ascii=False, indent=2),
        ]
    parts += [
        "",
        "# Output",
        (
            "Return strict JSON only with this exact schema: "
            "{\"p_gpt\": <0-1>, \"w\": <0-1>, \"reason\": \"one concise sentence\"}"
        ),
        "Do not include any other text.",
    ]
    return "\n".join(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--dataset", type=Path, default=ROOT / "results_all/s1_ehrshot/batch_0_19/Readmission30d/dataset_all.jsonl")
    p.add_argument("--lr-cache", type=Path, default=ROOT / "paper/research/analyses/trace/readmission_clmbr_lr_cache/readmission_clmbr_lr_train_cache.npz")
    p.add_argument("--step1", type=Path, default=ROOT / "paper/research/analyses/readmission_cgd_twostep_500/results/step1_readmission_500.jsonl")
    p.add_argument("--out-root", type=Path, default=ROOT / "paper/research/analyses/readmission_evidence_weight_500")
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--current-doc-chars", type=int, default=5000)
    p.add_argument("--neighbor-doc-chars", type=int, default=2500)
    args = p.parse_args()

    rows = [json.loads(line) for line in args.dataset.open() if line.strip()]
    train = [r for r in rows if meta(r).get("split") == "train"]
    test = [r for r in rows if meta(r).get("split") == "test"][: args.n_test]
    step1_by_idx = {int(r["index"]): r for r in (json.loads(line) for line in args.step1.open() if line.strip())}

    cache = np.load(args.lr_cache, allow_pickle=True)
    coef = np.asarray(cache["coef"], dtype=np.float32)
    intercept = float(np.asarray(cache["intercept"]).reshape(-1)[0])

    train_emb = np.asarray([r["history_clmbr_embedding"] for r in train], dtype=np.float32)
    train_emb_norm = norm_rows(train_emb)

    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "prompts").mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "readmission_evidence_weight_500",
        "task": args.task,
        "n_test": len(test),
        "top_k": args.top_k,
        "formula": "p_final = w*p_lr + (1-w)*p_gpt",
        "arm_A": "target document + 5 similar patients with outcomes; no Step1 evidence; no p_lr numeric in prompt",
        "arm_B": "same as Arm A plus frozen Step1 two-sided grounded evidence; no p_lr numeric in prompt",
    }
    (args.out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    files = {
        "A": (args.out_root / "prompts/arm_A_prompts_test500.jsonl").open("w"),
        "B": (args.out_root / "prompts/arm_B_prompts_test500.jsonl").open("w"),
    }
    try:
        for qi, row in enumerate(test):
            qemb = np.asarray(row["history_clmbr_embedding"], dtype=np.float32)
            qnorm = qemb / (np.linalg.norm(qemb) + 1e-12)
            sims = train_emb_norm @ qnorm
            idx = np.argpartition(-sims, args.top_k)[: args.top_k]
            idx = idx[np.argsort(-sims[idx])]
            q_lr_logit = float(np.dot(coef, qemb) + intercept)
            q_lr_prob = float(sigmoid(q_lr_logit))
            neighbors = [
                {
                    "row": train[int(j)],
                    "train_index": int(j),
                    "similarity": float(sims[int(j)]),
                    "outcome": label(train[int(j)], args.task),
                }
                for j in idx
            ]
            md = meta(row)
            base = {
                "experiment": "readmission_evidence_weight_500",
                "task": args.task,
                "split": "test",
                "index": qi,
                "patient_id": md.get("patient_id"),
                "encounter_id": md.get("encounter_id"),
                "gold": label(row, args.task),
                "p_lr": q_lr_prob,
                "logit_lr": q_lr_logit,
                "neighbor_train_idx": [n["train_index"] for n in neighbors],
                "neighbor_similarity": [n["similarity"] for n in neighbors],
                "neighbor_outcome": [n["outcome"] for n in neighbors],
                "system_prompt": "Return strict JSON only.",
            }
            for arm in ["A", "B"]:
                rec = dict(base)
                rec["arm"] = arm
                rec["has_step1_evidence"] = arm == "B"
                rec["user_prompt"] = build_prompt(
                    arm=arm,
                    current=row,
                    neighbors=neighbors,
                    step1_json=step1_by_idx[qi]["step1_json"] if arm == "B" else None,
                    current_doc_chars=args.current_doc_chars,
                    neighbor_doc_chars=args.neighbor_doc_chars,
                )
                files[arm].write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        for f in files.values():
            f.close()
    print(f"[wrote] {args.out_root / 'prompts'}")


if __name__ == "__main__":
    main()
