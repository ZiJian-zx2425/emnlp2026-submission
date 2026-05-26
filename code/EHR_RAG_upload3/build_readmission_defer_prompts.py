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
    current: dict[str, Any],
    q_lr_prob: float,
    q_lr_logit: float,
    neighbors: list[dict[str, Any]],
    current_doc_chars: int,
    neighbor_doc_chars: int,
) -> str:
    parts = [
        "# Clinical Prediction Task",
        "You are reviewing a patient at hospital discharge for 30-day unplanned readmission risk.",
        "",
        "Outcome 0: no unplanned hospital readmission within 30 days of discharge.",
        "Outcome 1: unplanned hospital readmission within 30 days of discharge.",
        "",
        "# Strong Baseline Model",
        "CLMBR+LR is a strong clinical representation baseline and is usually trustworthy.",
        f"CLMBR+LR probability for outcome 1: {q_lr_prob:.6f}",
        f"CLMBR+LR logit for outcome 1: {q_lr_logit:.6f}",
        (
            "Your role is not to replace this baseline. In most cases, defer to it. "
            "Only adjust the final probability when the current document and retrieved "
            "reference patients contain clear, concrete evidence that the baseline may "
            "be too high or too low."
        ),
        "",
        "# Current Patient Structured EHR Document",
        clip_doc(current.get("history_document", ""), current_doc_chars),
        "",
        "# Retrieved Reference Patients",
        (
            "These reference patients were retrieved by CLMBR history-embedding cosine similarity. "
            "Each reference includes embedding similarity, its own CLMBR+LR probability/logit, "
            "known outcome, and structured document."
        ),
    ]
    for i, nb in enumerate(neighbors, start=1):
        outcome_text = (
            "unplanned hospital readmission within 30 days"
            if nb["outcome"] == 1
            else "no unplanned hospital readmission within 30 days"
        )
        parts += [
            "",
            f"## Reference Patient {i}",
            f"Embedding cosine similarity: {nb['similarity']:.6f}",
            f"Neighbor CLMBR+LR probability for outcome 1: {nb['lr_prob']:.6f}",
            f"Neighbor CLMBR+LR logit for outcome 1: {nb['lr_logit']:.6f}",
            f"Known outcome: {nb['outcome']} ({outcome_text})",
            "Structured EHR document:",
            clip_doc(nb["row"].get("history_document", ""), neighbor_doc_chars),
        ]
    parts += [
        "",
        "# Your Task",
        (
            "Return a final probability for outcome 1 after reviewing the evidence. "
            "Also return evidence_strength, which controls how much your probability "
            "should be allowed to influence the strong CLMBR+LR baseline during post-processing."
        ),
        "",
        "Use evidence_strength exactly as follows:",
        "- none: no concrete evidence to move away from CLMBR+LR; essentially defer.",
        "- weak: minor evidence, small possible correction.",
        "- moderate: coherent evidence supporting a bounded correction.",
        "- strong: clear, specific evidence that CLMBR+LR likely underestimates or overestimates risk.",
        "",
        "Return ONLY valid JSON with this schema:",
        '{"probability":0.0,"evidence_strength":"none|weak|moderate|strong","rationale":"one concise sentence tied to concrete evidence"}',
    ]
    return "\n".join(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--dataset", type=Path, default=ROOT / "results_all/s1_ehrshot/batch_0_19/Readmission30d/dataset_all.jsonl")
    p.add_argument("--lr-cache", type=Path, default=ROOT / "paper/research/analyses/trace/readmission_clmbr_lr_cache/readmission_clmbr_lr_train_cache.npz")
    p.add_argument("--out-root", type=Path, default=ROOT / "paper/research/analyses/readmission_defer_500")
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--current-doc-chars", type=int, default=5000)
    p.add_argument("--neighbor-doc-chars", type=int, default=3000)
    args = p.parse_args()

    rows = [json.loads(line) for line in args.dataset.open() if line.strip()]
    train = [r for r in rows if meta(r).get("split") == "train"]
    test = [r for r in rows if meta(r).get("split") == "test"][: args.n_test]

    cache = np.load(args.lr_cache, allow_pickle=True)
    coef = np.asarray(cache["coef"], dtype=np.float32)
    intercept = float(np.asarray(cache["intercept"]).reshape(-1)[0])
    train_probs = np.asarray(cache["train_probs"], dtype=np.float32)
    train_logits = np.asarray([logit(float(x)) for x in train_probs], dtype=np.float32)

    train_emb = np.asarray([r["history_clmbr_embedding"] for r in train], dtype=np.float32)
    train_emb_norm = norm_rows(train_emb)

    args.out_root.mkdir(parents=True, exist_ok=True)
    prompt_path = args.out_root / "prompts/prompts_test500.jsonl"
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "readmission_defer",
        "task": args.task,
        "n_test": len(test),
        "top_k": args.top_k,
        "postprocess": "p_final=(1-w)*p_lr+w*p_gpt with w={none:0, weak:0.15, moderate:0.35, strong:0.6}",
    }
    (args.out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    with prompt_path.open("w") as f:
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
                    "lr_prob": float(train_probs[int(j)]),
                    "lr_logit": float(train_logits[int(j)]),
                    "outcome": label(train[int(j)], args.task),
                }
                for j in idx
            ]
            md = meta(row)
            rec = {
                "experiment": "readmission_defer",
                "task": args.task,
                "split": "test",
                "index": qi,
                "patient_id": md.get("patient_id"),
                "encounter_id": md.get("encounter_id"),
                "gold": label(row, args.task),
                "q_lr_prob": q_lr_prob,
                "q_lr_logit": q_lr_logit,
                "top_k": args.top_k,
                "neighbor_train_idx": [n["train_index"] for n in neighbors],
                "neighbor_similarity": [n["similarity"] for n in neighbors],
                "neighbor_lr_prob": [n["lr_prob"] for n in neighbors],
                "neighbor_outcome": [n["outcome"] for n in neighbors],
                "system_prompt": "You are an experienced clinical outcome predictor. Return strict JSON only.",
                "user_prompt": build_prompt(row, q_lr_prob, q_lr_logit, neighbors, args.current_doc_chars, args.neighbor_doc_chars),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[wrote] {prompt_path}")


if __name__ == "__main__":
    main()
