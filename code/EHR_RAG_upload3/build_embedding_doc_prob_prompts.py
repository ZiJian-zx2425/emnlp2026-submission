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
TASK_DEF = {
    "Readmission30d": {
        "role": "You are an experienced hospitalist reviewing a patient at discharge.",
        "neg": "no unplanned hospital readmission within 30 days",
        "pos": "unplanned hospital readmission within 30 days of discharge",
        "context": (
            "Relevant evidence includes recent admissions, unresolved acute issues, "
            "comorbidity burden, abnormal discharge labs, frailty, polypharmacy, "
            "substance use, and social or post-acute care barriers."
        ),
    }
}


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
    task: str,
    mode: str,
    current: dict[str, Any],
    q_lr_prob: float,
    q_lr_logit: float,
    neighbors: list[dict[str, Any]],
    current_doc_chars: int,
    neighbor_doc_chars: int,
) -> str:
    td = TASK_DEF[task]
    parts = [
        "# Clinical Prediction Task",
        td["role"],
        "",
        f"Outcome 0: {td['neg']}",
        f"Outcome 1: {td['pos']}",
        "",
        "# Clinical Context",
        td["context"],
        "",
    ]
    if mode == "doc_lr_anchor_prob":
        parts += [
            "# CLMBR+LR Prior For The Current Patient",
            f"CLMBR+LR probability for outcome 1: {q_lr_prob:.6f}",
            f"CLMBR+LR logit for outcome 1: {q_lr_logit:.6f}",
            (
                "Treat this as the strongest numerical prior. Use the document and "
                "embedding-neighbor evidence to make a calibrated correction only when "
                "the clinical evidence clearly supports it."
            ),
            "",
        ]
    parts += [
        "# Current Patient Document",
        clip_doc(current.get("history_document", ""), current_doc_chars),
        "",
        "# Reference Patients Retrieved By CLMBR History Embedding Similarity",
        (
            "These are nearest neighbors in CLMBR history-embedding space, not selected "
            "by outcome. Each reference includes embedding similarity, its own CLMBR+LR "
            "probability/logit, known outcome, and document."
        ),
    ]
    for i, nb in enumerate(neighbors, start=1):
        outcome_text = td["pos"] if nb["outcome"] == 1 else td["neg"]
        parts += [
            "",
            f"## Neighbor {i}",
            f"Embedding cosine similarity: {nb['similarity']:.6f}",
            f"Neighbor CLMBR+LR probability for outcome 1: {nb['lr_prob']:.6f}",
            f"Neighbor CLMBR+LR logit for outcome 1: {nb['lr_logit']:.6f}",
            f"Known outcome: {nb['outcome']} ({outcome_text})",
            "Neighbor document:",
            clip_doc(nb["row"].get("history_document", ""), neighbor_doc_chars),
        ]
    if mode == "doc_evidence_prob":
        instruction = (
            "Estimate the current patient's probability of outcome 1 using the current "
            "document and the retrieved reference patients. Use the reference outcomes "
            "as empirical evidence, but do not simply average them; weigh clinical "
            "document similarity, embedding similarity, and each neighbor's CLMBR+LR "
            "risk."
        )
    elif mode == "doc_lr_anchor_prob":
        instruction = (
            "Start from the current patient's CLMBR+LR prior. Decide whether the current "
            "document and retrieved reference patients justify increasing, decreasing, "
            "or maintaining that prior. The final probability should stay close to the "
            "CLMBR+LR prior unless the evidence is clinically coherent and strong."
        )
    else:
        raise ValueError(mode)
    parts += [
        "",
        "# Your Task",
        instruction,
        "Return ONLY valid JSON with this schema:",
        '{"probability": 0.0, "rationale": "one concise sentence"}',
    ]
    return "\n".join(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--dataset", type=Path, default=ROOT / "results_all/s1_ehrshot/batch_0_19/Readmission30d/dataset_all.jsonl")
    p.add_argument("--lr-cache", type=Path, default=ROOT / "paper/research/analyses/trace/readmission_clmbr_lr_cache/readmission_clmbr_lr_train_cache.npz")
    p.add_argument("--out-root", type=Path, default=ROOT / "paper/research/analyses/readmission_embedding_doc_prob_500")
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--current-doc-chars", type=int, default=5000)
    p.add_argument("--neighbor-doc-chars", type=int, default=3000)
    p.add_argument("--modes", nargs="+", default=["doc_evidence_prob", "doc_lr_anchor_prob"])
    args = p.parse_args()

    rows = [json.loads(line) for line in args.dataset.open() if line.strip()]
    train = [r for r in rows if meta(r).get("split") == "train"]
    test = [r for r in rows if meta(r).get("split") == "test"][: args.n_test]

    cache = np.load(args.lr_cache, allow_pickle=True)
    coef = np.asarray(cache["coef"], dtype=np.float32)
    intercept = float(np.asarray(cache["intercept"]).reshape(-1)[0])
    train_probs = np.asarray(cache["train_probs"], dtype=np.float32)
    if len(train_probs) != len(train):
        raise RuntimeError(f"train_probs length {len(train_probs)} != train rows {len(train)}")

    train_emb = np.asarray([r["history_clmbr_embedding"] for r in train], dtype=np.float32)
    train_emb_norm = norm_rows(train_emb)
    train_logits = np.asarray([logit(float(x)) for x in train_probs], dtype=np.float32)

    args.out_root.mkdir(parents=True, exist_ok=True)
    manifest = {
        "task": args.task,
        "n_test": len(test),
        "top_k": args.top_k,
        "current_doc_chars": args.current_doc_chars,
        "neighbor_doc_chars": args.neighbor_doc_chars,
        "modes": args.modes,
    }
    (args.out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")

    handles = {}
    try:
        for mode in args.modes:
            out_path = args.out_root / mode / "prompts" / "prompts_test500.jsonl"
            out_path.parent.mkdir(parents=True, exist_ok=True)
            handles[mode] = out_path.open("w")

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
            base = {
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
            }
            for mode, fh in handles.items():
                rec = dict(base)
                rec["mode"] = mode
                rec["user_prompt"] = build_prompt(
                    args.task,
                    mode,
                    row,
                    q_lr_prob,
                    q_lr_logit,
                    neighbors,
                    args.current_doc_chars,
                    args.neighbor_doc_chars,
                )
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        for fh in handles.values():
            fh.close()

    for mode in args.modes:
        print(f"[wrote] {args.out_root / mode / 'prompts' / 'prompts_test500.jsonl'}")


if __name__ == "__main__":
    main()
