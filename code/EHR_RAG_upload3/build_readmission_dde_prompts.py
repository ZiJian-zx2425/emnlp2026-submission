#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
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
        "# What You Must Judge",
        (
            "A strong clinical baseline model already produced a risk estimate for this patient, "
            "but the numeric value is intentionally hidden from you. Do NOT predict the patient's "
            "absolute readmission probability. Your task is only to judge whether the visible EHR "
            "evidence supports moving that hidden baseline risk higher, moving it lower, or making "
            "no change because the evidence is insufficient."
        ),
        "",
        "# Current Patient Structured EHR Document",
        clip_doc(current.get("history_document", ""), current_doc_chars),
        "",
        "# Retrieved Reference Patients",
        (
            "These reference patients were retrieved by CLMBR history-embedding cosine similarity. "
            "They were not selected by outcome. Use their structured documents and known outcomes "
            "as empirical evidence, but do not simply average outcomes."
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
            f"Known outcome: {nb['outcome']} ({outcome_text})",
            "Structured EHR document:",
            clip_doc(nb["row"].get("history_document", ""), neighbor_doc_chars),
        ]
    parts += [
        "",
        "# Output Requirements",
        (
            "Return ONLY valid JSON. The three support values must be numbers in [0, 1] and must "
            "sum to 1 after normal rounding. Use support_higher when the visible evidence suggests "
            "the hidden baseline risk is too low. Use support_lower when the visible evidence "
            "suggests the hidden baseline risk is too high. Use insufficient when the evidence is "
            "too noisy, generic, conflicting, or merely repeats baseline-like risk without a clear "
            "directional correction."
        ),
        (
            '{"direction":"higher|lower|insufficient",'
            '"support_higher":0.0,"support_lower":0.0,"insufficient":1.0,'
            '"rationale":"one concise sentence tied to concrete evidence"}'
        ),
    ]
    return "\n".join(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--dataset", type=Path, default=ROOT / "results_all/s1_ehrshot/batch_0_19/Readmission30d/dataset_all.jsonl")
    p.add_argument("--lr-cache", type=Path, default=ROOT / "paper/research/analyses/trace/readmission_clmbr_lr_cache/readmission_clmbr_lr_train_cache.npz")
    p.add_argument("--out-root", type=Path, default=ROOT / "paper/research/analyses/readmission_dde_500")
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
    if len(train_probs) != len(train):
        raise RuntimeError(f"train_probs length {len(train_probs)} != train rows {len(train)}")

    train_emb = np.asarray([r["history_clmbr_embedding"] for r in train], dtype=np.float32)
    train_emb_norm = norm_rows(train_emb)

    args.out_root.mkdir(parents=True, exist_ok=True)
    prompt_path = args.out_root / "prompts/prompts_test500.jsonl"
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "readmission_dde",
        "task": args.task,
        "n_test": len(test),
        "top_k": args.top_k,
        "current_doc_chars": args.current_doc_chars,
        "neighbor_doc_chars": args.neighbor_doc_chars,
        "important_design": "query CLMBR+LR probability/logit is hidden from the LLM prompt",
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
                    "outcome": label(train[int(j)], args.task),
                }
                for j in idx
            ]
            md = meta(row)
            rec = {
                "experiment": "readmission_dde",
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
                "user_prompt": build_prompt(row, neighbors, args.current_doc_chars, args.neighbor_doc_chars),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[wrote] {prompt_path}")


if __name__ == "__main__":
    main()
