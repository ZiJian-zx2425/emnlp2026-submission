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

STEP1_INSTRUCTIONS = """You are analyzing a patient to support a 30-day readmission study. You are given the TARGET patient's structured record, and 5 prior patients whose clinical trajectories are similar to the target. Each prior patient is labeled with whether they were actually readmitted (outcome=1) or not (outcome=0).

YOUR TASK IS NOT TO PREDICT. Your task is strictly EVIDENCE GROUNDING by comparison to the similar patients.

Rules you MUST follow:
1. List evidence in the TARGET record ONLY if you can tie it to the trajectory of one or more of the 5 similar patients. For every piece of evidence you list, you MUST cite which similar patient(s) it is grounded in, and state their outcome.
2. "evidence_toward_readmission": target features that match the trajectory pattern of similar patients whose outcome=1, where that pattern plausibly drove their readmission.
3. "evidence_against_readmission": target features that match the trajectory pattern of similar patients whose outcome=0, indicating stability or resolution.
4. DO NOT list any evidence that you cannot ground in at least one similar patient's trajectory. Specifically, DO NOT add risk factors from general medical knowledge if they are not reflected in the provided similar patients. If a feature seems clinically relevant but no similar patient supports it, OMIT it.
5. Do NOT assess overall uncertainty. Do NOT output any probability or final judgment. This step is grounding only.
6. For each evidence item, give a "trajectory_similarity_strength" in [0,1]: how strongly the target's feature matches the cited similar patient(s)' trajectory (1 = near-identical trajectory, 0.1 = weak/loose match). This is a similarity strength, NOT a probability.

Output STRICT JSON only, no prose outside JSON:
{
  "evidence_toward_readmission": [
    {"point": "<target feature>", "grounded_in_similar": [<k,...>], "their_outcome": 1, "trajectory_link": "<how target feature matches these readmitted similar patients>", "trajectory_similarity_strength": <0-1>}
  ],
  "evidence_against_readmission": [
    {"point": "<target feature>", "grounded_in_similar": [<k,...>], "their_outcome": 0, "trajectory_link": "<how target feature matches these non-readmitted similar patients>", "trajectory_similarity_strength": <0-1>}
  ]
}
You may list as many or as few items as the similar patients support. Do not pad the lists. Do not list uncertain items."""


def meta(row: dict[str, Any]) -> dict[str, Any]:
    return row.get("metadata") or {}


def label(row: dict[str, Any]) -> int:
    return int((row.get("labels") or {}).get("Readmission30d", 0) or 0)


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
    neighbors: list[dict[str, Any]],
    current_doc_chars: int,
    neighbor_doc_chars: int,
) -> str:
    parts = [
        STEP1_INSTRUCTIONS,
        "",
        "# TARGET patient structured record",
        clip_doc(current.get("history_document", ""), current_doc_chars),
        "",
        "# 5 prior similar patients",
    ]
    for i, nb in enumerate(neighbors, start=1):
        parts += [
            "",
            f"[Similar Patient {i}] cosine={nb['similarity']:.6f} outcome={nb['outcome']}",
            clip_doc(nb["row"].get("history_document", ""), neighbor_doc_chars),
        ]
    return "\n".join(parts)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset", type=Path, default=ROOT / "results_all/s1_ehrshot/batch_0_19/Readmission30d/dataset_all.jsonl")
    p.add_argument("--lr-cache", type=Path, default=ROOT / "paper/research/analyses/trace/readmission_clmbr_lr_cache/readmission_clmbr_lr_train_cache.npz")
    p.add_argument("--out-root", type=Path, default=ROOT / "paper/research/analyses/readmission_cgd_twostep_500")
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

    train_emb = np.asarray([r["history_clmbr_embedding"] for r in train], dtype=np.float32)
    train_emb_norm = norm_rows(train_emb)

    args.out_root.mkdir(parents=True, exist_ok=True)
    prompt_path = args.out_root / "prompts/step1_prompts_test500.jsonl"
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "confidence_gate_deference_twostep_similar_patient_grounded_evidence_judgment",
        "step": "step1_similar_patient_grounded_evidence_listing",
        "task": "Readmission30d",
        "dataset": str(args.dataset),
        "lr_cache": str(args.lr_cache),
        "n_test": len(test),
        "top_k": args.top_k,
        "important": "p_lr is stored for analysis only and is not included in the GPT prompt.",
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
                    "outcome": label(train[int(j)]),
                }
                for j in idx
            ]
            md = meta(row)
            rec = {
                "experiment": "confidence_gate_deference_twostep",
                "step": "step1",
                "task": "Readmission30d",
                "split": "test",
                "index": qi,
                "patient_id": md.get("patient_id"),
                "encounter_id": md.get("encounter_id"),
                "gold": label(row),
                "q_lr_prob": q_lr_prob,
                "q_lr_logit": q_lr_logit,
                "top_k": args.top_k,
                "neighbor_train_idx": [n["train_index"] for n in neighbors],
                "neighbor_similarity": [n["similarity"] for n in neighbors],
                "neighbor_outcome": [n["outcome"] for n in neighbors],
                "system_prompt": "Return strict JSON only.",
                "user_prompt": build_prompt(row, neighbors, args.current_doc_chars, args.neighbor_doc_chars),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[wrote] {prompt_path}")


if __name__ == "__main__":
    main()
