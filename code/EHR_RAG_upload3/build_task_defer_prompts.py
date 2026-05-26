#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression


ROOT = Path("/path/to/project")

TASK_DEFINITIONS = {
    "Readmission30d": {
        "review_context": "at hospital discharge for 30-day unplanned readmission risk",
        "outcome0": "no unplanned hospital readmission within 30 days of discharge",
        "outcome1": "unplanned hospital readmission within 30 days of discharge",
    },
    "ICUTransfer": {
        "review_context": "after early admission information for ICU transfer risk during the current admission",
        "outcome0": "no ICU transfer during the current admission",
        "outcome1": "ICU transfer during the current admission",
    },
    "LongLengthOfStay": {
        "review_context": "after early admission information for prolonged length-of-stay risk",
        "outcome0": "length of stay less than 7 days",
        "outcome1": "length of stay greater than or equal to 7 days",
    },
    "MortalityNextAdmission": {
        "review_context": "for in-hospital mortality risk during the next admission",
        "outcome0": "no in-hospital death during the next admission",
        "outcome1": "in-hospital death during the next admission",
    },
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


def valid_embedding(row: dict[str, Any], dim: int = 768) -> bool:
    emb = row.get("history_clmbr_embedding")
    return isinstance(emb, list) and len(emb) == dim and all(isinstance(v, (int, float)) for v in emb)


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


def load_or_fit_lr_cache(
    cache_path: Path,
    train: list[dict[str, Any]],
    task: str,
    max_iter: int,
) -> tuple[np.ndarray, float, np.ndarray]:
    if cache_path.exists():
        cache = np.load(cache_path, allow_pickle=True)
        coef = np.asarray(cache["coef"], dtype=np.float32)
        intercept = float(np.asarray(cache["intercept"]).reshape(-1)[0])
        train_probs = np.asarray(cache["train_probs"], dtype=np.float32)
        return coef, intercept, train_probs

    cache_path.parent.mkdir(parents=True, exist_ok=True)
    x_train = np.asarray([r["history_clmbr_embedding"] for r in train], dtype=np.float32)
    y_train = np.asarray([label(r, task) for r in train], dtype=int)
    if len(set(y_train.tolist())) < 2:
        raise ValueError(f"Cannot fit LR cache for {task}: train split has one class only")
    clf = LogisticRegression(solver="liblinear", max_iter=max_iter)
    clf.fit(x_train, y_train)
    coef = np.asarray(clf.coef_[0], dtype=np.float32)
    intercept = float(clf.intercept_[0])
    train_probs = np.asarray(clf.predict_proba(x_train)[:, 1], dtype=np.float32)
    np.savez(
        cache_path,
        coef=coef,
        intercept=np.asarray([intercept], dtype=np.float32),
        train_probs=train_probs,
        task=np.asarray([task]),
        source=np.asarray(["fit_by_build_task_defer_prompts"]),
    )
    print(f"[wrote-lr-cache] {cache_path}")
    return coef, intercept, train_probs


def build_prompt(
    task: str,
    current: dict[str, Any],
    q_lr_prob: float,
    q_lr_logit: float,
    neighbors: list[dict[str, Any]],
    current_doc_chars: int,
    neighbor_doc_chars: int,
) -> str:
    task_def = TASK_DEFINITIONS[task]
    parts = [
        "# Clinical Prediction Task",
        f"You are reviewing a patient {task_def['review_context']}.",
        "",
        f"Outcome 0: {task_def['outcome0']}.",
        f"Outcome 1: {task_def['outcome1']}.",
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
        outcome_text = task_def["outcome1"] if nb["outcome"] == 1 else task_def["outcome0"]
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
    p.add_argument("--task", required=True, choices=sorted(TASK_DEFINITIONS))
    p.add_argument("--dataset", type=Path, required=True)
    p.add_argument("--lr-cache", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--current-doc-chars", type=int, default=5000)
    p.add_argument("--neighbor-doc-chars", type=int, default=3000)
    p.add_argument("--lr-max-iter", type=int, default=1000)
    args = p.parse_args()

    rows = [json.loads(line) for line in args.dataset.open() if line.strip()]
    train_all = [r for r in rows if meta(r).get("split") == "train"]
    test_all = [r for r in rows if meta(r).get("split") == "test"]
    train = [r for r in train_all if valid_embedding(r)]
    test = [r for r in test_all if valid_embedding(r)][: args.n_test]
    skipped = {
        "train_invalid_embedding": len(train_all) - len(train),
        "test_invalid_embedding_before_n": len(test_all) - len([r for r in test_all if valid_embedding(r)]),
    }

    coef, intercept, train_probs = load_or_fit_lr_cache(args.lr_cache, train, args.task, args.lr_max_iter)
    train_logits = np.asarray([logit(float(x)) for x in train_probs], dtype=np.float32)

    train_emb = np.asarray([r["history_clmbr_embedding"] for r in train], dtype=np.float32)
    train_emb_norm = norm_rows(train_emb)

    args.out_root.mkdir(parents=True, exist_ok=True)
    prompt_path = args.out_root / "prompts/prompts_test500.jsonl"
    prompt_path.parent.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "confidence_gated_deference",
        "task": args.task,
        "dataset": str(args.dataset),
        "lr_cache": str(args.lr_cache),
        "n_train": len(train),
        "n_test": len(test),
        "skipped": skipped,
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
                "experiment": "confidence_gated_deference",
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
                "user_prompt": build_prompt(
                    args.task,
                    row,
                    q_lr_prob,
                    q_lr_logit,
                    neighbors,
                    args.current_doc_chars,
                    args.neighbor_doc_chars,
                ),
            }
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    print(f"[wrote] {prompt_path}")


if __name__ == "__main__":
    main()
