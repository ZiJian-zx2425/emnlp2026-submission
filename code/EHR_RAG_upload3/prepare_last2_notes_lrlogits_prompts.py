#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler


ROOT = Path("/path/to/project")
DEFAULT_DATASET_ROOT = ROOT / "results_all/EMNLP2026_final_dataset_admissionv2_last2tofinalone/Readmission30d"
NOTES_PATH = Path("/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz")
NOTE_INDEX_PATH = ROOT / "results_all/s1_ehrshot/batch_0_19/note_hadm_map.json"


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def logit(p: float) -> float:
    p = min(max(float(p), 1e-7), 1.0 - 1e-7)
    return math.log(p / (1.0 - p))


def read_rows(path: Path, task: str, hadm_with_notes: set[int] | None = None, limit: int | None = None) -> list[dict[str, Any]]:
    rows = []
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            meta = row.get("metadata") or {}
            hadm = meta.get("encounter_id")
            emb = row.get("history_clmbr_embedding")
            label = (row.get("labels") or {}).get(task)
            if hadm is None or label is None or not isinstance(emb, list) or len(emb) != 768:
                continue
            if hadm_with_notes is not None and int(hadm) not in hadm_with_notes:
                continue
            rows.append(row)
            if limit is not None and len(rows) >= limit:
                break
    return rows


def row_hadm(row: dict[str, Any]) -> int:
    return int((row.get("metadata") or {})["encounter_id"])


def row_patient(row: dict[str, Any]) -> int:
    return int((row.get("metadata") or {})["patient_id"])


def row_label(row: dict[str, Any], task: str) -> int:
    return int((row.get("labels") or {})[task])


def emb_matrix(rows: list[dict[str, Any]]) -> np.ndarray:
    return np.asarray([r["history_clmbr_embedding"] for r in rows], dtype=np.float32)


def normalize_rows(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def stream_notes(needed_hadm: set[int], max_chars: int) -> dict[int, str]:
    notes: dict[int, str] = {}
    with gzip.open(NOTES_PATH, "rt", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                hadm = int(row.get("hadm_id") or "")
            except ValueError:
                continue
            if hadm not in needed_hadm:
                continue
            text = row.get("text") or ""
            if max_chars and len(text) > max_chars:
                text = text[:max_chars].rstrip() + "\n[truncated]"
            notes[hadm] = text
            if len(notes) >= len(needed_hadm):
                break
    return notes


def fit_lr(train_rows: list[dict[str, Any]], task: str) -> tuple[StandardScaler, LogisticRegression]:
    x = emb_matrix(train_rows)
    y = np.asarray([row_label(r, task) for r in train_rows], dtype=np.int32)
    scaler = StandardScaler()
    xz = scaler.fit_transform(x)
    model = LogisticRegression(max_iter=1000, solver="lbfgs")
    model.fit(xz, y)
    return scaler, model


def lr_scores(scaler: StandardScaler, model: LogisticRegression, rows: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
    x = emb_matrix(rows)
    logits = model.decision_function(scaler.transform(x)).astype(np.float32)
    probs = sigmoid(logits).astype(np.float32)
    return logits, probs


def build_prompt(
    *,
    current_note: str,
    current_lr_logit: float,
    current_lr_prob: float,
    neighbors: list[dict[str, Any]],
) -> str:
    lines = [
        "You are predicting 30-day unplanned hospital readmission after discharge.",
        "",
        "Outcome 0 = no 30-day readmission.",
        "Outcome 1 = 30-day readmission.",
        "",
        "You are given a strong CLMBR+LR estimate for the current patient, plus 5 CLMBR-embedding-similar training patients.",
        "Use CLMBR+LR as a strong numerical prior, but adjust if the discharge note and similar-patient evidence clearly support a different risk.",
        "",
        "# Current patient",
        f"Current CLMBR+LR logit for outcome 1: {current_lr_logit:.6f}",
        f"Current CLMBR+LR probability for outcome 1: {current_lr_prob:.6f}",
        "Current discharge note:",
        current_note,
        "",
        "# Similar patients retrieved by CLMBR embedding cosine",
    ]
    for i, nb in enumerate(neighbors, start=1):
        outcome_text = "30-day readmission" if nb["outcome"] == 1 else "no 30-day readmission"
        lines += [
            "",
            f"## Similar patient {i}",
            f"Cosine similarity: {nb['similarity']:.6f}",
            f"Known outcome: {nb['outcome']} ({outcome_text})",
            f"Neighbor CLMBR+LR logit for outcome 1: {nb['lr_logit']:.6f}",
            f"Neighbor CLMBR+LR probability for outcome 1: {nb['lr_prob']:.6f}",
            "Neighbor discharge note:",
            nb["note"],
        ]
    lines += [
        "",
        "# Output",
        "Return ONLY strict JSON with this schema:",
        '{"probability": <number from 0 to 1>, "rationale": "<one concise sentence>"}',
    ]
    return "\n".join(lines)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-note-chars-current", type=int, default=6000)
    p.add_argument("--max-note-chars-neighbor", type=int, default=3500)
    args = p.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    prompt_path = args.out_root / "prompts" / "prompts_test500.jsonl"
    prompt_path.parent.mkdir(parents=True, exist_ok=True)

    hadm_with_notes = {int(k) for k in json.loads(NOTE_INDEX_PATH.read_text()).keys()}
    train_all = read_rows(args.dataset_root / "dataset_train.jsonl", args.task)
    train_pool = [r for r in train_all if row_hadm(r) in hadm_with_notes]
    test_rows = read_rows(args.dataset_root / "dataset_test.jsonl", args.task, hadm_with_notes=hadm_with_notes, limit=args.n_test)
    if len(test_rows) < args.n_test:
        print(f"[warn] requested {args.n_test}, only {len(test_rows)} test rows have discharge notes")

    scaler, lr = fit_lr(train_all, args.task)
    train_logits_all, train_probs_all = lr_scores(scaler, lr, train_all)
    train_index_to_lr = {
        id(row): (float(logit_), float(prob_))
        for row, logit_, prob_ in zip(train_all, train_logits_all, train_probs_all)
    }
    test_logits, test_probs = lr_scores(scaler, lr, test_rows)

    train_emb_n = normalize_rows(emb_matrix(train_pool))
    test_emb_n = normalize_rows(emb_matrix(test_rows))

    selected_neighbors: list[list[tuple[int, float]]] = []
    needed_hadm = {row_hadm(r) for r in test_rows}
    for qv in test_emb_n:
        sims = train_emb_n @ qv
        idx = np.argpartition(-sims, args.top_k)[: args.top_k]
        idx = idx[np.argsort(-sims[idx])]
        cur = [(int(i), float(sims[int(i)])) for i in idx]
        selected_neighbors.append(cur)
        for i, _ in cur:
            needed_hadm.add(row_hadm(train_pool[i]))

    notes = stream_notes(needed_hadm, max(args.max_note_chars_current, args.max_note_chars_neighbor))

    n_written = 0
    with prompt_path.open("w", encoding="utf-8") as out:
        for qi, (row, q_logit, q_prob, nb_idx) in enumerate(zip(test_rows, test_logits, test_probs, selected_neighbors)):
            cur_note = notes.get(row_hadm(row), "")
            if len(cur_note) > args.max_note_chars_current:
                cur_note = cur_note[: args.max_note_chars_current].rstrip() + "\n[truncated]"
            neighbors = []
            for ti, sim in nb_idx:
                nb = train_pool[ti]
                nb_logit, nb_prob = train_index_to_lr[id(nb)]
                note = notes.get(row_hadm(nb), "")
                if len(note) > args.max_note_chars_neighbor:
                    note = note[: args.max_note_chars_neighbor].rstrip() + "\n[truncated]"
                neighbors.append(
                    {
                        "train_pool_index": ti,
                        "patient_id": row_patient(nb),
                        "encounter_id": row_hadm(nb),
                        "similarity": sim,
                        "outcome": row_label(nb, args.task),
                        "lr_logit": nb_logit,
                        "lr_prob": nb_prob,
                        "note": note,
                    }
                )
            rec = {
                "task": args.task,
                "split": "test",
                "index": qi,
                "patient_id": row_patient(row),
                "encounter_id": row_hadm(row),
                "gold": row_label(row, args.task),
                "q_lr_logit": float(q_logit),
                "q_lr_prob": float(q_prob),
                "neighbor_similarity": [n["similarity"] for n in neighbors],
                "neighbor_outcome": [n["outcome"] for n in neighbors],
                "neighbor_lr_logit": [n["lr_logit"] for n in neighbors],
                "neighbor_lr_prob": [n["lr_prob"] for n in neighbors],
                "neighbor_encounter_id": [n["encounter_id"] for n in neighbors],
                "system_prompt": "You are an experienced clinical outcome predictor. Return strict JSON only.",
                "user_prompt": build_prompt(
                    current_note=cur_note,
                    current_lr_logit=float(q_logit),
                    current_lr_prob=float(q_prob),
                    neighbors=neighbors,
                ),
            }
            out.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_written += 1

    manifest = {
        "dataset_root": str(args.dataset_root),
        "task": args.task,
        "n_train_all": len(train_all),
        "n_train_with_notes": len(train_pool),
        "n_test_prompts": n_written,
        "top_k": args.top_k,
        "prompt_path": str(prompt_path),
        "note_hadm_index": str(NOTE_INDEX_PATH),
        "notes_path": str(NOTES_PATH),
        "lr_train_positive": int(sum(row_label(r, args.task) for r in train_all)),
        "lr_train_prevalence": float(np.mean([row_label(r, args.task) for r in train_all])),
    }
    (args.out_root / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
