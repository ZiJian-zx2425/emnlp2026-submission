#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.preprocessing import StandardScaler


ROOT = Path("/path/to/project")
DEFAULT_DATASET_ROOT = ROOT / "results_all/EMNLP2026_final_dataset_admissionv2_last2tofinalone_mimic_checked"
TASKS = ("Readmission30d", "MortalityNextAdmission")
SAMPLE_SIZES = (500, 2000, 5000)


@dataclass
class Row:
    patient_id: int
    encounter_id: int
    split: str
    y: int
    emb: list[float]


def iter_rows(path: Path, task: str):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            rec = json.loads(line)
            meta = rec.get("metadata") or {}
            labels = rec.get("labels") or {}
            emb = rec.get("history_clmbr_embedding")
            if not isinstance(emb, list) or len(emb) != 768:
                continue
            yield Row(
                patient_id=int(meta["patient_id"]),
                encounter_id=int(meta["encounter_id"]),
                split=str(meta["split"]),
                y=int(labels[task]),
                emb=emb,
            )


def load_task(dataset_root: Path, task: str) -> list[Row]:
    return list(iter_rows(dataset_root / task / "dataset_all.jsonl", task))


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    pred = (s >= 0.5).astype(int)
    return {
        "AUROC": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "AUPRC": float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "Brier": float(brier_score_loss(y, s)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "mean_score": float(np.mean(s)),
    }


def fit_lr(train: list[Row]) -> tuple[StandardScaler, LogisticRegression]:
    x = np.asarray([r.emb for r in train], dtype=np.float32)
    y = np.asarray([r.y for r in train], dtype=np.int32)
    scaler = StandardScaler()
    xz = scaler.fit_transform(x)
    clf = LogisticRegression(max_iter=1000, solver="lbfgs", class_weight=None)
    clf.fit(xz, y)
    return scaler, clf


def predict_lr(scaler: StandardScaler, clf: LogisticRegression, rows: list[Row]) -> np.ndarray:
    x = np.asarray([r.emb for r in rows], dtype=np.float32)
    return clf.predict_proba(scaler.transform(x))[:, 1].astype(np.float64)


def make_nested_prevalence_matched_sample(
    holdout: list[Row],
    target_prevalence: float,
    sample_sizes: tuple[int, ...],
    seed: int,
) -> list[Row]:
    rng = np.random.default_rng(seed)
    positives = [r for r in holdout if r.y == 1]
    negatives = [r for r in holdout if r.y == 0]
    rng.shuffle(positives)
    rng.shuffle(negatives)

    max_n = max(sample_sizes)
    if len(holdout) < max_n:
        raise ValueError(f"holdout has {len(holdout)} rows, need {max_n}")

    desired_pos = {n: int(round(n * target_prevalence)) for n in sample_sizes}
    if desired_pos[max_n] > len(positives):
        raise ValueError(f"not enough positives: need {desired_pos[max_n]}, have {len(positives)}")
    if max_n - desired_pos[max_n] > len(negatives):
        raise ValueError(f"not enough negatives: need {max_n - desired_pos[max_n]}, have {len(negatives)}")

    ordered: list[Row] = []
    p_i = n_i = 0
    checkpoints = sorted(sample_sizes)
    for target_n in checkpoints:
        target_p = desired_pos[target_n]
        need_total = target_n - len(ordered)
        need_pos = target_p - sum(r.y for r in ordered)
        need_neg = need_total - need_pos
        if need_pos < 0 or need_neg < 0:
            # Fallback: if rounding created an impossible nested transition, fill
            # remaining positions greedily to the closest prevalence.
            need_pos = max(0, min(need_total, target_p - sum(r.y for r in ordered)))
            need_neg = need_total - need_pos
        block = positives[p_i : p_i + need_pos] + negatives[n_i : n_i + need_neg]
        p_i += need_pos
        n_i += need_neg
        rng.shuffle(block)
        ordered.extend(block)
    return ordered


def write_sample_manifest(path: Path, task: str, ordered: list[Row], whole_prev: float) -> None:
    rows = []
    for n in SAMPLE_SIZES:
        cur = ordered[:n]
        rows.append(
            {
                "task": task,
                "sample_size": n,
                "n": len(cur),
                "positive": int(sum(r.y for r in cur)),
                "prevalence": float(np.mean([r.y for r in cur])),
                "whole_prevalence": whole_prev,
            }
        )
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--dataset-root", type=Path, default=DEFAULT_DATASET_ROOT)
    p.add_argument("--out-root", type=Path, default=ROOT / "paper/research/analyses/refined_last2_clmbr_lr_samples")
    p.add_argument("--seed", type=int, default=20260519)
    args = p.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    summary_rows: list[dict[str, Any]] = []

    for task_i, task in enumerate(TASKS):
        print(f"[load] {task}", flush=True)
        rows = load_task(args.dataset_root, task)
        whole_y = np.asarray([r.y for r in rows], dtype=int)
        whole_prev = float(np.mean(whole_y))
        train = [r for r in rows if r.split == "train"]
        holdout = [r for r in rows if r.split in {"val", "test"}]
        print(f"  rows={len(rows)} train={len(train)} holdout={len(holdout)} prev={whole_prev:.6f}", flush=True)

        ordered = make_nested_prevalence_matched_sample(
            holdout=holdout,
            target_prevalence=whole_prev,
            sample_sizes=SAMPLE_SIZES,
            seed=args.seed + task_i,
        )
        sample_manifest = args.out_root / f"{task}.sample_prevalence.csv"
        write_sample_manifest(sample_manifest, task, ordered, whole_prev)
        with (args.out_root / f"{task}.sample5000_ids.csv").open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=["rank", "patient_id", "encounter_id", "split", "label"])
            w.writeheader()
            for rank, row in enumerate(ordered, start=1):
                w.writerow(
                    {
                        "rank": rank,
                        "patient_id": row.patient_id,
                        "encounter_id": row.encounter_id,
                        "split": row.split,
                        "label": row.y,
                    }
                )

        print(f"[fit LR] {task}", flush=True)
        scaler, clf = fit_lr(train)
        probs_5000 = predict_lr(scaler, clf, ordered)
        y_5000 = np.asarray([r.y for r in ordered], dtype=int)
        detail_path = args.out_root / f"{task}.clmbr_lr_sample5000_detail.csv"
        with detail_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(
                f,
                fieldnames=["rank", "patient_id", "encounter_id", "split", "label", "clmbr_lr_prob"],
            )
            w.writeheader()
            for rank, (row, prob) in enumerate(zip(ordered, probs_5000), start=1):
                w.writerow(
                    {
                        "rank": rank,
                        "patient_id": row.patient_id,
                        "encounter_id": row.encounter_id,
                        "split": row.split,
                        "label": row.y,
                        "clmbr_lr_prob": float(prob),
                    }
                )

        for n in SAMPLE_SIZES:
            y = y_5000[:n]
            s = probs_5000[:n]
            summary_rows.append(
                {
                    "task": task,
                    "sample_size": n,
                    "n": n,
                    "positive": int(y.sum()),
                    "prevalence": float(np.mean(y)),
                    "whole_prevalence": whole_prev,
                    **metrics(y, s),
                }
            )

    summary_path = args.out_root / "clmbr_lr_sample_metrics.csv"
    with summary_path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    (args.out_root / "clmbr_lr_sample_metrics.json").write_text(
        json.dumps(summary_rows, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    print(json.dumps(summary_rows, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
