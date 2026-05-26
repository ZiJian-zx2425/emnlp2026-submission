#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path("/path/to/project")
ANALYSIS = ROOT / "paper/research/analyses"
BASE = ROOT / "results_all/s1_ehrshot/batch_0_19"

RUNS = {
    ("Readmission30d", "contrastive"): BASE / "Readmission30d/outcome_codex_gpt55_D_contrastive_rerank_repLR500_test100",
    ("Readmission30d", "structured"): BASE / "Readmission30d/outcome_codex_gpt55_D_structured_rerank_repLR500_test100",
    ("Readmission30d", "residual_pool"): BASE / "Readmission30d/outcome_codex_gpt55_D_residual_pool_repLR500_test100",
    ("ICUTransfer", "contrastive"): BASE / "ICUTransfer/outcome_codex_gpt55_D_contrastive_rerank_repLR500_test100",
    ("ICUTransfer", "structured"): BASE / "ICUTransfer/outcome_codex_gpt55_D_structured_rerank_repLR500_test100",
    ("ICUTransfer", "residual_pool"): BASE / "ICUTransfer/outcome_codex_gpt55_D_residual_pool_repLR500_test100",
}


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", required=True, choices=["Readmission30d", "ICUTransfer"])
    p.add_argument("--arm", required=True, choices=["contrastive", "structured", "residual_pool"])
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--seed", type=int, default=20260517)
    return p.parse_args()


def logit(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    return {
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "f1": float(f1_score(y, (s >= 0.5).astype(int), zero_division=0)),
        "brier": float(brier_score_loss(y, np.clip(s, 0, 1))),
    }


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def load_rows(task: str, arm: str) -> list[dict[str, float | int]]:
    run = RUNS[(task, arm)]
    raw_by_key = {}
    for r in read_jsonl(run / "raw/raw_test500.jsonl"):
        raw_by_key[(int(r["patient_id"]), int(r["encounter_id"]))] = r
    out = []
    for r in read_jsonl(run / "rerank_decisions.jsonl"):
        qm = r["query_meta"]
        key = (int(qm["patient_id"]), int(qm["encounter_id"]))
        raw = raw_by_key.get(key)
        if raw is None or "probability" not in (raw.get("parsed") or {}):
            continue
        selected = [int(x) for x in r.get("llm_selected_indices_1based") or []]
        outcomes = [int(x) for x in r.get("candidate_outcomes") or []]
        if not selected or not outcomes:
            continue
        sel_out = [outcomes[i - 1] for i in selected if 1 <= i <= len(outcomes)]
        if not sel_out:
            continue
        vote = float(np.mean(sel_out))
        entropy = 0.0
        if 0.0 < vote < 1.0:
            entropy = float(-(vote * math.log(vote) + (1 - vote) * math.log(1 - vote)) / math.log(2))
        q_lr = float(r["q_lr_prob"])
        rag = float(raw["parsed"]["probability"])
        y = int(qm["gold"])
        out.append({
            "patient_id": int(qm["patient_id"]),
            "encounter_id": int(qm["encounter_id"]),
            "y": y,
            "lr": q_lr,
            "rag": rag,
            "vote": vote,
            "vote_conf": abs(vote - 0.5) * 2.0,
            "vote_entropy": entropy,
            "rag_lr_delta": rag - q_lr,
            "vote_lr_delta": vote - q_lr,
            "rag_vote_dist": abs(rag - vote),
            "lr_vote_dist": abs(q_lr - vote),
            "rag_moves_toward_vote": int(abs(rag - vote) < abs(q_lr - vote)),
            "lr_uncertain": int(0.3 <= q_lr <= 0.7),
            "lr_confident": int(q_lr < 0.2 or q_lr > 0.8),
            "n_selected": len(sel_out),
        })
    return out


def bounded_logit_residual(lr: np.ndarray, direction: np.ndarray, gate: np.ndarray, step: float) -> np.ndarray:
    return sigmoid(logit(lr) + step * gate * direction)


def oof_model(y: np.ndarray, features: np.ndarray, seed: int) -> np.ndarray:
    pred = np.zeros(len(y), dtype=float)
    n_splits = min(5, int(np.bincount(y.astype(int)).min()))
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for tr, te in skf.split(features, y):
        clf = make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="liblinear", class_weight="balanced", random_state=seed),
        )
        clf.fit(features[tr], y[tr])
        pred[te] = clf.predict_proba(features[te])[:, 1]
    return pred


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = load_rows(args.task, args.arm)
    if len(rows) < 10:
        raise RuntimeError(f"too few rows: {len(rows)}")
    y = np.asarray([r["y"] for r in rows], dtype=int)
    lr = np.asarray([r["lr"] for r in rows], dtype=float)
    rag = np.asarray([r["rag"] for r in rows], dtype=float)
    vote = np.asarray([r["vote"] for r in rows], dtype=float)
    vote_conf = np.asarray([r["vote_conf"] for r in rows], dtype=float)
    move = np.asarray([r["rag_moves_toward_vote"] for r in rows], dtype=float)
    uncertain = np.asarray([r["lr_uncertain"] for r in rows], dtype=float)
    direction_vote = np.sign(vote - lr)
    direction_rag = np.sign(rag - lr)

    score_sets: dict[str, np.ndarray] = {
        "clmbr_lr": lr,
        "raw_rag": rag,
        "retrieval_vote": vote,
    }

    for a in [0.10, 0.20, 0.30, 0.40, 0.50]:
        score_sets[f"blend_prob_alpha{a:.2f}"] = (1 - a) * lr + a * rag
        score_sets[f"blend_logit_alpha{a:.2f}"] = sigmoid((1 - a) * logit(lr) + a * logit(rag))

    for t in [0.2, 0.4, 0.6, 0.8]:
        gate = (vote_conf >= t).astype(float)
        for step in [0.15, 0.30, 0.50, 0.75, 1.00]:
            score_sets[f"vote_residual_conf{t:.1f}_step{step:.2f}"] = bounded_logit_residual(lr, direction_vote, gate, step)
            score_sets[f"rag_residual_conf{t:.1f}_step{step:.2f}"] = bounded_logit_residual(lr, direction_rag, gate, step)
            gate2 = gate * move
            score_sets[f"move_to_vote_residual_conf{t:.1f}_step{step:.2f}"] = bounded_logit_residual(lr, direction_rag, gate2, step)
            gate3 = gate * uncertain
            score_sets[f"uncertain_vote_residual_conf{t:.1f}_step{step:.2f}"] = bounded_logit_residual(lr, direction_vote, gate3, step)

    # Cross-fit learners test whether the gate features contain usable signal without evaluating in-sample.
    x_gate = np.asarray([
        [
            logit(np.asarray([r["lr"]]))[0],
            logit(np.asarray([r["rag"]]))[0],
            r["vote"],
            r["vote_conf"],
            r["vote_entropy"],
            r["rag_lr_delta"],
            r["vote_lr_delta"],
            r["rag_vote_dist"],
            r["lr_vote_dist"],
            r["rag_moves_toward_vote"],
            r["lr_uncertain"],
            r["lr_confident"],
        ]
        for r in rows
    ], dtype=float)
    score_sets["oof_lr_rag_vote_gate_features"] = oof_model(y, x_gate, args.seed)
    x_small = np.asarray([[logit(np.asarray([r["lr"]]))[0], r["vote"], r["vote_conf"], r["lr_uncertain"]] for r in rows], dtype=float)
    score_sets["oof_lr_vote_gate_features"] = oof_model(y, x_small, args.seed)

    metric_rows = []
    base = metrics(y, lr)
    for name, score in score_sets.items():
        m = metrics(y, score)
        metric_rows.append({
            "task": args.task,
            "arm": args.arm,
            "score": name,
            "n": len(y),
            "pos": int(y.sum()),
            **m,
            "delta_auroc_vs_lr": m["auroc"] - base["auroc"],
            "delta_auprc_vs_lr": m["auprc"] - base["auprc"],
            "delta_brier_vs_lr": m["brier"] - base["brier"],
        })
    metric_rows.sort(key=lambda r: (float(r["delta_auprc_vs_lr"]), float(r["auprc"])), reverse=True)
    out_csv = args.out_dir / f"{args.task}_{args.arm}_selective_residual_metrics.csv"
    write_csv(out_csv, metric_rows)

    detail_csv = args.out_dir / f"{args.task}_{args.arm}_selective_residual_detail.csv"
    detail_rows = []
    best_name = metric_rows[0]["score"]
    best_score = score_sets[str(best_name)]
    for i, r in enumerate(rows):
        rr = dict(r)
        rr["best_score_name"] = best_name
        rr["best_score"] = float(best_score[i])
        rr["lr_abs_err"] = abs(float(r["lr"]) - int(r["y"]))
        rr["rag_abs_err"] = abs(float(r["rag"]) - int(r["y"]))
        rr["best_abs_err"] = abs(float(best_score[i]) - int(r["y"]))
        detail_rows.append(rr)
    write_csv(detail_csv, detail_rows)
    print(json.dumps({"metrics": str(out_csv), "detail": str(detail_csv), "best": metric_rows[0]}, indent=2))


if __name__ == "__main__":
    main()
