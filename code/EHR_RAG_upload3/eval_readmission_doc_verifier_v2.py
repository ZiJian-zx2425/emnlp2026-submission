#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


ROOT = Path("/path/to/project")
IN_ROOT = ROOT / "paper/research/analyses/readmission_doc_verifier_v2"


def logit(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    s = np.clip(s, 0, 1)
    return {
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "f1": float(f1_score(y, (s >= 0.5).astype(int), zero_division=0)),
        "brier": float(brier_score_loss(y, s)),
    }


def sign(d: str) -> float:
    if d == "increase":
        return 1.0
    if d == "decrease":
        return -1.0
    return 0.0


def score(lr: np.ndarray, direction: np.ndarray, mag: np.ndarray) -> np.ndarray:
    return sigmoid(logit(lr) + direction * mag)


def main() -> None:
    rows = []
    for path in sorted((IN_ROOT / "raw").glob("doc_verifier_v2.shard_*of*.jsonl")):
        rows.extend(json.loads(line) for line in path.open() if line.strip())
    rows = sorted(rows, key=lambda r: int(r["query_index"]))
    y = np.asarray([int(r["gold"]) for r in rows], dtype=int)
    lr = np.asarray([float(r["q_lr_prob"]) for r in rows], dtype=float)
    vote = np.asarray([float(r["vote"]) for r in rows], dtype=float)
    vote_conf = np.abs(vote - 0.5) * 2.0
    vote_dir = np.sign(vote - lr)
    direction = np.asarray([sign(str((r.get("decision") or {}).get("net_evidence_direction", "no_change"))) for r in rows], dtype=float)
    strength = np.asarray([float((r.get("decision") or {}).get("net_evidence_strength", 0.0)) for r in rows], dtype=float)
    conf = np.asarray([float((r.get("decision") or {}).get("confidence", 0.0)) for r in rows], dtype=float)
    doc_act = np.asarray([float((r.get("decision") or {}).get("document_activation_score", 0.0)) for r in rows], dtype=float)
    pos = np.asarray([float((r.get("decision") or {}).get("positive_channel_strength", 0.0)) for r in rows], dtype=float)
    neg = np.asarray([float((r.get("decision") or {}).get("negative_channel_strength", 0.0)) for r in rows], dtype=float)
    base = metrics(y, lr)
    score_sets = {
        "clmbr_lr": lr,
        "verifier_direct": score(lr, direction, strength * conf),
        "verifier_direct_docact": score(lr, direction, strength * conf * doc_act),
        "verifier_vote_soft_docact": score(lr, vote_dir, doc_act * (vote_conf >= 0.4).astype(float)),
        "verifier_posneg_net": score(lr, np.sign(pos - neg), np.maximum(0.0, np.abs(pos - neg) - 0.1)),
        "verifier_pos_channel_override": score(lr, np.where((vote_dir < 0) & ((pos - neg) >= 0.2), 0.0, vote_dir), doc_act * (vote_conf >= 0.4).astype(float)),
    }
    out = []
    for name, s in score_sets.items():
        m = metrics(y, s)
        out.append({
            "task": "Readmission30d",
            "method": name,
            "n": len(y),
            "pos": int(y.sum()),
            **m,
            "delta_auroc_vs_lr": m["auroc"] - base["auroc"],
            "delta_auprc_vs_lr": m["auprc"] - base["auprc"],
            "delta_brier_vs_lr": m["brier"] - base["brier"],
        })
    out.sort(key=lambda r: r["delta_auprc_vs_lr"], reverse=True)
    path = IN_ROOT / "readmission_doc_verifier_v2_metrics.csv"
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out[0].keys()))
        w.writeheader()
        w.writerows(out)
    print(path)
    for r in out:
        print("|".join([r["method"], f"{r['auroc']:.4f}", f"{r['auprc']:.4f}", f"{r['f1']:.4f}", f"{r['brier']:.4f}", f"{r['delta_auprc_vs_lr']:+.4f}", f"{r['delta_brier_vs_lr']:+.4f}"]))


if __name__ == "__main__":
    main()
