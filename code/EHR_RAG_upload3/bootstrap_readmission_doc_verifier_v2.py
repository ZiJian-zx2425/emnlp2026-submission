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


def load_scores() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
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
    scores = {
        "clmbr_lr": lr,
        "verifier_direct": score(lr, direction, strength * conf),
        "verifier_direct_docact": score(lr, direction, strength * conf * doc_act),
        "verifier_vote_soft_docact": score(lr, vote_dir, doc_act * (vote_conf >= 0.4).astype(float)),
        "verifier_posneg_net": score(lr, np.sign(pos - neg), np.maximum(0.0, np.abs(pos - neg) - 0.1)),
        "verifier_pos_channel_override": score(lr, np.where((vote_dir < 0) & ((pos - neg) >= 0.2), 0.0, vote_dir), doc_act * (vote_conf >= 0.4).astype(float)),
    }
    return y, lr, scores


def bootstrap(y: np.ndarray, base: np.ndarray, cand: np.ndarray, metric: str, seed: int, n_boot: int = 5000) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        vals.append(metrics(yb, cand[idx])[metric] - metrics(yb, base[idx])[metric])
    arr = np.asarray(vals)
    obs = metrics(y, cand)[metric] - metrics(y, base)[metric]
    p = 2 * min(float(np.mean(arr <= 0)), float(np.mean(arr >= 0))) if obs >= 0 else 2 * min(float(np.mean(arr >= 0)), float(np.mean(arr <= 0)))
    return {"delta": float(obs), "ci_lo": float(np.percentile(arr, 2.5)), "ci_hi": float(np.percentile(arr, 97.5)), "p_two_sided": min(1.0, p), "n_boot": int(len(arr))}


def main() -> None:
    y, lr, scores = load_scores()
    base = metrics(y, lr)
    rows: list[dict[str, Any]] = []
    methods = ["verifier_pos_channel_override", "verifier_vote_soft_docact", "verifier_posneg_net", "verifier_direct_docact"]
    for i, method in enumerate(methods):
        cand = scores[method]
        cm = metrics(y, cand)
        for metric in ["auroc", "auprc", "f1", "brier"]:
            rows.append({
                "task": "Readmission30d",
                "method": method,
                "metric": metric,
                "baseline": base[metric],
                "candidate": cm[metric],
                **bootstrap(y, lr, cand, metric, seed=20260518 + 31 * i),
            })
    out_dir = IN_ROOT / "bootstrap"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / "bootstrap_doc_verifier_v2_vs_clmbr_lr.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
