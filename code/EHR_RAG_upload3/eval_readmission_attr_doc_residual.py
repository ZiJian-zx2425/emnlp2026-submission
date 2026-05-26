#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import glob
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


ROOT = Path("/path/to/project")
DEFAULT_IN = ROOT / "paper/research/analyses/readmission_attr_doc_residual_v1/raw"
DEFAULT_OUT = ROOT / "paper/research/analyses/readmission_attr_doc_residual_v1"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--in-glob", default=str(DEFAULT_IN / "attr_doc_residual_judge.shard_*of*.jsonl"))
    p.add_argument("--out-dir", type=Path, default=DEFAULT_OUT)
    return p.parse_args()


def read_jsonl_many(pattern: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    rows.sort(key=lambda r: int(r["query_index"]))
    return rows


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


def sign(direction: str) -> float:
    if direction == "increase":
        return 1.0
    if direction == "decrease":
        return -1.0
    return 0.0


def residual_score(lr: np.ndarray, directions: np.ndarray, mag: np.ndarray, step: float = 1.0) -> np.ndarray:
    return sigmoid(logit(lr) + step * directions * mag)


def bootstrap_delta(y: np.ndarray, base: np.ndarray, cand: np.ndarray, metric: str, n_boot: int = 5000, seed: int = 20260517) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        mb = metrics(yb, base[idx])[metric]
        mc = metrics(yb, cand[idx])[metric]
        vals.append(mc - mb)
    arr = np.asarray(vals)
    obs = metrics(y, cand)[metric] - metrics(y, base)[metric]
    return obs, float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5))


def main() -> None:
    args = parse_args()
    rows = read_jsonl_many(args.in_glob)
    if len(rows) < 10:
        raise RuntimeError(f"too few rows: {len(rows)}")
    args.out_dir.mkdir(parents=True, exist_ok=True)

    y = np.asarray([int(r["gold"]) for r in rows], dtype=int)
    lr = np.asarray([float(r["q_lr_prob"]) for r in rows], dtype=float)
    vote = np.asarray([float(r["vote"]) for r in rows], dtype=float)
    vote_conf = np.abs(vote - 0.5) * 2.0
    vote_dir = np.sign(vote - lr)

    score_sets: dict[str, np.ndarray] = {"clmbr_lr": lr}
    score_sets["prior_vote_residual_conf0.4_step1.00"] = residual_score(lr, vote_dir, (vote_conf >= 0.4).astype(float), 1.0)

    detail_rows = []
    for channel in ["attr_only", "doc_only", "attr_doc_interaction"]:
        directions = []
        mags = []
        supports = []
        for r in rows:
            rec = (r.get("decision") or {}).get(channel) or {}
            directions.append(sign(str(rec.get("direction", "no_change"))))
            mags.append(float(rec.get("strength", 0.0)) * float(rec.get("confidence", 0.0)))
            supports.append(float(rec.get("support", 0.0)))
        directions_a = np.asarray(directions, dtype=float)
        mags_a = np.asarray(mags, dtype=float)
        support_a = np.asarray(supports, dtype=float)
        score_sets[f"{channel}_direct_step1.00"] = residual_score(lr, directions_a, mags_a, 1.0)
        score_sets[f"{channel}_vote_direction_gate0.6"] = residual_score(lr, vote_dir, ((support_a >= 0.6) & (vote_conf >= 0.4)).astype(float), 1.0)
        score_sets[f"{channel}_vote_direction_soft"] = residual_score(lr, vote_dir, support_a * (vote_conf >= 0.4).astype(float), 1.0)

    base = metrics(y, lr)
    metric_rows = []
    for name, score in score_sets.items():
        m = metrics(y, score)
        metric_rows.append({
            "task": "Readmission30d",
            "method": name,
            "n": len(y),
            "pos": int(y.sum()),
            **m,
            "delta_auroc_vs_lr": m["auroc"] - base["auroc"],
            "delta_auprc_vs_lr": m["auprc"] - base["auprc"],
            "delta_brier_vs_lr": m["brier"] - base["brier"],
        })
    metric_rows.sort(key=lambda r: (float(r["delta_auprc_vs_lr"]), -float(r["delta_brier_vs_lr"])), reverse=True)

    out_csv = args.out_dir / "readmission_attr_doc_residual_v1_metrics.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        w.writeheader()
        w.writerows(metric_rows)

    top_methods = [r["method"] for r in metric_rows[:5] if r["method"] != "clmbr_lr"]
    boot_rows = []
    for method in top_methods:
        score = score_sets[method]
        for metric in ["auroc", "auprc", "brier"]:
            obs, lo, hi = bootstrap_delta(y, lr, score, metric)
            boot_rows.append({
                "task": "Readmission30d",
                "method": method,
                "metric": metric,
                "delta": obs,
                "ci_lo": lo,
                "ci_hi": hi,
            })
    boot_csv = args.out_dir / "readmission_attr_doc_residual_v1_bootstrap_top5.csv"
    with boot_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(boot_rows[0].keys()))
        w.writeheader()
        w.writerows(boot_rows)

    for i, r in enumerate(rows):
        d = {
            "query_index": r["query_index"],
            "gold": r["gold"],
            "lr": lr[i],
            "vote": vote[i],
            "vote_conf": vote_conf[i],
        }
        for name, score in score_sets.items():
            d[name] = float(score[i])
        detail_rows.append(d)
    detail_csv = args.out_dir / "readmission_attr_doc_residual_v1_detail_scores.csv"
    with detail_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        w.writeheader()
        w.writerows(detail_rows)

    print(json.dumps({"metrics": str(out_csv), "bootstrap": str(boot_csv), "detail": str(detail_csv), "n": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
