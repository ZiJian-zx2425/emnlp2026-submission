#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

from eval_readmission_trace_prompt_asymmetric import IN_ROOT, load_rows, logit, metrics, score, sign


OUT_DIR = IN_ROOT / "bootstrap_asymmetric"
CANDIDATES = [
    ("A_top10", "attr_only_pos_channel_override_m0.20"),
    ("A_top10", "attr_only_pos_channel_override_m0.10"),
    ("A_top10", "attr_doc_interaction_pos_channel_override_m0.20"),
    ("A_top10", "doc_only_pos_channel_override_m0.20"),
    ("A_top10", "attr_only_vote_soft"),
    ("B_top30", "attr_only_direct_asym_up2.00_down0.50"),
]


def build_scores(arm: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    rows = load_rows(arm)
    y = np.asarray([int(r["gold"]) for r in rows], dtype=int)
    lr = np.asarray([float(r["q_lr_prob"]) for r in rows], dtype=float)
    vote = np.asarray([float(r["vote"]) for r in rows], dtype=float)
    vote_conf = np.abs(vote - 0.5) * 2.0
    vote_dir = np.sign(vote - lr)
    out: dict[str, np.ndarray] = {"clmbr_lr": lr}
    for ch in ["attr_only", "doc_only", "attr_doc_interaction"]:
        dirs = []
        supports = []
        mags = []
        pos_ch = []
        neg_ch = []
        for r in rows:
            dec = r.get("decision") or {}
            rec = dec.get(ch) or {}
            dirs.append(sign(str(rec.get("direction", "no_change"))))
            supports.append(float(rec.get("support", 0.0)))
            mags.append(float(rec.get("strength", 0.0)) * float(rec.get("confidence", 0.0)))
            pos_ch.append(float(dec.get("positive_channel_strength", 0.0)))
            neg_ch.append(float(dec.get("negative_channel_strength", 0.0)))
        dirs_a = np.asarray(dirs, dtype=float)
        supports_a = np.asarray(supports, dtype=float)
        mags_a = np.asarray(mags, dtype=float)
        pos_a = np.asarray(pos_ch, dtype=float)
        neg_a = np.asarray(neg_ch, dtype=float)
        base_mag = supports_a * (vote_conf >= 0.4).astype(float)
        out[f"{ch}_vote_soft"] = score(lr, vote_dir, base_mag)
        for margin in [0.10, 0.20, 0.30]:
            direction = vote_dir.copy()
            direction = np.where((direction < 0) & ((pos_a - neg_a) >= margin), 0.0, direction)
            out[f"{ch}_pos_channel_override_m{margin:.2f}"] = score(lr, direction, base_mag)
        for up_w in [1.50, 2.00]:
            for down_w in [0.50, 0.75]:
                mag = np.where(dirs_a > 0, mags_a * up_w, mags_a)
                mag = np.where(dirs_a < 0, mag * down_w, mag)
                out[f"{ch}_direct_asym_up{up_w:.2f}_down{down_w:.2f}"] = score(lr, dirs_a, mag)
    return y, lr, out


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
    if obs >= 0:
        p = 2 * min(float(np.mean(arr <= 0)), float(np.mean(arr >= 0)))
    else:
        p = 2 * min(float(np.mean(arr >= 0)), float(np.mean(arr <= 0)))
    return {
        "delta": float(obs),
        "ci_lo": float(np.percentile(arr, 2.5)),
        "ci_hi": float(np.percentile(arr, 97.5)),
        "p_two_sided": min(1.0, p),
        "n_boot": int(len(arr)),
    }


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    rows: list[dict[str, Any]] = []
    for i, (arm, method) in enumerate(CANDIDATES):
        y, lr, scores = build_scores(arm)
        cand = scores[method]
        base_m = metrics(y, lr)
        cand_m = metrics(y, cand)
        for metric in ["auroc", "auprc", "f1", "brier"]:
            b = bootstrap(y, lr, cand, metric, seed=20260517 + i * 17)
            rows.append({
                "task": "Readmission30d",
                "arm": arm,
                "method": method,
                "metric": metric,
                "baseline": base_m[metric],
                "candidate": cand_m[metric],
                **b,
            })
    out = OUT_DIR / "bootstrap_asymmetric_vs_clmbr_lr.csv"
    with out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
