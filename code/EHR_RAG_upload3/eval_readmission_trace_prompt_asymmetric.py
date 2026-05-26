#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


ROOT = Path("/path/to/project")
IN_ROOT = ROOT / "paper/research/analyses/readmission_trace_prompt_residual_v1"
OUT = IN_ROOT / "readmission_trace_prompt_asymmetric_metrics.csv"


def load_rows(arm: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((IN_ROOT / arm / "raw").glob("trace_prompt_residual_judge.shard_*of*.jsonl")):
        rows.extend(json.loads(line) for line in path.open() if line.strip())
    return sorted(rows, key=lambda r: int(r["query_index"]))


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


def score(lr: np.ndarray, direction: np.ndarray, mag: np.ndarray) -> np.ndarray:
    return sigmoid(logit(lr) + direction * mag)


def main() -> None:
    all_rows: list[dict[str, Any]] = []
    for arm in ["A_top10", "B_top30"]:
        rows = load_rows(arm)
        y = np.asarray([int(r["gold"]) for r in rows], dtype=int)
        lr = np.asarray([float(r["q_lr_prob"]) for r in rows], dtype=float)
        vote = np.asarray([float(r["vote"]) for r in rows], dtype=float)
        vote_conf = np.abs(vote - 0.5) * 2.0
        vote_dir = np.sign(vote - lr)
        base = metrics(y, lr)
        score_sets: dict[str, np.ndarray] = {"clmbr_lr": lr}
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

            # Existing best family: vote direction, LLM support as soft strength.
            base_mag = supports_a * (vote_conf >= 0.4).astype(float)
            score_sets[f"{ch}_vote_soft"] = score(lr, vote_dir, base_mag)

            for up_w in [1.25, 1.50, 2.00]:
                mag = base_mag.copy()
                mag = np.where(vote_dir > 0, mag * up_w, mag)
                score_sets[f"{ch}_vote_soft_up{up_w:.2f}"] = score(lr, vote_dir, mag)

            for down_thr in [0.50, 0.60, 0.70, 0.80]:
                direction = vote_dir.copy()
                keep = np.ones(len(direction), dtype=bool)
                keep &= ~((direction < 0) & (supports_a < down_thr))
                score_sets[f"{ch}_vote_soft_downthr{down_thr:.2f}"] = score(lr, direction, base_mag * keep.astype(float))

            for down_thr in [0.60, 0.70]:
                for up_w in [1.50, 2.00]:
                    direction = vote_dir.copy()
                    keep = ~((direction < 0) & (supports_a < down_thr))
                    mag = base_mag * keep.astype(float)
                    mag = np.where(direction > 0, mag * up_w, mag)
                    score_sets[f"{ch}_vote_soft_balanced_up{up_w:.2f}_downthr{down_thr:.2f}"] = score(lr, direction, mag)

            # Positive channel override: if positive evidence is much stronger, prevent a decrease.
            for margin in [0.10, 0.20, 0.30]:
                direction = vote_dir.copy()
                direction = np.where((direction < 0) & ((pos_a - neg_a) >= margin), 0.0, direction)
                score_sets[f"{ch}_pos_channel_override_m{margin:.2f}"] = score(lr, direction, base_mag)

            # Direct LLM direction, but asymmetrically down-weight decreases and boost increases.
            direct_mag = mags_a.copy()
            for up_w in [1.50, 2.00]:
                for down_w in [0.50, 0.75]:
                    mag = np.where(dirs_a > 0, direct_mag * up_w, direct_mag)
                    mag = np.where(dirs_a < 0, mag * down_w, mag)
                    score_sets[f"{ch}_direct_asym_up{up_w:.2f}_down{down_w:.2f}"] = score(lr, dirs_a, mag)

        for name, s in score_sets.items():
            m = metrics(y, s)
            all_rows.append({
                "task": "Readmission30d",
                "arm": arm,
                "method": name,
                "n": len(y),
                "pos": int(y.sum()),
                **m,
                "delta_auroc_vs_lr": m["auroc"] - base["auroc"],
                "delta_auprc_vs_lr": m["auprc"] - base["auprc"],
                "delta_brier_vs_lr": m["brier"] - base["brier"],
            })
    all_rows.sort(key=lambda r: (r["delta_auprc_vs_lr"], -r["delta_brier_vs_lr"]), reverse=True)
    with OUT.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(all_rows[0].keys()))
        w.writeheader()
        w.writerows(all_rows)
    print(OUT)
    print("arm|method|AUROC|AUPRC|F1|Brier|dAUROC|dAUPRC|dBrier")
    for r in all_rows[:30]:
        print("|".join([
            r["arm"],
            r["method"],
            f"{r['auroc']:.4f}",
            f"{r['auprc']:.4f}",
            f"{r['f1']:.4f}",
            f"{r['brier']:.4f}",
            f"{r['delta_auroc_vs_lr']:+.4f}",
            f"{r['delta_auprc_vs_lr']:+.4f}",
            f"{r['delta_brier_vs_lr']:+.4f}",
        ]))


if __name__ == "__main__":
    main()
