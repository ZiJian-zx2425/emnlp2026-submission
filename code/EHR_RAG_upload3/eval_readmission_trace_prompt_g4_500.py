#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--in-root", type=Path, required=True)
    p.add_argument("--arms", nargs="+", default=["A_top10", "B_top30"])
    p.add_argument("--out-name", default="readmission_trace_prompt_g4_500_metrics.csv")
    p.add_argument("--out-root", type=Path, default=None)
    return p.parse_args()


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


def load_rows(in_root: Path, arm: str) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((in_root / arm / "raw").glob("trace_prompt_residual_judge.shard_*of*.jsonl")):
        with path.open() as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return sorted(rows, key=lambda r: int(r["query_index"]))


def evaluate_residual(rows: list[dict[str, Any]], arm: str, out_rows: list[dict[str, Any]]) -> None:
    task = str(rows[0].get("task", "Readmission30d"))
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

        base_mag = supports_a * (vote_conf >= 0.4).astype(float)
        score_sets[f"{ch}_vote_soft"] = score(lr, vote_dir, base_mag)

        for up_w in [1.25, 1.50, 2.00]:
            mag = np.where(vote_dir > 0, base_mag * up_w, base_mag)
            score_sets[f"{ch}_vote_soft_up{up_w:.2f}"] = score(lr, vote_dir, mag)

        for down_thr in [0.50, 0.60, 0.70, 0.80]:
            keep = ~((vote_dir < 0) & (supports_a < down_thr))
            score_sets[f"{ch}_vote_soft_downthr{down_thr:.2f}"] = score(lr, vote_dir, base_mag * keep.astype(float))

        for down_thr in [0.60, 0.70]:
            for up_w in [1.50, 2.00]:
                keep = ~((vote_dir < 0) & (supports_a < down_thr))
                mag = base_mag * keep.astype(float)
                mag = np.where(vote_dir > 0, mag * up_w, mag)
                score_sets[f"{ch}_vote_soft_balanced_up{up_w:.2f}_downthr{down_thr:.2f}"] = score(lr, vote_dir, mag)

        for margin in [0.10, 0.20, 0.30]:
            direction = np.where((vote_dir < 0) & ((pos_a - neg_a) >= margin), 0.0, vote_dir)
            score_sets[f"{ch}_pos_channel_override_m{margin:.2f}"] = score(lr, direction, base_mag)

        for up_w in [1.50, 2.00]:
            for down_w in [0.50, 0.75]:
                mag = np.where(dirs_a > 0, mags_a * up_w, mags_a)
                mag = np.where(dirs_a < 0, mag * down_w, mag)
                score_sets[f"{ch}_direct_asym_up{up_w:.2f}_down{down_w:.2f}"] = score(lr, dirs_a, mag)

    for name, s in score_sets.items():
        m = metrics(y, s)
        out_rows.append({
            "task": task,
            "arm": arm,
            "mode": "residual",
            "method": name,
            "n": len(y),
            "pos": int(y.sum()),
            **m,
            "delta_auroc_vs_lr": m["auroc"] - base["auroc"],
            "delta_auprc_vs_lr": m["auprc"] - base["auprc"],
            "delta_brier_vs_lr": m["brier"] - base["brier"],
        })


def evaluate_probability(rows: list[dict[str, Any]], arm: str, out_rows: list[dict[str, Any]]) -> None:
    task = str(rows[0].get("task", "Readmission30d"))
    y = np.asarray([int(r["gold"]) for r in rows], dtype=int)
    lr = np.asarray([float(r["q_lr_prob"]) for r in rows], dtype=float)
    llm = np.asarray([float(r.get("llm_prob", 0.5)) for r in rows], dtype=float)
    base = metrics(y, lr)
    for name, s in {"clmbr_lr": lr, "llm_prob": llm}.items():
        m = metrics(y, s)
        out_rows.append({
            "task": task,
            "arm": arm,
            "mode": str(rows[0].get("mode", "prob")),
            "method": name,
            "n": len(y),
            "pos": int(y.sum()),
            **m,
            "delta_auroc_vs_lr": m["auroc"] - base["auroc"],
            "delta_auprc_vs_lr": m["auprc"] - base["auprc"],
            "delta_brier_vs_lr": m["brier"] - base["brier"],
        })


def main() -> None:
    args = parse_args()
    in_root = args.in_root if args.in_root.is_absolute() else Path.cwd() / args.in_root
    out_root = args.out_root or in_root
    out_rows: list[dict[str, Any]] = []
    for arm in args.arms:
        rows = load_rows(in_root, arm)
        if not rows:
            continue
        mode = str(rows[0].get("mode", "residual"))
        if mode == "residual":
            evaluate_residual(rows, arm, out_rows)
        else:
            evaluate_probability(rows, arm, out_rows)

    if not out_rows:
        raise RuntimeError("No rows found for provided root/arms")

    out_root.mkdir(parents=True, exist_ok=True)
    out_path = out_root / args.out_name
    with out_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(out_path)
    # print top candidates
    for r in sorted(out_rows, key=lambda x: x["delta_auprc_vs_lr"], reverse=True)[:40]:
        print("{}|{}|{}|{:.4f}|{:.4f}|{:.4f}|{:.4f}|{:+.4f}|{:+.4f}|{:+.4f}".format(
            r["mode"],
            r.get("arm", ""),
            r["method"],
            r["auroc"],
            r["auprc"],
            r["f1"],
            r["brier"],
            r["delta_auroc_vs_lr"],
            r["delta_auprc_vs_lr"],
            r["delta_brier_vs_lr"],
        ))


if __name__ == "__main__":
    main()
