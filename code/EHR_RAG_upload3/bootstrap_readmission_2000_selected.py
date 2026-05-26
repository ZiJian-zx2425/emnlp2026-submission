#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


ROOT = Path("/path/to/project")
RES_ROOT = ROOT / "paper/research/analyses/readmission_trace_prompt_residual_2000_v1"
DOC_ROOT = ROOT / "paper/research/analyses/readmission_doc_verifier_2000_v2"
OUT_DIR = ROOT / "paper/research/analyses/readmission_2000_selected_bootstrap"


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


def load_residual_arm(arm: str) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((RES_ROOT / arm / "raw").glob("trace_prompt_residual_judge.shard_*of*.jsonl")):
        rows.extend(json.loads(line) for line in path.open() if line.strip())
    rows = sorted(rows, key=lambda r: int(r["query_index"]))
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
        for up_w in [1.25, 1.50, 2.00]:
            mag = np.where(vote_dir > 0, base_mag * up_w, base_mag)
            out[f"{ch}_vote_soft_up{up_w:.2f}"] = score(lr, vote_dir, mag)
        for down_thr in [0.50, 0.60, 0.70, 0.80]:
            keep = ~((vote_dir < 0) & (supports_a < down_thr))
            out[f"{ch}_vote_soft_downthr{down_thr:.2f}"] = score(lr, vote_dir, base_mag * keep.astype(float))
        for down_thr in [0.60, 0.70]:
            for up_w in [1.50, 2.00]:
                keep = ~((vote_dir < 0) & (supports_a < down_thr))
                mag = base_mag * keep.astype(float)
                mag = np.where(vote_dir > 0, mag * up_w, mag)
                out[f"{ch}_vote_soft_balanced_up{up_w:.2f}_downthr{down_thr:.2f}"] = score(lr, vote_dir, mag)
        for margin in [0.10, 0.20, 0.30]:
            direction = np.where((vote_dir < 0) & ((pos_a - neg_a) >= margin), 0.0, vote_dir)
            out[f"{ch}_pos_channel_override_m{margin:.2f}"] = score(lr, direction, base_mag)
        for up_w in [1.50, 2.00]:
            for down_w in [0.50, 0.75]:
                mag = np.where(dirs_a > 0, mags_a * up_w, mags_a)
                mag = np.where(dirs_a < 0, mag * down_w, mag)
                out[f"{ch}_direct_asym_up{up_w:.2f}_down{down_w:.2f}"] = score(lr, dirs_a, mag)
    return y, lr, out


def load_doc_verifier() -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    rows: list[dict[str, Any]] = []
    for path in sorted((DOC_ROOT / "raw").glob("doc_verifier_v2.shard_*of*.jsonl")):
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
    return y, lr, {
        "verifier_direct": score(lr, direction, strength * conf),
        "verifier_direct_docact": score(lr, direction, strength * conf * doc_act),
        "verifier_vote_soft_docact": score(lr, vote_dir, doc_act * (vote_conf >= 0.4).astype(float)),
        "verifier_pos_channel_override": score(
            lr,
            np.where((vote_dir < 0) & ((pos - neg) >= 0.2), 0.0, vote_dir),
            doc_act * (vote_conf >= 0.4).astype(float),
        ),
    }


def bootstrap(y: np.ndarray, base: np.ndarray, cand: np.ndarray, metric: str, seed: int, n_boot: int) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            continue
        vals.append(metrics(yb, cand[idx])[metric] - metrics(yb, base[idx])[metric])
    arr = np.asarray(vals, dtype=float)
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
    n_boot = 5000
    candidates = [
        ("residual", "B_top30_2000", "attr_only_direct_asym_up2.00_down0.75"),
        ("residual", "B_top30_2000", "attr_only_direct_asym_up2.00_down0.50"),
        ("residual", "B_top30_2000", "doc_only_vote_soft_balanced_up2.00_downthr0.60"),
        ("residual", "A_top10_2000", "doc_only_vote_soft_downthr0.50"),
        ("doc_verifier", "doc_verifier_2000", "verifier_direct"),
        ("doc_verifier", "doc_verifier_2000", "verifier_direct_docact"),
    ]
    rows: list[dict[str, Any]] = []
    cache: dict[tuple[str, str], tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]] = {}
    for i, (family, arm, method) in enumerate(candidates):
        key = (family, arm)
        if key not in cache:
            cache[key] = load_doc_verifier() if family == "doc_verifier" else load_residual_arm(arm)
        y, lr, scores = cache[key]
        cand = scores[method]
        base_m = metrics(y, lr)
        cand_m = metrics(y, cand)
        for j, metric in enumerate(["auroc", "auprc", "f1", "brier"]):
            rows.append({
                "task": "Readmission30d",
                "family": family,
                "arm": arm,
                "method": method,
                "metric": metric,
                "baseline": base_m[metric],
                "candidate": cand_m[metric],
                **bootstrap(y, lr, cand, metric, seed=20260518 + i * 101 + j * 17, n_boot=n_boot),
            })
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    out = OUT_DIR / "bootstrap_selected_vs_clmbr_lr.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    print(out)


if __name__ == "__main__":
    main()
