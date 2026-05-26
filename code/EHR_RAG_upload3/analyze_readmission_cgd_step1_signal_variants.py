#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path("/path/to/project")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def ci(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return float(lo), float(hi)


def mass(items: list[dict[str, Any]]) -> float:
    total = 0.0
    for item in items:
        try:
            total += float(item.get("trajectory_similarity_strength", 0.0))
        except Exception:
            pass
    return total


def mean_strength(items: list[dict[str, Any]]) -> float:
    vals = []
    for item in items:
        try:
            vals.append(float(item.get("trajectory_similarity_strength", 0.0)))
        except Exception:
            pass
    return float(np.mean(vals)) if vals else 0.0


def orient_for_gold(name: str, x: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, str]:
    au = float(roc_auc_score(y, x))
    if au < 0.5:
        return -x, f"negated_{name}"
    return x, name


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "paper/research/analyses/readmission_cgd_twostep_500")
    p.add_argument("--n-bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260519)
    args = p.parse_args()

    records = read_jsonl(args.root / "results/step1_readmission_500.jsonl")
    rows = []
    for r in records:
        step1 = r["step1_json"]
        toward = step1.get("evidence_toward_readmission") or []
        against = step1.get("evidence_against_readmission") or []
        pos_mass = mass(toward)
        neg_mass = mass(against)
        e_sumdiff = pos_mass - neg_mass
        e_norm_diff = e_sumdiff / (pos_mass + neg_mass + 1e-12)
        pos_mean = mean_strength(toward)
        neg_mean = mean_strength(against)
        e_mean_diff = pos_mean - neg_mean
        n_toward = len(toward)
        n_against = len(against)
        n_diff_against_minus_toward = n_against - n_toward
        rows.append(
            {
                "index": int(r["index"]),
                "gold": int(r["gold"]),
                "p_lr": float(r["p_lr"]),
                "pos_mass": pos_mass,
                "neg_mass": neg_mass,
                "e_sumdiff": e_sumdiff,
                "e_norm_diff": e_norm_diff,
                "pos_mean_strength": pos_mean,
                "neg_mean_strength": neg_mean,
                "e_mean_diff": e_mean_diff,
                "n_toward": n_toward,
                "n_against": n_against,
                "n_diff_against_minus_toward": n_diff_against_minus_toward,
            }
        )

    y = np.asarray([r["gold"] for r in rows], dtype=int)
    p_lr = np.asarray([r["p_lr"] for r in rows], dtype=float)
    signals = {
        "e_sumdiff": np.asarray([r["e_sumdiff"] for r in rows], dtype=float),
        "e_norm_diff": np.asarray([r["e_norm_diff"] for r in rows], dtype=float),
        "e_mean_diff": np.asarray([r["e_mean_diff"] for r in rows], dtype=float),
        "pos_mass": np.asarray([r["pos_mass"] for r in rows], dtype=float),
        "neg_mass": np.asarray([r["neg_mass"] for r in rows], dtype=float),
        "n_against_minus_toward": np.asarray([r["n_diff_against_minus_toward"] for r in rows], dtype=float),
        "n_toward": np.asarray([r["n_toward"] for r in rows], dtype=float),
        "n_against": np.asarray([r["n_against"] for r in rows], dtype=float),
        "pos_mean_strength": np.asarray([r["pos_mean_strength"] for r in rows], dtype=float),
        "neg_mean_strength": np.asarray([r["neg_mean_strength"] for r in rows], dtype=float),
    }

    rng = np.random.default_rng(args.seed)
    n = len(y)
    signal_rows = []
    for name, x in signals.items():
        oriented, oriented_name = orient_for_gold(name, x, y)
        boot_corr_lr = []
        boot_corr_gold = []
        boot_auroc = []
        boot_auprc = []
        for _ in range(args.n_bootstrap):
            idx = rng.integers(0, n, size=n)
            if len(set(y[idx].tolist())) < 2:
                continue
            boot_corr_lr.append(pearson(x[idx], p_lr[idx]))
            boot_corr_gold.append(pearson(x[idx], y[idx]))
            boot_auroc.append(float(roc_auc_score(y[idx], oriented[idx])))
            boot_auprc.append(float(average_precision_score(y[idx], oriented[idx])))
        auroc_raw = float(roc_auc_score(y, x))
        auprc_raw = float(average_precision_score(y, x))
        auroc_oriented = float(roc_auc_score(y, oriented))
        auprc_oriented = float(average_precision_score(y, oriented))
        signal_rows.append(
            {
                "signal": name,
                "corr_with_p_lr": pearson(x, p_lr),
                "corr_with_p_lr_ci95_low": ci(boot_corr_lr)[0],
                "corr_with_p_lr_ci95_high": ci(boot_corr_lr)[1],
                "corr_with_gold": pearson(x, y),
                "corr_with_gold_ci95_low": ci(boot_corr_gold)[0],
                "corr_with_gold_ci95_high": ci(boot_corr_gold)[1],
                "auroc_raw_for_gold": auroc_raw,
                "auprc_raw_for_gold": auprc_raw,
                "oriented_signal": oriented_name,
                "auroc_oriented_for_gold": auroc_oriented,
                "auroc_oriented_ci95_low": ci(boot_auroc)[0],
                "auroc_oriented_ci95_high": ci(boot_auroc)[1],
                "auprc_oriented_for_gold": auprc_oriented,
                "auprc_oriented_ci95_low": ci(boot_auprc)[0],
                "auprc_oriented_ci95_high": ci(boot_auprc)[1],
                "pass_decoupling_ci_upper_lt_0_80": bool(ci(boot_corr_lr)[1] < 0.80),
                "beats_vote_auroc_0_6196": bool(auroc_oriented > 0.619631820119352),
            }
        )

    signal_rows.sort(key=lambda r: (r["auroc_oriented_for_gold"], -abs(r["corr_with_p_lr"])), reverse=True)
    out_dir = args.root / "results"
    detail_path = out_dir / "step1_signal_variants_detail.csv"
    with detail_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    summary_path = out_dir / "step1_signal_variants_summary.csv"
    with summary_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(signal_rows[0].keys()))
        writer.writeheader()
        writer.writerows(signal_rows)

    e_norm = next(r for r in signal_rows if r["signal"] == "e_norm_diff")
    count_diff = next(r for r in signal_rows if r["signal"] == "n_against_minus_toward")
    viable = [
        r for r in signal_rows
        if r["pass_decoupling_ci_upper_lt_0_80"] and r["auroc_oriented_for_gold"] > 0.619631820119352
    ]
    summary = {
        "n": int(n),
        "pos": int(y.sum()),
        "validation_1_e_norm_diff": e_norm,
        "validation_2_count_signal": count_diff,
        "validation_3_all_signals_sorted": signal_rows,
        "signals_passing_both_decoupled_and_vote_auroc": viable,
        "interpretation_flags": {
            "e_norm_decoupled_ci_upper_lt_0_80": bool(e_norm["pass_decoupling_ci_upper_lt_0_80"]),
            "e_norm_corr_jumps_to_0_6_plus": bool(abs(e_norm["corr_with_p_lr"]) >= 0.60),
            "any_signal_beats_vote_and_decoupled": bool(viable),
        },
    }
    (out_dir / "summary.step1_signal_variants.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
