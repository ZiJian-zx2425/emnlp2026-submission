#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


ROOT = Path("/path/to/project")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "paper/research/analyses/readmission_dde_500")
    p.add_argument("--n-bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260519)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    return p.parse_args()


def pearson(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.corrcoef(np.asarray(a, dtype=float), np.asarray(b, dtype=float))[0, 1])


def bootstrap_mean_delta(
    values: np.ndarray,
    group: np.ndarray,
    n_bootstrap: int,
    seed: int,
) -> tuple[float, float, float, float]:
    """Return mean(values[group=1]) - mean(values[group=0]) and percentile CI."""
    rng = np.random.default_rng(seed)
    values = np.asarray(values, dtype=float)
    group = np.asarray(group, dtype=int)
    obs = float(values[group == 1].mean() - values[group == 0].mean())
    vals = []
    n = len(values)
    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, n)
        g = group[idx]
        if g.sum() == 0 or g.sum() == len(g):
            continue
        v = values[idx]
        vals.append(float(v[g == 1].mean() - v[g == 0].mean()))
    arr = np.asarray(vals, dtype=float)
    if obs >= 0:
        bad_frac = float((arr <= 0).mean())
    else:
        bad_frac = float((arr >= 0).mean())
    return obs, float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)), bad_frac


def main() -> None:
    args = parse_args()
    detail_path = args.root / "results/readmission_dde_detail.csv"
    if not detail_path.exists():
        raise FileNotFoundError(detail_path)
    rows = list(csv.DictReader(detail_path.open()))
    y = np.asarray([int(r["gold"]) for r in rows], dtype=int)
    p_lr = np.asarray([float(r["q_lr_prob"]) for r in rows], dtype=float)
    d = np.asarray([float(r["d"]) for r in rows], dtype=float)
    gate = np.asarray([float(r["gate"]) for r in rows], dtype=float)
    insufficient = np.asarray([float(r["insufficient"]) for r in rows], dtype=float)
    residual = y - p_lr
    abs_residual = np.abs(residual)
    lr_pred = (p_lr >= 0.5).astype(int)
    lr_error = (lr_pred != y).astype(int)
    lr_abs_margin = np.abs(p_lr - 0.5)

    signal_rows = []
    for name, sig in {
        "insufficient": insufficient,
        "gate": gate,
        "d": d,
        "gated_d": d * gate,
    }.items():
        signal_rows.append(
            {
                "signal": name,
                "corr_with_abs_residual_abs_y_minus_p_lr": pearson(sig, abs_residual),
                "corr_with_lr_error_0_1": pearson(sig, lr_error),
                "corr_with_lr_correct_0_1": pearson(sig, 1 - lr_error),
                "corr_with_lr_abs_margin_abs_p_minus_0.5": pearson(sig, lr_abs_margin),
                "auroc_for_lr_error": float(roc_auc_score(lr_error, sig)),
                "auprc_for_lr_error": float(average_precision_score(lr_error, sig)),
                "mean_when_lr_error": float(sig[lr_error == 1].mean()),
                "mean_when_lr_correct": float(sig[lr_error == 0].mean()),
            }
        )

    group_signals = {
        "insufficient": insufficient,
        "gate": gate,
        "abs_d": np.abs(d),
        "abs_gated_d": np.abs(d * gate),
    }
    if args.num_shards < 1:
        raise ValueError("--num-shards must be >= 1")
    if not 0 <= args.shard_index < args.num_shards:
        raise ValueError("--shard-index must be in [0, --num-shards)")

    group_rows = []
    for j, (name, sig) in enumerate(group_signals.items()):
        if j % args.num_shards != args.shard_index:
            continue
        obs, lo, hi, bad = bootstrap_mean_delta(sig, lr_error, args.n_bootstrap, args.seed)
        group_rows.append(
            {
                "signal": name,
                "group": "lr_error_minus_lr_correct",
                "mean_lr_error": float(sig[lr_error == 1].mean()),
                "mean_lr_correct": float(sig[lr_error == 0].mean()),
                "delta_error_minus_correct": obs,
                "ci_lo": lo,
                "ci_hi": hi,
                "one_sided_bad_frac": bad,
                "n_bootstrap": args.n_bootstrap,
                "n_error": int(lr_error.sum()),
                "n_correct": int((1 - lr_error).sum()),
            }
        )

    out_dir = args.root / "results"
    group_path = out_dir / "readmission_dde_gate_error_group_bootstrap.csv"
    summary_path = out_dir / "summary.readmission_dde_gate_diagnostics.json"
    if args.num_shards > 1:
        group_path = out_dir / f"readmission_dde_gate_error_group_bootstrap.shard_{args.shard_index}of{args.num_shards}.csv"
        summary_path = out_dir / f"summary.readmission_dde_gate_diagnostics.shard_{args.shard_index}of{args.num_shards}.json"

    for path, out_rows in [
        (out_dir / "readmission_dde_gate_signal_diagnostics.csv", signal_rows),
        (group_path, group_rows),
    ]:
        if not out_rows:
            continue
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)

    summary = {
        "n": int(len(y)),
        "n_lr_error": int(lr_error.sum()),
        "n_lr_correct": int((1 - lr_error).sum()),
        "num_shards": int(args.num_shards),
        "shard_index": int(args.shard_index),
        "signal_diagnostics": signal_rows,
        "group_bootstrap": group_rows,
    }
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
