#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


ROOT = Path("/path/to/project")


def logit(p: np.ndarray | float) -> np.ndarray:
    x = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    s = np.clip(np.asarray(s, dtype=float), 0, 1)
    pred = (s >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "brier": float(brier_score_loss(y, s)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "mean_score": float(s.mean()),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "paper/research/analyses/readmission_dde_500")
    args = p.parse_args()

    prompt_path = args.root / "prompts/prompts_test500.jsonl"
    prompts = {int(json.loads(line)["index"]): json.loads(line) for line in prompt_path.open() if line.strip()}
    raw_by_idx: dict[int, dict[str, Any]] = {}
    for path in sorted((args.root / "raw").glob("raw.shard_*of10.jsonl")):
        for line in path.open():
            if line.strip():
                r = json.loads(line)
                raw_by_idx[int(r["index"])] = r

    rows = []
    parse_counts = {"parsed": 0, "missing": 0, "parse_failed": 0}
    for idx in sorted(prompts):
        p_row = prompts[idx]
        raw = raw_by_idx.get(idx)
        parsed = (raw or {}).get("parsed") if raw else None
        if parsed is None:
            parse_counts["missing" if raw is None else "parse_failed"] += 1
            sh, sl, su = 0.0, 0.0, 1.0
            direction = "missing" if raw is None else "parse_failed"
        else:
            parse_counts["parsed"] += 1
            sh = float(parsed["support_higher"])
            sl = float(parsed["support_lower"])
            su = float(parsed["insufficient"])
            direction = str(parsed.get("direction", ""))
        rows.append(
            {
                "index": idx,
                "gold": int(p_row["gold"]),
                "q_lr_prob": float(p_row["q_lr_prob"]),
                "q_lr_logit": float(p_row["q_lr_logit"]),
                "neighbor_vote": float(np.mean([int(x) for x in p_row["neighbor_outcome"]])),
                "neighbor_lr_mean": float(np.mean([float(x) for x in p_row["neighbor_lr_prob"]])),
                "support_higher": sh,
                "support_lower": sl,
                "insufficient": su,
                "direction": direction,
                "d": sh - sl,
                "gate": 1.0 - su,
            }
        )

    y = np.asarray([r["gold"] for r in rows], dtype=int)
    lr = np.asarray([r["q_lr_prob"] for r in rows], dtype=float)
    d = np.asarray([r["d"] for r in rows], dtype=float)
    gate = np.asarray([r["gate"] for r in rows], dtype=float)
    residual = y - lr

    metric_rows = []
    score_sets = {
        "clmbr_lr": lr,
        "dde_direction_d_as_score": (d + 1.0) / 2.0,
        "dde_gated_direction_as_score": (d * gate + 1.0) / 2.0,
        "embedding_neighbor_vote_top5": np.asarray([r["neighbor_vote"] for r in rows], dtype=float),
        "embedding_neighbor_lr_mean_top5": np.asarray([r["neighbor_lr_mean"] for r in rows], dtype=float),
    }
    for lam in np.linspace(-1.0, 1.0, 81):
        score_sets[f"dde_residual_lambda{lam:.3f}"] = sigmoid(logit(lr) + lam * d)
        score_sets[f"dde_gated_residual_lambda{lam:.3f}"] = sigmoid(logit(lr) + lam * d * gate)

    base = metrics(y, lr)
    for name, score in score_sets.items():
        m = metrics(y, score)
        metric_rows.append(
            {
                "method": name,
                "n": len(y),
                "pos": int(y.sum()),
                **m,
                "delta_auroc_vs_lr": m["auroc"] - base["auroc"],
                "delta_auprc_vs_lr": m["auprc"] - base["auprc"],
                "delta_brier_vs_lr": m["brier"] - base["brier"],
                "delta_f1_vs_lr": m["f1"] - base["f1"],
            }
        )
    metric_rows.sort(key=lambda r: (r["delta_auprc_vs_lr"], -r["brier"]), reverse=True)

    corr_rows = []
    for name, sig in {
        "d_support_higher_minus_lower": d,
        "gate_1_minus_insufficient": gate,
        "gated_d": d * gate,
    }.items():
        corr_rows.append(
            {
                "signal": name,
                "corr_with_lr_prob": float(np.corrcoef(sig, lr)[0, 1]),
                "corr_with_lr_conf": float(np.corrcoef(sig, np.abs(lr - 0.5))[0, 1]),
                "corr_with_gold": float(np.corrcoef(sig, y)[0, 1]),
                "corr_with_lr_residual_y_minus_p": float(np.corrcoef(sig, residual)[0, 1]),
                "auroc_for_gold": float(roc_auc_score(y, sig)),
                "auprc_for_gold": float(average_precision_score(y, sig)),
            }
        )

    args.root.joinpath("results").mkdir(parents=True, exist_ok=True)
    for path, out_rows in [
        (args.root / "results/readmission_dde_metrics.csv", metric_rows),
        (args.root / "results/readmission_dde_signal_correlations.csv", corr_rows),
    ]:
        with path.open("w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            w.writeheader()
            w.writerows(out_rows)

    detail_path = args.root / "results/readmission_dde_detail.csv"
    with detail_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    summary = {
        "experiment": "readmission_dde",
        "n": int(len(y)),
        "pos": int(y.sum()),
        "parse_counts": parse_counts,
        "top_metrics": metric_rows[:10],
        "signal_correlations": corr_rows,
    }
    (args.root / "results/summary.readmission_dde.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
