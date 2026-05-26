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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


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


def ci(vals: list[float]) -> list[float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return [float("nan"), float("nan")]
    return [float(x) for x in np.percentile(arr, [2.5, 97.5])]


def bootstrap_delta(y: np.ndarray, a: np.ndarray, b: np.ndarray, n_boot: int, rng: np.random.Generator) -> dict[str, list[float]]:
    vals = {k: [] for k in ["auroc", "auprc", "brier", "f1"]}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(set(y[idx].tolist())) < 2:
            continue
        ma = metrics(y[idx], a[idx])
        mb = metrics(y[idx], b[idx])
        for k in vals:
            vals[k].append(float(ma[k] - mb[k]))
    return {k: ci(v) for k, v in vals.items()}


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "paper/research/analyses/readmission_evidence_weight_500")
    p.add_argument("--n-bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260519)
    args = p.parse_args()

    prompts = {}
    for arm in ["A", "B"]:
        for r in read_jsonl(args.root / f"prompts/arm_{arm}_prompts_test500.jsonl"):
            prompts[(arm, int(r["index"]))] = r
    raw = {}
    for arm in ["A", "B"]:
        for path in sorted((args.root / "raw").glob(f"arm_{arm}.raw.shard_*of10.jsonl")):
            for r in read_jsonl(path):
                raw[(arm, int(r["index"]))] = r

    rows = []
    parse_counts = {"A": {"parsed": 0, "missing": 0, "parse_failed": 0}, "B": {"parsed": 0, "missing": 0, "parse_failed": 0}}
    for idx in sorted({i for arm, i in prompts if arm == "A"}):
        rec: dict[str, Any] = {
            "index": idx,
            "gold": int(prompts[("A", idx)]["gold"]),
            "p_lr": float(prompts[("A", idx)]["p_lr"]),
        }
        for arm in ["A", "B"]:
            r = raw.get((arm, idx))
            parsed = (r or {}).get("parsed") if r else None
            if parsed is None:
                parse_counts[arm]["missing" if r is None else "parse_failed"] += 1
                p_gpt = 0.5
                w = 1.0
                reason = ""
            else:
                parse_counts[arm]["parsed"] += 1
                p_gpt = float(parsed["p_gpt"])
                w = float(parsed["w"])
                reason = str(parsed.get("reason", ""))
            p_final = w * rec["p_lr"] + (1.0 - w) * p_gpt
            rec[f"p_gpt_{arm}"] = p_gpt
            rec[f"w_{arm}"] = w
            rec[f"p_final_{arm}"] = p_final
            rec[f"reason_{arm}"] = reason
        rows.append(rec)

    y = np.asarray([r["gold"] for r in rows], dtype=int)
    p_lr = np.asarray([r["p_lr"] for r in rows], dtype=float)
    p_a = np.asarray([r["p_final_A"] for r in rows], dtype=float)
    p_b = np.asarray([r["p_final_B"] for r in rows], dtype=float)
    w_a = np.asarray([r["w_A"] for r in rows], dtype=float)
    w_b = np.asarray([r["w_B"] for r in rows], dtype=float)
    p_gpt_a = np.asarray([r["p_gpt_A"] for r in rows], dtype=float)
    p_gpt_b = np.asarray([r["p_gpt_B"] for r in rows], dtype=float)

    score_sets = {
        "CLMBR_LR": p_lr,
        "Arm_A_no_evidence_p_final": p_a,
        "Arm_B_with_step1_evidence_p_final": p_b,
        "Arm_A_p_gpt_only": p_gpt_a,
        "Arm_B_p_gpt_only": p_gpt_b,
    }
    metric_rows = []
    for name, score in score_sets.items():
        metric_rows.append({"method": name, **metrics(y, score)})

    rng = np.random.default_rng(args.seed)
    correct_lr = ((p_lr >= 0.5).astype(int) == y).astype(float)
    correct_a = ((p_a >= 0.5).astype(int) == y).astype(float)
    w_delta = w_b - w_a
    diagnostic = {
        "w_A_mean": float(w_a.mean()),
        "w_B_mean": float(w_b.mean()),
        "w_delta_mean_B_minus_A": float(w_delta.mean()),
        "w_A_hist_0_0.2_0.4_0.6_0.8_1": np.histogram(w_a, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.000001])[0].astype(int).tolist(),
        "w_B_hist_0_0.2_0.4_0.6_0.8_1": np.histogram(w_b, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.000001])[0].astype(int).tolist(),
        "corr_w_delta_gold": pearson(w_delta, y.astype(float)),
        "corr_w_delta_lr_correct": pearson(w_delta, correct_lr),
        "corr_w_delta_armA_correct": pearson(w_delta, correct_a),
    }
    summary = {
        "experiment": "readmission_evidence_weight_500",
        "n": int(len(y)),
        "pos": int(y.sum()),
        "formula": "p_final = w*p_lr + (1-w)*p_gpt",
        "parse_counts": parse_counts,
        "metrics": metric_rows,
        "paired_bootstrap_ci95": {
            "B_minus_A": bootstrap_delta(y, p_b, p_a, args.n_bootstrap, rng),
            "B_minus_CLMBR_LR": bootstrap_delta(y, p_b, p_lr, args.n_bootstrap, rng),
            "A_minus_CLMBR_LR": bootstrap_delta(y, p_a, p_lr, args.n_bootstrap, rng),
        },
        "diagnostics": diagnostic,
    }

    out_dir = args.root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "readmission_evidence_weight_detail.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "readmission_evidence_weight_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)
    (out_dir / "summary.readmission_evidence_weight.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
