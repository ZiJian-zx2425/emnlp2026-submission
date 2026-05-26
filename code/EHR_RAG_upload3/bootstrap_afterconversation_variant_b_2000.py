#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Callable

import numpy as np


ROOT = Path("/path/to/project")
RESULTS = ROOT / "final_result_afterconversation/readmission_step1_test2000/results"


def read_rows(path: Path) -> list[dict]:
    rows = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def auc_rank(y: np.ndarray, score: np.ndarray) -> float:
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=np.float64)
    i = 0
    while i < len(score):
        j = i + 1
        while j < len(score) and score[order[j]] == score[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    ys = y[order]
    tp = np.cumsum(ys)
    precision = tp / (np.arange(len(ys)) + 1)
    return float((precision * ys).sum() / n_pos)


def brier(y: np.ndarray, score: np.ndarray) -> float:
    return float(np.mean((score - y) ** 2))


def binary_metrics(y: np.ndarray, pred: np.ndarray) -> dict[str, float]:
    tp = int(((pred == 1) & (y == 1)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    sens = tp / (tp + fn) if tp + fn else 0.0
    spec = tn / (tn + fp) if tn + fp else 0.0
    f1 = 2 * precision * sens / (precision + sens) if precision + sens else 0.0
    return {
        "ACC": (tp + tn) / len(y),
        "F1": f1,
        "Sens": sens,
        "Spec": spec,
        "Precision": precision,
    }


def best_f1(y: np.ndarray, score: np.ndarray) -> float:
    best = 0.0
    for t in np.unique(score):
        m = binary_metrics(y, (score >= t).astype(np.int8))
        if m["F1"] > best:
            best = m["F1"]
    return float(best)


METRICS: dict[str, Callable[[np.ndarray, np.ndarray], float]] = {
    "AUROC": auc_rank,
    "AUPRC": average_precision,
    "Brier": brier,
    "BestF1": best_f1,
}


def summarize(values: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.nanmean(values)),
        "ci_low": float(np.nanpercentile(values, 2.5)),
        "ci_high": float(np.nanpercentile(values, 97.5)),
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--rows", type=Path, default=RESULTS / "variant_b_merged2000_eval_rows.jsonl")
    p.add_argument("--out-dir", type=Path, default=RESULTS / "bootstrap_variant_b_2000")
    p.add_argument("--n-bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260520)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    rows = read_rows(args.rows)
    y = np.asarray([int(r["gold"]) for r in rows], dtype=np.int8)
    scores = {
        "CLMBR-LR": np.asarray([float(r["p_lr"]) for r in rows], dtype=np.float64),
        "VariantB_p_gpt": np.asarray([float(r["p_gpt"]) for r in rows], dtype=np.float64),
        "VariantB_p_final": np.asarray([float(r["p_final"]) for r in rows], dtype=np.float64),
    }
    rng = np.random.default_rng(args.seed)
    n = len(y)

    boot: dict[tuple[str, str], list[float]] = {(method, metric): [] for method in scores for metric in METRICS}
    delta: dict[tuple[str, str], list[float]] = {
        (method, metric): [] for method in ("VariantB_p_gpt", "VariantB_p_final") for metric in METRICS
    }

    for _ in range(args.n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        vals: dict[tuple[str, str], float] = {}
        for method, score in scores.items():
            sb = score[idx]
            for metric, fn in METRICS.items():
                vals[(method, metric)] = fn(yb, sb)
                boot[(method, metric)].append(vals[(method, metric)])
        for method in ("VariantB_p_gpt", "VariantB_p_final"):
            for metric in METRICS:
                delta[(method, metric)].append(vals[(method, metric)] - vals[("CLMBR-LR", metric)])

    point = {
        method: {metric: fn(y, score) for metric, fn in METRICS.items()}
        for method, score in scores.items()
    }
    summary_rows = []
    for method in scores:
        for metric in METRICS:
            s = summarize(np.asarray(boot[(method, metric)], dtype=np.float64))
            summary_rows.append(
                {
                    "comparison": "absolute",
                    "method": method,
                    "metric": metric,
                    "point": point[method][metric],
                    **s,
                }
            )
    for method in ("VariantB_p_gpt", "VariantB_p_final"):
        for metric in METRICS:
            d_point = point[method][metric] - point["CLMBR-LR"][metric]
            s = summarize(np.asarray(delta[(method, metric)], dtype=np.float64))
            summary_rows.append(
                {
                    "comparison": "delta_vs_CLMBR-LR",
                    "method": method,
                    "metric": metric,
                    "point": d_point,
                    **s,
                }
            )

    csv_path = args.out_dir / "variant_b_2000_bootstrap_ci.csv"
    with csv_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["comparison", "method", "metric", "point", "mean", "ci_low", "ci_high"],
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    json_path = args.out_dir / "variant_b_2000_bootstrap_ci.json"
    json_path.write_text(
        json.dumps(
            {
                "rows": str(args.rows),
                "n": n,
                "positives": int(y.sum()),
                "n_bootstrap": args.n_bootstrap,
                "seed": args.seed,
                "summary": summary_rows,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )
    print(json.dumps({"csv": str(csv_path), "json": str(json_path), "n": n}, indent=2), flush=True)


if __name__ == "__main__":
    main()
