#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path("/path/to/project")
OUT = ROOT / "final paper submission"
ANALYSIS = ROOT / "paper/research/analyses/final_submission_bootstrap_2000"

TASKS = [
    {
        "task": "readmission30",
        "display": "Readmission30",
        "rows": ROOT / "final_result_afterconversation/readmission_step1_test2000/results/variant_b_merged2000_eval_rows.jsonl",
        "seed": 20260521,
    },
    {
        "task": "mortality30_2000plus",
        "display": "Mortality30 2000plus",
        "rows": ROOT / "paper/research/analyses/mortality30_2000plus_variantb_eval/variant_b_eval_rows.jsonl",
        "seed": 20260522,
    },
]

METHODS = [
    ("CLMBR-LR", "p_lr"),
    ("VariantB GPT", "p_gpt"),
    ("VariantB fused", "p_final"),
]


def read_rows(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]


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
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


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
    return float(np.mean((np.clip(score, 0.0, 1.0) - y) ** 2))


def best_f1(y: np.ndarray, score: np.ndarray) -> float:
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0
    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    ys = y[order]
    tp = np.cumsum(ys)
    # Thresholding at a score includes every case tied at that score.
    group_ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    pred_pos = group_ends + 1
    tp_at = tp[group_ends]
    fp_at = pred_pos - tp_at
    fn_at = n_pos - tp_at
    denom = 2 * tp_at + fp_at + fn_at
    f1 = np.divide(2 * tp_at, denom, out=np.zeros_like(tp_at, dtype=np.float64), where=denom > 0)
    return float(np.max(f1))


METRICS = {
    "AUROC": auc_rank,
    "AUPRC": average_precision,
    "Brier": brier,
    "BestF1": best_f1,
}


def summarize(vals: np.ndarray) -> dict[str, float]:
    return {
        "mean": float(np.nanmean(vals)),
        "ci_low": float(np.nanpercentile(vals, 2.5)),
        "ci_high": float(np.nanpercentile(vals, 97.5)),
    }


def fmt(x: float) -> str:
    return f"{x:.4f}"


def fmt_ci(point: float, lo: float, hi: float) -> str:
    return f"{point:.4f} [{lo:.4f}, {hi:.4f}]"


def bootstrap_task(task: dict, n_bootstrap: int = 5000) -> tuple[list[dict], list[dict]]:
    rows = read_rows(task["rows"])
    y = np.asarray([int(r["gold"]) for r in rows], dtype=np.int8)
    scores = {name: np.asarray([float(r[key]) for r in rows], dtype=np.float64) for name, key in METHODS}
    rng = np.random.default_rng(task["seed"])
    n = len(y)

    point = {
        method: {metric: fn(y, score) for metric, fn in METRICS.items()}
        for method, score in scores.items()
    }
    boot = {(method, metric): [] for method in scores for metric in METRICS}
    delta = {
        (method, metric): []
        for method in ("VariantB GPT", "VariantB fused")
        for metric in METRICS
    }

    for _ in range(n_bootstrap):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        vals: dict[tuple[str, str], float] = {}
        for method, score in scores.items():
            sb = score[idx]
            for metric, fn in METRICS.items():
                val = fn(yb, sb)
                vals[(method, metric)] = val
                boot[(method, metric)].append(val)
        for method in ("VariantB GPT", "VariantB fused"):
            for metric in METRICS:
                delta[(method, metric)].append(vals[(method, metric)] - vals[("CLMBR-LR", metric)])

    abs_rows: list[dict] = []
    delta_rows: list[dict] = []
    for method in scores:
        for metric in METRICS:
            s = summarize(np.asarray(boot[(method, metric)], dtype=np.float64))
            abs_rows.append(
                {
                    "task": task["task"],
                    "display": task["display"],
                    "comparison": "absolute",
                    "method": method,
                    "metric": metric,
                    "point": point[method][metric],
                    "n": n,
                    "positives": int(y.sum()),
                    "positive_rate": float(y.mean()),
                    **s,
                }
            )
    for method in ("VariantB GPT", "VariantB fused"):
        for metric in METRICS:
            d_point = point[method][metric] - point["CLMBR-LR"][metric]
            s = summarize(np.asarray(delta[(method, metric)], dtype=np.float64))
            delta_rows.append(
                {
                    "task": task["task"],
                    "display": task["display"],
                    "comparison": "delta_vs_CLMBR-LR",
                    "method": method,
                    "metric": metric,
                    "point": d_point,
                    "n": n,
                    "positives": int(y.sum()),
                    "positive_rate": float(y.mean()),
                    **s,
                }
            )
    return abs_rows, delta_rows


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = [
        "task",
        "display",
        "comparison",
        "method",
        "metric",
        "n",
        "positives",
        "positive_rate",
        "point",
        "mean",
        "ci_low",
        "ci_high",
    ]
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def table_for_task(rows: list[dict], task: str) -> str:
    by = {(r["method"], r["metric"]): r for r in rows if r["task"] == task and r["comparison"] == "absolute"}
    meta = next(r for r in rows if r["task"] == task and r["comparison"] == "absolute")
    lines = [
        f"### {meta['display']}",
        "",
        f"N={meta['n']}, positives={meta['positives']} ({meta['positive_rate']:.1%}); bootstrap n=5000.",
        "",
        "| Model | AUROC (95% CI) | AUPRC (95% CI) | Brier (95% CI) | BestF1 (95% CI) |",
        "|---|---:|---:|---:|---:|",
    ]
    for method, _ in METHODS:
        vals = []
        for metric in ("AUROC", "AUPRC", "Brier", "BestF1"):
            r = by[(method, metric)]
            vals.append(fmt_ci(r["point"], r["ci_low"], r["ci_high"]))
        lines.append(f"| {method} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def delta_table(rows: list[dict], task: str) -> str:
    subset = [r for r in rows if r["task"] == task and r["comparison"] == "delta_vs_CLMBR-LR"]
    by = {(r["method"], r["metric"]): r for r in subset}
    meta = subset[0]
    lines = [
        f"#### Delta vs CLMBR-LR: {meta['display']}",
        "",
        "| Model | ΔAUROC | ΔAUPRC | ΔBrier | ΔBestF1 |",
        "|---|---:|---:|---:|---:|",
    ]
    for method in ("VariantB GPT", "VariantB fused"):
        vals = []
        for metric in ("AUROC", "AUPRC", "Brier", "BestF1"):
            r = by[(method, metric)]
            vals.append(fmt_ci(r["point"], r["ci_low"], r["ci_high"]))
        lines.append(f"| {method} | " + " | ".join(vals) + " |")
    return "\n".join(lines)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    ANALYSIS.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict] = []
    for task in TASKS:
        abs_rows, delta_rows = bootstrap_task(task)
        all_rows.extend(abs_rows)
        all_rows.extend(delta_rows)

    write_csv(ANALYSIS / "variantb_2000_bootstrap_summary.csv", all_rows)
    (ANALYSIS / "variantb_2000_bootstrap_summary.json").write_text(
        json.dumps({"n_bootstrap": 5000, "rows": all_rows}, indent=2) + "\n",
        encoding="utf-8",
    )

    md = [
        "# Final Submission Results",
        "",
        "VariantB evaluation on the 2000-case readmission30 set and the mortality30 2000plus set.",
        "Values are point estimates with nonparametric bootstrap 95% confidence intervals.",
        "",
        table_for_task(all_rows, "readmission30"),
        "",
        delta_table(all_rows, "readmission30"),
        "",
        table_for_task(all_rows, "mortality30_2000plus"),
        "",
        delta_table(all_rows, "mortality30_2000plus"),
        "",
        "Source rows:",
        "- Readmission30: `final_result_afterconversation/readmission_step1_test2000/results/variant_b_merged2000_eval_rows.jsonl`",
        "- Mortality30 2000plus: `paper/research/analyses/mortality30_2000plus_variantb_eval/variant_b_eval_rows.jsonl`",
        "",
        "Bootstrap artifacts:",
        "- `paper/research/analyses/final_submission_bootstrap_2000/variantb_2000_bootstrap_summary.csv`",
        "- `paper/research/analyses/final_submission_bootstrap_2000/variantb_2000_bootstrap_summary.json`",
        "",
    ]
    (OUT / "result.md").write_text("\n".join(md), encoding="utf-8")
    print(json.dumps({"markdown": str(OUT / "result.md"), "csv": str(ANALYSIS / "variantb_2000_bootstrap_summary.csv")}, indent=2))


if __name__ == "__main__":
    main()
