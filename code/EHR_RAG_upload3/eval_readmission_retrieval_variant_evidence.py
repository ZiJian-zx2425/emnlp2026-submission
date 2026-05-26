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
VARIANTS = ["logit_calibrated", "contrastive_pair", "llm_select_top20", "similar_plus_anti"]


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
        if len(np.unique(y[idx])) < 2:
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


def parse_final(obj: dict[str, Any] | None) -> tuple[float, float, str]:
    if not isinstance(obj, dict):
        return 0.5, 1.0, ""
    try:
        p_gpt = float(obj.get("p_gpt"))
        w = float(obj.get("w"))
    except Exception:
        return 0.5, 1.0, str(obj)[:1000]
    return max(0.0, min(1.0, p_gpt)), max(0.0, min(1.0, w)), str(obj.get("reason", ""))[:1200]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "paper/research/analyses/readmission_retrieval_variant_evidence_500")
    p.add_argument("--n-bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260520)
    args = p.parse_args()

    prompt_meta: dict[tuple[str, int], dict[str, Any]] = {}
    for variant in VARIANTS:
        for r in read_jsonl(args.root / f"prompts/{variant}.final_prompts_test500.jsonl"):
            prompt_meta[(variant, int(r["index"]))] = r

    raw: dict[tuple[str, int], dict[str, Any]] = {}
    for variant in VARIANTS:
        for path in sorted((args.root / "raw" / "final" / variant).glob("*.jsonl")):
            for r in read_jsonl(path):
                raw[(variant, int(r["index"]))] = r

    indices = sorted(i for (v, i) in prompt_meta if v == VARIANTS[0])
    rows: list[dict[str, Any]] = []
    for idx in indices:
        base = prompt_meta[(VARIANTS[0], idx)]
        row: dict[str, Any] = {
            "index": idx,
            "gold": int(base["gold"]),
            "p_lr": float(base["p_lr"]),
        }
        for variant in VARIANTS:
            rec = raw.get((variant, idx))
            parsed = rec.get("parsed") if rec else None
            p_gpt, w, reason = parse_final(parsed)
            row[f"{variant}_p_gpt"] = p_gpt
            row[f"{variant}_w"] = w
            row[f"{variant}_p_final"] = w * row["p_lr"] + (1.0 - w) * p_gpt
            row[f"{variant}_reason"] = reason
            row[f"{variant}_parse_ok"] = int(isinstance(parsed, dict) and "p_gpt" in parsed and "w" in parsed)
        rows.append(row)

    y = np.asarray([r["gold"] for r in rows], dtype=int)
    p_lr = np.asarray([r["p_lr"] for r in rows], dtype=float)
    score_sets = {"CLMBR_LR": p_lr}
    for variant in VARIANTS:
        score_sets[f"{variant}_p_final"] = np.asarray([r[f"{variant}_p_final"] for r in rows], dtype=float)
        score_sets[f"{variant}_p_gpt_only"] = np.asarray([r[f"{variant}_p_gpt"] for r in rows], dtype=float)

    metric_rows = [{"method": name, **metrics(y, score)} for name, score in score_sets.items()]
    rng = np.random.default_rng(args.seed)
    bootstrap = {}
    for variant in VARIANTS:
        p_final = score_sets[f"{variant}_p_final"]
        bootstrap[f"{variant}_minus_CLMBR_LR"] = bootstrap_delta(y, p_final, p_lr, args.n_bootstrap, rng)
    for a in VARIANTS:
        for b in VARIANTS:
            if a >= b:
                continue
            bootstrap[f"{a}_minus_{b}"] = bootstrap_delta(y, score_sets[f"{a}_p_final"], score_sets[f"{b}_p_final"], args.n_bootstrap, rng)

    diagnostics = {}
    for variant in VARIANTS:
        w = np.asarray([r[f"{variant}_w"] for r in rows], dtype=float)
        diagnostics[variant] = {
            "parse_ok": int(sum(r[f"{variant}_parse_ok"] for r in rows)),
            "w_mean": float(w.mean()),
            "w_hist_0_0.2_0.4_0.6_0.8_1": np.histogram(w, bins=[0, 0.2, 0.4, 0.6, 0.8, 1.000001])[0].astype(int).tolist(),
            "corr_w_gold": pearson(w, y.astype(float)),
            "corr_w_p_lr": pearson(w, p_lr),
        }

    summary = {
        "experiment": "readmission_retrieval_variant_evidence_500",
        "n": int(len(y)),
        "pos": int(y.sum()),
        "formula": "p_final = w*p_lr + (1-w)*p_gpt",
        "metrics": metric_rows,
        "paired_bootstrap_ci95": bootstrap,
        "diagnostics": diagnostics,
    }
    out_dir = args.root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    with (out_dir / "readmission_retrieval_variant_detail.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)
    with (out_dir / "readmission_retrieval_variant_metrics.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(metric_rows[0].keys()))
        writer.writeheader()
        writer.writerows(metric_rows)
    (out_dir / "summary.readmission_retrieval_variant_evidence.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
