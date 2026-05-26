#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--name", nargs="+", required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--n-bootstrap", type=int, default=1000)
    p.add_argument("--seed", type=int, default=20260517)
    return p.parse_args()


def logit(p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return np.log(p / (1 - p))


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    return {
        "auroc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "auprc": float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "f1": float(f1_score(y, (s >= 0.5).astype(int), zero_division=0)),
        "brier": float(brier_score_loss(y, np.clip(s, 0, 1))),
    }


def safe_mean(xs: list[float]) -> float:
    return float(np.mean(xs)) if xs else 0.0


def safe_median(xs: list[float]) -> float:
    return float(np.median(xs)) if xs else 0.0


def row_features(r: dict[str, Any]) -> dict[str, float | int]:
    evs = list(r.get("selected_evidence") or [])
    y = int((r.get("query_meta") or {}).get("gold"))
    q_lr = float(r.get("q_lr_prob"))
    signed = [float(e.get("signed_trace_overlap", 0.0)) for e in evs]
    recent = [float(e.get("recent_trace_overlap", 0.0)) for e in evs]
    remote = [float(e.get("remote_trace_overlap", 0.0)) for e in evs]
    opp = [float(e.get("opposing_trace_overlap", 0.0)) for e in evs]
    score = [float(e.get("score", 0.0)) for e in evs]
    risk_delta = [float(e.get("abs_delta_lr", 0.0)) for e in evs]
    risk_prox = [float(e.get("risk_proximity", 0.0)) for e in evs]
    outcomes = [int(e.get("known_outcome", 0)) for e in evs]
    top5_outcomes = outcomes[:5]

    weights = []
    for e in evs:
        w = max(float(e.get("score", 0.0)), 0.0)
        w *= max(float(e.get("risk_proximity", 0.0)), 0.0)
        w *= max(1.0 - float(e.get("opposing_trace_overlap", 0.0)), 0.0)
        weights.append(w)
    if sum(weights) > 0:
        weighted_neighbor = float(np.average(outcomes, weights=np.asarray(weights)))
    else:
        weighted_neighbor = safe_mean([float(x) for x in outcomes])

    matched_pos: set[str] = set()
    matched_neg: set[str] = set()
    matched_recent: set[str] = set()
    for e in evs:
        matched_pos.update(str(x) for x in e.get("matched_positive_codes", []))
        matched_neg.update(str(x) for x in e.get("matched_negative_codes", []))
        matched_recent.update(str(x) for x in e.get("matched_recent_codes", []))

    def precision_same(k: int) -> float:
        vals = outcomes[:k]
        return safe_mean([float(x == y) for x in vals])

    def hit_same(k: int) -> int:
        return int(any(x == y for x in outcomes[:k]))

    def mrr_same(k: int) -> float:
        for i, x in enumerate(outcomes[:k], start=1):
            if x == y:
                return 1.0 / i
        return 0.0

    def ndcg_same(k: int) -> float:
        rel = np.asarray([float(x == y) for x in outcomes[:k]], dtype=np.float64)
        if len(rel) == 0:
            return 0.0
        discount = 1.0 / np.log2(np.arange(2, len(rel) + 2))
        dcg = float(np.sum(rel * discount))
        ideal_rel = np.sort(rel)[::-1]
        idcg = float(np.sum(ideal_rel * discount))
        return dcg / idcg if idcg > 0 else 0.0

    return {
        "y": y,
        "q_lr_prob": q_lr,
        "q_lr_logit": float(logit(np.asarray([q_lr]))[0]),
        "neighbor_unweighted": safe_mean([float(x) for x in outcomes]),
        "neighbor_weighted": weighted_neighbor,
        "positive_fraction": safe_mean([float(x) for x in outcomes]),
        "positive_fraction_at5": safe_mean([float(x) for x in top5_outcomes]),
        "has_positive": int(any(x == 1 for x in outcomes)),
        "has_negative": int(any(x == 0 for x in outcomes)),
        "has_contrast": int(any(x == 1 for x in outcomes) and any(x == 0 for x in outcomes)),
        "has_positive_at5": int(any(x == 1 for x in top5_outcomes)),
        "has_negative_at5": int(any(x == 0 for x in top5_outcomes)),
        "has_contrast_at5": int(any(x == 1 for x in top5_outcomes) and any(x == 0 for x in top5_outcomes)),
        "same_outcome_precision_at5": precision_same(5),
        "same_outcome_hit_at5": hit_same(5),
        "same_outcome_mrr_at5": mrr_same(5),
        "same_outcome_ndcg_at5": ndcg_same(5),
        "same_outcome_precision_all": precision_same(len(outcomes)),
        "same_outcome_hit_all": hit_same(len(outcomes)),
        "same_outcome_mrr_all": mrr_same(len(outcomes)),
        "same_outcome_ndcg_all": ndcg_same(len(outcomes)),
        "mean_score": safe_mean(score),
        "median_score": safe_median(score),
        "mean_signed": safe_mean(signed),
        "median_signed": safe_median(signed),
        "mean_recent": safe_mean(recent),
        "median_recent": safe_median(recent),
        "mean_remote": safe_mean(remote),
        "median_remote": safe_median(remote),
        "mean_opposing": safe_mean(opp),
        "median_opposing": safe_median(opp),
        "mean_risk_delta": safe_mean(risk_delta),
        "median_risk_delta": safe_median(risk_delta),
        "mean_risk_proximity": safe_mean(risk_prox),
        "n_matched_positive_codes": len(matched_pos),
        "n_matched_negative_codes": len(matched_neg),
        "n_matched_recent_codes": len(matched_recent),
    }


def load_features(path: Path) -> list[dict[str, float | int]]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(row_features(json.loads(line)))
    return rows


def oof_predict(y: np.ndarray, x: np.ndarray, seed: int) -> np.ndarray:
    n_splits = min(5, int(np.bincount(y.astype(int)).min()))
    if n_splits < 2:
        return np.full(len(y), float(np.mean(y)))
    pred = np.zeros(len(y), dtype=np.float64)
    skf = StratifiedKFold(n_splits=n_splits, shuffle=True, random_state=seed)
    for train_idx, test_idx in skf.split(x, y):
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(solver="liblinear", class_weight="balanced", random_state=seed),
        )
        model.fit(x[train_idx], y[train_idx])
        pred[test_idx] = model.predict_proba(x[test_idx])[:, 1]
    return pred


def boot_delta(
    y: np.ndarray,
    model: np.ndarray,
    base: np.ndarray,
    *,
    metric_name: str,
    n_boot: int,
    seed: int,
) -> dict[str, float]:
    rng = np.random.default_rng(seed)
    funcs = {
        "auroc": lambda yy, ss: roc_auc_score(yy, ss) if len(np.unique(yy)) > 1 else np.nan,
        "auprc": lambda yy, ss: average_precision_score(yy, ss) if len(np.unique(yy)) > 1 else np.nan,
        "f1": lambda yy, ss: f1_score(yy, (ss >= 0.5).astype(int), zero_division=0),
        "brier": lambda yy, ss: brier_score_loss(yy, np.clip(ss, 0, 1)),
    }
    fn = funcs[metric_name]
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        try:
            vals.append(float(fn(y[idx], model[idx]) - fn(y[idx], base[idx])))
        except ValueError:
            continue
    arr = np.asarray([v for v in vals if not math.isnan(v)], dtype=np.float64)
    if len(arr) == 0:
        return {"delta": float("nan"), "ci_low": float("nan"), "ci_high": float("nan")}
    return {
        "delta": float(fn(y, model) - fn(y, base)),
        "ci_low": float(np.quantile(arr, 0.025)),
        "ci_high": float(np.quantile(arr, 0.975)),
    }


def summarize(name: str, path: Path, out_dir: Path, n_boot: int, seed: int) -> dict[str, Any]:
    rows = load_features(path)
    if not rows:
        raise RuntimeError(f"no rows in {path}")
    y = np.asarray([r["y"] for r in rows], dtype=np.int32)
    q_lr = np.asarray([r["q_lr_prob"] for r in rows], dtype=np.float64)
    neighbor = np.asarray([r["neighbor_weighted"] for r in rows], dtype=np.float64)

    feature_names = [
        "q_lr_logit",
        "neighbor_weighted",
        "neighbor_unweighted",
        "mean_score",
        "mean_signed",
        "mean_recent",
        "mean_remote",
        "mean_opposing",
        "mean_risk_delta",
        "mean_risk_proximity",
        "positive_fraction",
        "has_positive",
        "has_negative",
        "has_contrast",
        "n_matched_positive_codes",
        "n_matched_negative_codes",
        "n_matched_recent_codes",
    ]
    x_base = np.asarray([[r["q_lr_logit"]] for r in rows], dtype=np.float64)
    x_retrieval = np.asarray([[r[k] for k in feature_names] for r in rows], dtype=np.float64)
    pred_base_oof = oof_predict(y, x_base, seed)
    pred_retrieval_oof = oof_predict(y, x_retrieval, seed)

    score_cols = {
        "clmbr_lr_direct": q_lr,
        "neighbor_weighted": neighbor,
        "clmbr_lr_oof_calibrated": pred_base_oof,
        "clmbr_lr_plus_retrieval_oof": pred_retrieval_oof,
    }
    metric_rows = []
    for score_name, scores in score_cols.items():
        m = metrics(y, scores)
        metric_rows.append({"name": name, "score": score_name, "n": len(y), "n_pos": int(y.sum()), **m})

    deltas = []
    for score_name in ["neighbor_weighted", "clmbr_lr_oof_calibrated", "clmbr_lr_plus_retrieval_oof"]:
        scores = score_cols[score_name]
        for mn in ["auroc", "auprc", "f1", "brier"]:
            deltas.append({
                "name": name,
                "score": score_name,
                "vs": "clmbr_lr_direct",
                "metric": mn,
                **boot_delta(y, scores, q_lr, metric_name=mn, n_boot=n_boot, seed=seed + len(deltas)),
            })

    quality = {"name": name, "n": len(rows), "n_pos": int(y.sum())}
    quality_keys = [
        "mean_risk_delta",
        "median_risk_delta",
        "mean_score",
        "median_score",
        "mean_signed",
        "median_signed",
        "mean_recent",
        "median_recent",
        "mean_remote",
        "median_remote",
        "mean_opposing",
        "median_opposing",
        "positive_fraction",
        "positive_fraction_at5",
        "has_positive",
        "has_negative",
        "has_contrast",
        "has_positive_at5",
        "has_negative_at5",
        "has_contrast_at5",
        "n_matched_positive_codes",
        "n_matched_negative_codes",
        "n_matched_recent_codes",
    ]
    for k in quality_keys:
        vals = np.asarray([r[k] for r in rows], dtype=np.float64)
        quality[k] = float(np.mean(vals))

    standard = {
        "name": name,
        "n": len(rows),
        "n_pos": int(y.sum()),
        "same_outcome_precision_at5": float(np.mean([r["same_outcome_precision_at5"] for r in rows])),
        "same_outcome_hit_at5": float(np.mean([r["same_outcome_hit_at5"] for r in rows])),
        "same_outcome_mrr_at5": float(np.mean([r["same_outcome_mrr_at5"] for r in rows])),
        "same_outcome_ndcg_at5": float(np.mean([r["same_outcome_ndcg_at5"] for r in rows])),
        "same_outcome_precision_all": float(np.mean([r["same_outcome_precision_all"] for r in rows])),
        "same_outcome_hit_all": float(np.mean([r["same_outcome_hit_all"] for r in rows])),
        "same_outcome_mrr_all": float(np.mean([r["same_outcome_mrr_all"] for r in rows])),
        "same_outcome_ndcg_all": float(np.mean([r["same_outcome_ndcg_all"] for r in rows])),
        "positive_evidence_rate_at5": float(np.mean([r["has_positive_at5"] for r in rows])),
        "negative_evidence_rate_at5": float(np.mean([r["has_negative_at5"] for r in rows])),
        "contrast_rate_at5": float(np.mean([r["has_contrast_at5"] for r in rows])),
    }

    out_pred = out_dir / f"{name}_retrieval_scores.jsonl"
    with out_pred.open("w") as f:
        for i, r in enumerate(rows):
            rec = dict(r)
            rec.update({
                "name": name,
                "clmbr_lr_oof_calibrated": float(pred_base_oof[i]),
                "clmbr_lr_plus_retrieval_oof": float(pred_retrieval_oof[i]),
            })
            f.write(json.dumps(rec) + "\n")
    return {"metrics": metric_rows, "deltas": deltas, "quality": quality, "standard": standard}


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    keys = list(rows[0].keys())
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def main() -> None:
    args = parse_args()
    if len(args.input) != len(args.name):
        raise SystemExit("--input and --name must have same length")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    all_metrics: list[dict[str, Any]] = []
    all_deltas: list[dict[str, Any]] = []
    all_quality: list[dict[str, Any]] = []
    all_standard: list[dict[str, Any]] = []
    summary: dict[str, Any] = {}
    for name, path in zip(args.name, args.input):
        result = summarize(name, path, args.out_dir, args.n_bootstrap, args.seed)
        all_metrics.extend(result["metrics"])
        all_deltas.extend(result["deltas"])
        all_quality.append(result["quality"])
        all_standard.append(result["standard"])
        summary[name] = result

    write_csv(args.out_dir / "retrieval_prediction_metrics.csv", all_metrics)
    write_csv(args.out_dir / "retrieval_vs_clmbr_bootstrap_deltas.csv", all_deltas)
    write_csv(args.out_dir / "retrieval_quality_summary.csv", all_quality)
    write_csv(args.out_dir / "retrieval_standard_metrics.csv", all_standard)
    (args.out_dir / "retrieval_quality_report.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps({
        "metrics_csv": str(args.out_dir / "retrieval_prediction_metrics.csv"),
        "deltas_csv": str(args.out_dir / "retrieval_vs_clmbr_bootstrap_deltas.csv"),
        "quality_csv": str(args.out_dir / "retrieval_quality_summary.csv"),
        "standard_csv": str(args.out_dir / "retrieval_standard_metrics.csv"),
    }, indent=2))


if __name__ == "__main__":
    main()
