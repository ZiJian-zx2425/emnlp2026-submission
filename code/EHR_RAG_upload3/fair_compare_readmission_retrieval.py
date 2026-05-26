#!/usr/bin/env python3
from __future__ import annotations

import csv
import json
import math
from pathlib import Path
from statistics import mean, median
from typing import Any


ROOT = Path("/path/to/project")
TRACE = ROOT / "paper/research/analyses/trace"
EXP = TRACE / "expanded_0_59_readmission500"
OUT_DIR = TRACE / "expanded_0_59_readmission500_fair_comparison"


METHODS = [
    ("repLR500_L0_top30_0_19", TRACE / "expanded_0_59_readmission500_experimental_analysis/repLR500_L0_top30_0_19_retrieval_scores.jsonl", "baseline"),
    ("repLR500_exp0_59_L0_top30", EXP / "l0/expanded_L0_top30.jsonl", "baseline"),
    ("repLR500_exp0_59_CAER_temporal_motif", EXP / "temporal_motif/top5_trace_evidence.jsonl", "temporal"),
    ("repLR500_exp0_59_CAER_pp_temporal_motif", EXP / "pp_temporal_motif/top5_trace_evidence.jsonl", "temporal"),
    ("repLR500_exp0_59_XR_attr_gated_top12", EXP / "experimental_rerank/attr_gated_top12/top5_trace_evidence.jsonl", "rule"),
    ("repLR500_exp0_59_XR_doc_grounded_attr_overlap", EXP / "experimental_rerank/doc_grounded_attr_overlap/top5_trace_evidence.jsonl", "rule"),
    ("repLR500_exp0_59_XR_adaptive_risk_low_mid_high", EXP / "experimental_rerank/adaptive_risk_low_mid_high/top5_trace_evidence.jsonl", "rule"),
    ("repLR500_exp0_59_XR_same_logit_same_mechanism", EXP / "experimental_rerank/same_logit_same_mechanism/top5_trace_evidence.jsonl", "rule"),
    ("repLR500_exp0_59_XR_rrf_l0_attr_doc_temporal", EXP / "experimental_rerank/rrf_l0_attr_doc_temporal/top5_trace_evidence.jsonl", "rule"),
    ("repLR500_exp0_59_XR_mechanism_diverse_top5", EXP / "experimental_rerank/mechanism_diverse_top5/top5_trace_evidence.jsonl", "rule"),
    ("repLR500_exp0_59_XR_l0_heavy_attr_tiebreak", EXP / "experimental_rerank/l0_heavy_attr_tiebreak/top5_trace_evidence.jsonl", "rule_l0_heavy"),
    ("repLR500_exp0_59_XR_l0_heavy_doc_tiebreak", EXP / "experimental_rerank/l0_heavy_doc_tiebreak/top5_trace_evidence.jsonl", "rule_l0_heavy"),
    ("repLR500_exp0_59_XR_l0_heavy_adaptive_tiebreak", EXP / "experimental_rerank/l0_heavy_adaptive_tiebreak/top5_trace_evidence.jsonl", "rule_l0_heavy"),
    ("repLR500_exp0_59_XR_top8_attr_gated", EXP / "experimental_rerank/top8_attr_gated/top5_trace_evidence.jsonl", "rule"),
    ("repLR500_exp0_59_XR_top10_doc_gated", EXP / "experimental_rerank/top10_doc_gated/top5_trace_evidence.jsonl", "rule"),
    ("repLR500_exp0_59_XR_rank_window_rrf_top12", EXP / "experimental_rerank/rank_window_rrf_top12/top5_trace_evidence.jsonl", "rule"),
    ("repLR500_exp0_59_XR_l0_safe_mechanism_boost", EXP / "experimental_rerank/l0_safe_mechanism_boost/top5_trace_evidence.jsonl", "rule_l0_heavy"),
    ("repLR500_exp0_59_LLM_attr_only_top10_repaired", EXP / "llm_top10_rerank/attr_only/top5_trace_evidence.repaired.jsonl", "llm"),
    ("repLR500_exp0_59_LLM_doc_only_top10_repaired", EXP / "llm_top10_rerank/doc_only/top5_trace_evidence.repaired.jsonl", "llm"),
    ("repLR500_exp0_59_LLM_attr_doc_interaction_top10_repaired", EXP / "llm_top10_rerank/attr_doc_interaction/top5_trace_evidence.repaired.jsonl", "llm"),
]

METRIC_DIRS = [
    TRACE / "expanded_0_59_readmission500_experimental_analysis",
    TRACE / "expanded_0_59_readmission500_llm_top10_analysis_repaired",
    TRACE / "expanded_0_59_readmission500_caer_analysis",
    TRACE / "expanded_0_59_readmission500_analysis",
]


def safe_mean(xs: list[float]) -> float:
    return mean(xs) if xs else float("nan")


def safe_median(xs: list[float]) -> float:
    return median(xs) if xs else float("nan")


def ndcg_same(outcomes: list[int], y: int, k: int = 5) -> float:
    rel = [1.0 if x == y else 0.0 for x in outcomes[:k]]
    if not rel:
        return 0.0
    dcg = sum(r / math.log2(i + 2) for i, r in enumerate(rel))
    ideal = sorted(rel, reverse=True)
    idcg = sum(r / math.log2(i + 2) for i, r in enumerate(ideal))
    return dcg / idcg if idcg > 0 else 0.0


def mrr_same(outcomes: list[int], y: int, k: int = 5) -> float:
    for i, x in enumerate(outcomes[:k], start=1):
        if x == y:
            return 1.0 / i
    return 0.0


def load_prediction_metrics() -> dict[tuple[str, str], dict[str, str]]:
    out: dict[tuple[str, str], dict[str, str]] = {}
    for d in METRIC_DIRS:
        p = d / "retrieval_prediction_metrics.csv"
        if not p.exists():
            continue
        with p.open() as f:
            for r in csv.DictReader(f):
                out[(r["name"], r["score"])] = r
    return out


def load_bootstrap_auprc() -> dict[tuple[str, str], dict[str, str]]:
    out: dict[tuple[str, str], dict[str, str]] = {}
    for d in METRIC_DIRS:
        p = d / "retrieval_vs_clmbr_bootstrap_deltas.csv"
        if not p.exists():
            continue
        with p.open() as f:
            for r in csv.DictReader(f):
                if r.get("metric") == "auprc":
                    out[(r["name"], r["score"])] = r
    return out


def aggregate_score_rows(path: Path) -> dict[str, float]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    keys = [
        "mean_risk_delta",
        "median_risk_delta",
        "mean_risk_proximity",
        "mean_signed",
        "mean_recent",
        "mean_remote",
        "mean_opposing",
        "n_matched_positive_codes",
        "n_matched_negative_codes",
        "n_matched_recent_codes",
        "same_outcome_precision_at5",
        "same_outcome_mrr_at5",
        "same_outcome_ndcg_at5",
        "positive_fraction_at5",
    ]
    return {k: safe_mean([float(r.get(k, 0.0)) for r in rows]) for k in keys} | {
        "n": float(len(rows)),
        "mean_original_rank_at5": float("nan"),
        "median_original_rank_at5": float("nan"),
        "retained_l0_top5_rate": float("nan"),
        "retained_l0_top10_rate": float("nan"),
        "retained_l0_top30_rate": float("nan"),
    }


def aggregate_raw_rows(path: Path) -> dict[str, float]:
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))

    per_query: list[dict[str, float]] = []
    for r in rows:
        evs = list(r.get("selected_evidence") or [])[:5]
        y = int((r.get("query_meta") or {}).get("gold", 0))
        outcomes = [int(e.get("known_outcome", 0)) for e in evs]
        ranks = [float(e.get("rank")) for e in evs if e.get("rank") is not None]
        per_query.append({
            "mean_risk_delta": safe_mean([float(e.get("abs_delta_lr", 0.0)) for e in evs]),
            "median_risk_delta": safe_median([float(e.get("abs_delta_lr", 0.0)) for e in evs]),
            "mean_risk_proximity": safe_mean([float(e.get("risk_proximity", 0.0)) for e in evs]),
            "mean_signed": safe_mean([float(e.get("signed_trace_overlap", 0.0)) for e in evs]),
            "mean_recent": safe_mean([float(e.get("recent_trace_overlap", 0.0)) for e in evs]),
            "mean_remote": safe_mean([float(e.get("remote_trace_overlap", 0.0)) for e in evs]),
            "mean_opposing": safe_mean([float(e.get("opposing_trace_overlap", 0.0)) for e in evs]),
            "n_matched_positive_codes": len({str(x) for e in evs for x in e.get("matched_positive_codes", [])}),
            "n_matched_negative_codes": len({str(x) for e in evs for x in e.get("matched_negative_codes", [])}),
            "n_matched_recent_codes": len({str(x) for e in evs for x in e.get("matched_recent_codes", [])}),
            "same_outcome_precision_at5": safe_mean([float(x == y) for x in outcomes]),
            "same_outcome_mrr_at5": mrr_same(outcomes, y),
            "same_outcome_ndcg_at5": ndcg_same(outcomes, y),
            "positive_fraction_at5": safe_mean([float(x) for x in outcomes]),
            "mean_original_rank_at5": safe_mean(ranks),
            "median_original_rank_at5": safe_median(ranks),
            "retained_l0_top5_rate": safe_mean([float(x <= 5) for x in ranks]),
            "retained_l0_top10_rate": safe_mean([float(x <= 10) for x in ranks]),
            "retained_l0_top30_rate": safe_mean([float(x <= 30) for x in ranks]),
        })
    keys = list(per_query[0].keys()) if per_query else []
    return {k: safe_mean([float(r[k]) for r in per_query]) for k in keys} | {"n": float(len(rows))}


def fmt(x: Any) -> str:
    try:
        v = float(x)
    except (TypeError, ValueError):
        return ""
    if math.isnan(v):
        return ""
    if abs(v) < 0.001 and v != 0:
        return f"{v:.2e}"
    return f"{v:.4f}"


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    pred = load_prediction_metrics()
    boot = load_bootstrap_auprc()

    rows: list[dict[str, Any]] = []
    for name, path, family in METHODS:
        if not path.exists():
            raise FileNotFoundError(path)
        first = json.loads(path.read_text().splitlines()[0])
        agg = aggregate_score_rows(path) if "selected_evidence" not in first else aggregate_raw_rows(path)
        row: dict[str, Any] = {"name": name, "family": family, **agg}
        for score in ["neighbor_weighted", "clmbr_lr_plus_retrieval_oof", "clmbr_lr_direct"]:
            m = pred.get((name, score), {})
            row[f"{score}_auroc"] = m.get("auroc", "")
            row[f"{score}_auprc"] = m.get("auprc", "")
            row[f"{score}_brier"] = m.get("brier", "")
        for score in ["neighbor_weighted", "clmbr_lr_plus_retrieval_oof"]:
            b = boot.get((name, score), {})
            row[f"{score}_auprc_delta_vs_clmbr"] = b.get("delta", "")
            row[f"{score}_auprc_ci_low"] = b.get("ci_low", "")
            row[f"{score}_auprc_ci_high"] = b.get("ci_high", "")
        rows.append(row)

    base = next(r for r in rows if r["name"] == "repLR500_exp0_59_L0_top30")
    for r in rows:
        r["delta_risk_delta_vs_exp_l0"] = float(r["mean_risk_delta"]) - float(base["mean_risk_delta"])
        r["delta_signed_vs_exp_l0"] = float(r["mean_signed"]) - float(base["mean_signed"])
        r["delta_recent_vs_exp_l0"] = float(r["mean_recent"]) - float(base["mean_recent"])
        try:
            r["delta_neighbor_auprc_vs_exp_l0"] = float(r["neighbor_weighted_auprc"]) - float(base["neighbor_weighted_auprc"])
        except (TypeError, ValueError):
            r["delta_neighbor_auprc_vs_exp_l0"] = ""
        try:
            r["delta_retrieval_lr_auprc_vs_exp_l0"] = float(r["clmbr_lr_plus_retrieval_oof_auprc"]) - float(base["clmbr_lr_plus_retrieval_oof_auprc"])
        except (TypeError, ValueError):
            r["delta_retrieval_lr_auprc_vs_exp_l0"] = ""
        r["anchor_note"] = (
            "strict"
            if float(r.get("retained_l0_top5_rate", 0.0) or 0.0) >= 0.9
            else "local"
            if float(r.get("retained_l0_top10_rate", 0.0) or 0.0) >= 0.9
            else "wide"
        )

    csv_path = OUT_DIR / "fair_retrieval_comparison.csv"
    fieldnames = list(rows[0].keys())
    with csv_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fieldnames)
        w.writeheader()
        w.writerows(rows)

    key_cols = [
        "name",
        "family",
        "mean_risk_delta",
        "mean_original_rank_at5",
        "retained_l0_top5_rate",
        "retained_l0_top10_rate",
        "mean_signed",
        "mean_recent",
        "mean_opposing",
        "same_outcome_precision_at5",
        "neighbor_weighted_auprc",
        "clmbr_lr_plus_retrieval_oof_auprc",
        "clmbr_lr_plus_retrieval_oof_auprc_delta_vs_clmbr",
        "anchor_note",
    ]
    md = ["# Fair Retrieval Comparison", "", "| " + " | ".join(key_cols) + " |", "| " + " | ".join(["---"] * len(key_cols)) + " |"]
    for r in rows:
        md.append("| " + " | ".join(fmt(r.get(c)) if c not in {"name", "family", "anchor_note"} else str(r.get(c, "")) for c in key_cols) + " |")
    md_path = OUT_DIR / "fair_retrieval_comparison.md"
    md_path.write_text("\n".join(md) + "\n")

    print(json.dumps({"csv": str(csv_path), "md": str(md_path), "n_methods": len(rows)}, indent=2))


if __name__ == "__main__":
    main()
