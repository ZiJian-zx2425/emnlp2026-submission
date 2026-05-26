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


def evidence_sum(items: list[dict[str, Any]]) -> float:
    total = 0.0
    for item in items:
        try:
            total += float(item.get("trajectory_similarity_strength", 0.0))
        except Exception:
            pass
    return total


def item_consistent(item: dict[str, Any], expected_direction_outcome: int, neighbor_outcomes: list[int]) -> bool:
    try:
        their_outcome = int(item.get("their_outcome"))
    except Exception:
        return False
    if their_outcome != expected_direction_outcome:
        return False
    grounded = item.get("grounded_in_similar") or []
    if not isinstance(grounded, list) or not grounded:
        return False
    for k in grounded:
        try:
            idx = int(k) - 1
        except Exception:
            return False
        if idx < 0 or idx >= len(neighbor_outcomes):
            return False
        if int(neighbor_outcomes[idx]) != expected_direction_outcome:
            return False
    return True


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "paper/research/analyses/readmission_cgd_twostep_500")
    p.add_argument("--n-bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260519)
    args = p.parse_args()

    prompt_path = args.root / "prompts/step1_prompts_test500.jsonl"
    prompts = {int(r["index"]): r for r in read_jsonl(prompt_path)}
    raw_by_idx: dict[int, dict[str, Any]] = {}
    for pattern in ["step1.raw.shard_*of*.jsonl", "step1.repair.raw.shard_*of*.jsonl"]:
        for path in sorted((args.root / "raw").glob(pattern)):
            for r in read_jsonl(path):
                raw_by_idx[int(r["index"])] = r

    rows = []
    step1_out = []
    total_items = 0
    consistent_items = 0
    parse_counts = {"parsed": 0, "missing": 0, "parse_failed": 0}
    for idx in sorted(prompts):
        p_row = prompts[idx]
        raw = raw_by_idx.get(idx)
        parsed = (raw or {}).get("parsed") if raw else None
        if parsed is None:
            parse_counts["missing" if raw is None else "parse_failed"] += 1
            toward: list[dict[str, Any]] = []
            against: list[dict[str, Any]] = []
        else:
            parse_counts["parsed"] += 1
            toward = parsed.get("evidence_toward_readmission") or []
            against = parsed.get("evidence_against_readmission") or []
        neighbor_outcomes = [int(x) for x in p_row["neighbor_outcome"]]
        row_total = 0
        row_consistent = 0
        for item in toward:
            row_total += 1
            row_consistent += int(item_consistent(item, 1, neighbor_outcomes))
        for item in against:
            row_total += 1
            row_consistent += int(item_consistent(item, 0, neighbor_outcomes))
        total_items += row_total
        consistent_items += row_consistent
        e_toward = evidence_sum(toward)
        e_against = evidence_sum(against)
        e = e_toward - e_against
        rows.append(
            {
                "index": idx,
                "patient_id": p_row.get("patient_id"),
                "encounter_id": p_row.get("encounter_id"),
                "gold": int(p_row["gold"]),
                "p_lr": float(p_row["q_lr_prob"]),
                "logit_lr": float(p_row["q_lr_logit"]),
                "neighbor_vote": float(np.mean(neighbor_outcomes)),
                "neighbor_outcome": json.dumps(neighbor_outcomes),
                "n_toward": len(toward),
                "n_against": len(against),
                "n_evidence": row_total,
                "n_consistent": row_consistent,
                "e_toward_sum": e_toward,
                "e_against_sum": e_against,
                "e": e,
                "parse_status": "parsed" if parsed is not None else ("missing" if raw is None else "parse_failed"),
            }
        )
        step1_out.append(
            {
                "patient_id": p_row.get("patient_id"),
                "encounter_id": p_row.get("encounter_id"),
                "index": idx,
                "gold": int(p_row["gold"]),
                "p_lr": float(p_row["q_lr_prob"]),
                "logit_lr": float(p_row["q_lr_logit"]),
                "neighbor_outcome": neighbor_outcomes,
                "neighbor_similarity": p_row.get("neighbor_similarity"),
                "e": e,
                "step1_json": {
                    "evidence_toward_readmission": toward,
                    "evidence_against_readmission": against,
                },
            }
        )

    y = np.asarray([r["gold"] for r in rows], dtype=int)
    lr = np.asarray([r["p_lr"] for r in rows], dtype=float)
    e = np.asarray([r["e"] for r in rows], dtype=float)
    neighbor_vote = np.asarray([r["neighbor_vote"] for r in rows], dtype=float)

    rng = np.random.default_rng(args.seed)
    n = len(rows)
    boot_corr = []
    boot_auroc_e = []
    boot_auroc_vote = []
    boot_consistency = []
    for _ in range(args.n_bootstrap):
        idx = rng.integers(0, n, size=n)
        if len(set(y[idx].tolist())) < 2:
            continue
        boot_corr.append(pearson(e[idx], lr[idx]))
        boot_auroc_e.append(float(roc_auc_score(y[idx], e[idx])))
        boot_auroc_vote.append(float(roc_auc_score(y[idx], neighbor_vote[idx])))
        denom = int(sum(rows[int(i)]["n_evidence"] for i in idx))
        numer = int(sum(rows[int(i)]["n_consistent"] for i in idx))
        boot_consistency.append(float(numer / denom) if denom else float("nan"))

    corr = pearson(e, lr)
    corr_ci = ci(boot_corr)
    consistency = float(consistent_items / total_items) if total_items else float("nan")
    consistency_ci = ci(boot_consistency)
    auroc_e = float(roc_auc_score(y, e))
    auprc_e = float(average_precision_score(y, e))
    auroc_vote = float(roc_auc_score(y, neighbor_vote))
    auprc_vote = float(average_precision_score(y, neighbor_vote))
    auroc_e_ci = ci(boot_auroc_e)
    auroc_vote_ci = ci(boot_auroc_vote)

    out_dir = args.root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = out_dir / "step1_readmission_500_detail.csv"
    with detail_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    step1_path = out_dir / "step1_readmission_500.jsonl"
    with step1_path.open("w") as f:
        for rec in step1_out:
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    summary = {
        "experiment": "Confidence-Gate deference Two-Step Similar-Patient-Grounded Evidence + Judgment",
        "step": "STEP 1: Similar-Patient-Grounded Evidence Listing",
        "n": n,
        "pos": int(y.sum()),
        "parse_counts": parse_counts,
        "evidence_count_distribution": {
            "mean": float(np.mean([r["n_evidence"] for r in rows])),
            "median": float(np.median([r["n_evidence"] for r in rows])),
            "p25": float(np.percentile([r["n_evidence"] for r in rows], 25)),
            "p75": float(np.percentile([r["n_evidence"] for r in rows], 75)),
            "zero_evidence": int(sum(1 for r in rows if r["n_evidence"] == 0)),
        },
        "checkpoint_A_grounding_consistency": {
            "rate": consistency,
            "ci95": list(consistency_ci),
            "total_items": total_items,
            "consistent_items": consistent_items,
            "pass_threshold_0_70": bool(np.isfinite(consistency) and consistency >= 0.70),
        },
        "checkpoint_B_decoupling": {
            "corr_e_p_lr": corr,
            "ci95": list(corr_ci),
            "pass_ci_upper_lt_0_80": bool(np.isfinite(corr_ci[1]) and corr_ci[1] < 0.80),
        },
        "checkpoint_C_information": {
            "auroc_e_gold": auroc_e,
            "auroc_e_gold_ci95": list(auroc_e_ci),
            "auprc_e_gold": auprc_e,
            "top5_vote_auroc_gold": auroc_vote,
            "top5_vote_auroc_gold_ci95": list(auroc_vote_ci),
            "top5_vote_auprc_gold": auprc_vote,
            "e_beats_top5_vote_point_estimate": bool(auroc_e > auroc_vote),
        },
        "proceed_to_step2": bool(np.isfinite(corr_ci[1]) and corr_ci[1] < 0.80),
    }
    (out_dir / "summary.step1_readmission_500.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
