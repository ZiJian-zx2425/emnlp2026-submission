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
WEIGHTS = {"none": 0.0, "weak": 0.15, "moderate": 0.35, "strong": 0.6}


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


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    args = p.parse_args()

    manifest = json.loads((args.root / "manifest.json").read_text())
    task = str(manifest["task"])
    prompts = {int(r["index"]): r for r in read_jsonl(args.root / "prompts/prompts_test500.jsonl")}
    raw_by_idx: dict[int, dict[str, Any]] = {}
    for path in sorted((args.root / "raw").glob("raw.shard_*of*.jsonl")):
        for r in read_jsonl(path):
            raw_by_idx[int(r["index"])] = r

    rows = []
    counts: dict[str, int] = {}
    for idx in sorted(prompts):
        p_row = prompts[idx]
        raw = raw_by_idx.get(idx)
        parsed = (raw or {}).get("parsed") if raw else None
        if parsed is None:
            p_gpt = 0.5
            strength = "parse_failed"
            w = 0.0
        else:
            p_gpt = float(parsed["probability"])
            strength = str(parsed["evidence_strength"])
            w = WEIGHTS.get(strength, 0.0)
        counts[strength] = counts.get(strength, 0) + 1
        p_lr = float(p_row["q_lr_prob"])
        p_final = (1.0 - w) * p_lr + w * p_gpt
        rows.append(
            {
                "index": idx,
                "gold": int(p_row["gold"]),
                "q_lr_prob": p_lr,
                "p_gpt": p_gpt,
                "evidence_strength": strength,
                "w": w,
                "p_final": p_final,
                "neighbor_vote": float(np.mean([int(x) for x in p_row["neighbor_outcome"]])),
                "neighbor_lr_mean": float(np.mean([float(x) for x in p_row["neighbor_lr_prob"]])),
            }
        )

    y = np.asarray([r["gold"] for r in rows], dtype=int)
    score_sets = {
        "clmbr_lr": np.asarray([r["q_lr_prob"] for r in rows], dtype=float),
        "gpt_defer_probability": np.asarray([r["p_gpt"] for r in rows], dtype=float),
        "confidence_gated_deference": np.asarray([r["p_final"] for r in rows], dtype=float),
        "embedding_neighbor_vote_top5": np.asarray([r["neighbor_vote"] for r in rows], dtype=float),
        "embedding_neighbor_lr_mean_top5": np.asarray([r["neighbor_lr_mean"] for r in rows], dtype=float),
    }
    base = metrics(y, score_sets["clmbr_lr"])
    metric_rows = []
    for name, scores in score_sets.items():
        m = metrics(y, scores)
        metric_rows.append(
            {
                "task": task,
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
    out_dir = args.root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    for path, out_rows in [
        (out_dir / f"{task}_defer_metrics.csv", metric_rows),
        (out_dir / f"{task}_defer_detail.csv", rows),
    ]:
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
            writer.writeheader()
            writer.writerows(out_rows)
    summary = {
        "experiment": "confidence_gated_deference",
        "task": task,
        "n": int(len(y)),
        "pos": int(y.sum()),
        "evidence_strength_counts": counts,
        "metrics": metric_rows,
    }
    (out_dir / f"summary.{task}.defer.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
