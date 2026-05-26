#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


def extract_probability(row: dict[str, Any]) -> tuple[float | None, str]:
    parsed = row.get("parsed")
    if isinstance(parsed, dict) and "probability" in parsed:
        try:
            p = float(parsed["probability"])
            if 0 <= p <= 1:
                return p, "parsed"
        except Exception:
            pass
    text = str(row.get("raw_text") or "")
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.S))):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        if "probability" in obj:
            try:
                p = float(obj["probability"])
                if 0 <= p <= 1:
                    return p, "json"
            except Exception:
                pass
    m = re.search(r'"?probability"?\s*[:=]\s*([0-9]*\.?[0-9]+)', text, re.I)
    if m:
        try:
            p = float(m.group(1))
            if 0 <= p <= 1:
                return p, "regex"
        except Exception:
            pass
    return None, "parse_failed"


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    pred = (s >= 0.5).astype(int)
    return {
        "AUROC": float(roc_auc_score(y, s)),
        "AUPRC": float(average_precision_score(y, s)),
        "Brier": float(brier_score_loss(y, s)),
        "F1": float(f1_score(y, pred, zero_division=0)),
        "mean_score": float(np.mean(s)),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--fallback", type=float, default=0.5)
    args = p.parse_args()

    prompt_path = args.root / "prompts" / "prompts_test500.jsonl"
    prompts = {}
    for line in prompt_path.open(encoding="utf-8"):
        if line.strip():
            row = json.loads(line)
            prompts[int(row["index"])] = row

    raw_by_idx = {}
    for raw_path in sorted((args.root / "raw").glob("raw_shard*.jsonl")):
        for line in raw_path.open(encoding="utf-8"):
            if line.strip():
                row = json.loads(line)
                raw_by_idx[int(row["index"])] = row

    detail = []
    parse_counts: dict[str, int] = {}
    for idx in sorted(prompts):
        prompt = prompts[idx]
        raw = raw_by_idx.get(idx)
        if raw is None:
            prob, status = None, "missing"
        else:
            prob, status = extract_probability(raw)
        parse_counts[status] = parse_counts.get(status, 0) + 1
        llm_prob = args.fallback if prob is None else prob
        detail.append(
            {
                "index": idx,
                "patient_id": prompt["patient_id"],
                "encounter_id": prompt["encounter_id"],
                "gold": int(prompt["gold"]),
                "llm_prob": float(llm_prob),
                "q_lr_prob": float(prompt["q_lr_prob"]),
                "neighbor_vote": float(np.mean([int(x) for x in prompt["neighbor_outcome"]])),
                "parse_status": status,
            }
        )

    y = np.asarray([r["gold"] for r in detail], dtype=int)
    rows = []
    for name, score in [
        ("gpt55_discharge_notes_top5_lrlogits", np.asarray([r["llm_prob"] for r in detail], dtype=float)),
        ("clmbr_lr_same_subset", np.asarray([r["q_lr_prob"] for r in detail], dtype=float)),
        ("embedding_neighbor_vote_top5", np.asarray([r["neighbor_vote"] for r in detail], dtype=float)),
    ]:
        rows.append(
            {
                "method": name,
                "n": len(detail),
                "pos": int(y.sum()),
                **metrics(y, score),
                "parse_counts": json.dumps(parse_counts, sort_keys=True) if name.startswith("gpt55") else "",
            }
        )

    args.root.mkdir(parents=True, exist_ok=True)
    with (args.root / "results_detail.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(detail[0].keys()))
        w.writeheader()
        w.writerows(detail)
    with (args.root / "results_summary.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)
    (args.root / "results_summary.json").write_text(json.dumps(rows, indent=2, sort_keys=True) + "\n")
    for row in rows:
        print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
