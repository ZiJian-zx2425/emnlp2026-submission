#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--risk-dir", type=Path, required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--top-k", type=int, required=True)
    p.add_argument("--temperature", type=float, default=0.05)
    return p.parse_args()


def read_jsonl_many(pattern: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def main() -> None:
    args = parse_args()
    rows = read_jsonl_many(str(args.risk_dir / "readmission_trace_risk_top30.*.jsonl"))
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.out_jsonl.open("w") as fout:
        for r in sorted(rows, key=lambda x: int(x["query_index"])):
            selected = []
            for cand in list(r.get("candidates", []))[: args.top_k]:
                abs_delta = float(cand.get("abs_delta_lr", 0.0))
                risk_proximity = math.exp(-abs_delta / args.temperature)
                selected.append({
                    "train_index": int(cand["train_index"]),
                    "patient_id": int(cand["patient_id"]),
                    "encounter_id": int(cand["encounter_id"]),
                    "rank": int(cand.get("rank", len(selected) + 1)),
                    "known_outcome": int(cand["gold"]),
                    "candidate_lr_prob": float(cand["lr_prob"]),
                    "abs_delta_lr": abs_delta,
                    "score": float(risk_proximity),
                    "signed_trace_overlap": 0.0,
                    "positive_driver_overlap": 0.0,
                    "negative_driver_overlap": 0.0,
                    "recent_trace_overlap": 0.0,
                    "remote_trace_overlap": 0.0,
                    "opposing_trace_overlap": 0.0,
                    "risk_proximity": float(risk_proximity),
                    "matched_positive_codes": [],
                    "matched_negative_codes": [],
                    "matched_recent_codes": [],
                    "candidate_top_risk_increasing": [],
                    "candidate_top_risk_decreasing": [],
                    "candidate_most_recent_trace": [],
                    "evidence_role": f"logit_rank_top{args.top_k}",
                })
            rec = {
                "query_meta": {
                    "query_index": int(r["query_index"]),
                    "patient_id": int(r["patient_id"]),
                    "encounter_id": int(r["encounter_id"]),
                    "gold": int(r["gold"]),
                },
                "task": "Readmission30d",
                "method": f"L0_logit_neighbor_top{args.top_k}",
                "q_lr_prob": float(r["lr_prob"]),
                "candidate_limit": args.top_k,
                "selected_train_idx": [int(x["train_index"]) for x in selected],
                "selected_lr_probs": [float(x["candidate_lr_prob"]) for x in selected],
                "selected_known_outcomes": [int(x["known_outcome"]) for x in selected],
                "selected_evidence": selected,
                "all_candidate_scores": selected,
                "query_trace_summary": {},
            }
            fout.write(json.dumps(rec) + "\n")
            n += 1
    print(json.dumps({"out": str(args.out_jsonl), "rows": n, "top_k": args.top_k}, indent=2))


if __name__ == "__main__":
    main()
