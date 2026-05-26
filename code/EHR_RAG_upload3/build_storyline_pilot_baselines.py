#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--expanded-l0-jsonl", type=Path, required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--pilot-n", type=int, default=100)
    p.add_argument("--top-k", type=int, default=5)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def balanced_pilot(rows: list[dict[str, Any]], n: int) -> list[dict[str, Any]]:
    pos = [r for r in rows if int(r["query_meta"]["gold"]) == 1]
    neg = [r for r in rows if int(r["query_meta"]["gold"]) == 0]
    half = min(n // 2, len(pos), len(neg))
    chosen = pos[:half] + neg[: n - half]
    return sorted(chosen, key=lambda r: int(r["query_meta"]["query_index"]))


def main() -> None:
    args = parse_args()
    rows = sorted(read_jsonl(args.expanded_l0_jsonl), key=lambda r: int(r["query_meta"]["query_index"]))
    rows = balanced_pilot(rows, args.pilot_n)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    with args.out_jsonl.open("w") as f:
        for r in rows:
            evs = list(r.get("selected_evidence") or [])[: args.top_k]
            out = {
                "query_meta": r["query_meta"],
                "task": r.get("task", "Readmission30d"),
                "method": f"expanded_0_59_l0_top{args.top_k}_pilot{args.pilot_n}",
                "q_lr_prob": float(r["q_lr_prob"]),
                "candidate_limit": args.top_k,
                "selected_train_idx": [int(x["train_index"]) for x in evs],
                "selected_lr_probs": [float(x["candidate_lr_prob"]) for x in evs],
                "selected_known_outcomes": [int(x["known_outcome"]) for x in evs],
                "selected_evidence": evs,
                "all_candidate_scores": list(r.get("selected_evidence") or [])[:10],
                "query_trace_summary": {},
            }
            f.write(json.dumps(out) + "\n")
    print(json.dumps({"rows": len(rows), "out": str(args.out_jsonl)}, indent=2))


if __name__ == "__main__":
    main()
