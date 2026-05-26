#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any


CAER_MOD = Path(__file__).with_name("build_caer_retrieval_evidence.py")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--expanded-l0-jsonl", type=Path, required=True)
    p.add_argument("--query-trace-dir", type=Path, required=True)
    p.add_argument("--candidate-trace-dir", type=Path, required=True)
    p.add_argument("--raw-jsonl", type=Path, nargs="+", required=True)
    p.add_argument("--mode", required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--candidate-k", type=int, default=10)
    p.add_argument("--top-factor-k", type=int, default=12)
    return p.parse_args()


def load_caer_mod():
    spec = importlib.util.spec_from_file_location("caer_mod", str(CAER_MOD))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open() as f:
        return [json.loads(line) for line in f if line.strip()]


def read_jsonl_many(pattern: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        rows.extend(read_jsonl(Path(path)))
    return rows


def main() -> None:
    args = parse_args()
    caer = load_caer_mod()
    l0_by_q = {int(r["query_meta"]["query_index"]): r for r in read_jsonl(args.expanded_l0_jsonl)}
    raw_rows = []
    for path in args.raw_jsonl:
        raw_rows.extend(read_jsonl(path))
    raw_by_q = {int(r["query_index"]): r for r in raw_rows}
    q_rows = read_jsonl_many(str(args.query_trace_dir / "readmission_trace_query.*.jsonl"))
    c_rows = read_jsonl_many(str(args.candidate_trace_dir / "expanded_readmission_candidate_trace.*.jsonl"))
    q_by_key = {(int(r["patient_id"]), int(r["encounter_id"])): r for r in q_rows}
    c_by_train = {int(r["train_index"]): r for r in c_rows}
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.out_jsonl.open("w") as fout:
        for qidx in sorted(raw_by_q):
            base = l0_by_q[qidx]
            raw = raw_by_q[qidx]
            qm = base["query_meta"]
            qkey = (int(qm["patient_id"]), int(qm["encounter_id"]))
            q_trace = q_by_key.get(qkey)
            if q_trace is None:
                continue
            candidates = list(base.get("selected_evidence") or [])[: args.candidate_k]
            nums = [int(x) for x in raw.get("selected") or [] if 1 <= int(x) <= len(candidates)]
            if len(nums) < 5:
                nums = list(range(1, 6))
            selected = []
            for rank_out, num in enumerate(nums[:5], start=1):
                cand0 = candidates[num - 1]
                train_index = int(cand0["train_index"])
                c_trace = c_by_train.get(train_index)
                if c_trace is None:
                    continue
                cand = {
                    "train_index": train_index,
                    "patient_id": int(cand0["patient_id"]),
                    "encounter_id": int(cand0["encounter_id"]),
                    "rank": int(cand0.get("rank", 999)),
                    "gold": int(cand0["known_outcome"]),
                    "lr_prob": float(cand0["candidate_lr_prob"]),
                    "abs_delta_lr": float(cand0["abs_delta_lr"]),
                }
                sp_family = caer.sim_parts(q_trace, c_trace, top_k=args.top_factor_k, mode="family")
                sp_temporal = caer.sim_parts(q_trace, c_trace, top_k=args.top_factor_k, mode="temporal")
                sp = dict(sp_family)
                sp["recent"] = max(float(sp_family["recent"]), float(sp_temporal["recent"]))
                sp["opposing"] = max(float(sp_family["opposing"]), float(sp_temporal["opposing"]))
                sp["matched_recent"] = list(dict.fromkeys(list(sp_family["matched_recent"]) + list(sp_temporal["matched_recent"])))
                rec = caer.candidate_record(
                    cand,
                    c_trace,
                    sp,
                    score=float(len(candidates) + 1 - num),
                    role=f"llm_{args.mode}",
                )
                rec["source"] = str(cand0.get("source", ""))
                rec["local_train_index"] = int(cand0.get("local_train_index", -1))
                selected.append(rec)
            out = {
                "query_meta": {
                    "query_index": int(qm["query_index"]),
                    "patient_id": int(qm["patient_id"]),
                    "encounter_id": int(qm["encounter_id"]),
                    "gold": int(qm["gold"]),
                },
                "task": base.get("task", "Readmission30d"),
                "method": f"expanded_0_59_llm_{args.mode}_top10_repaired",
                "q_lr_prob": float(base["q_lr_prob"]),
                "candidate_limit": args.candidate_k,
                "selected_train_idx": [int(x["train_index"]) for x in selected],
                "selected_lr_probs": [float(x["candidate_lr_prob"]) for x in selected],
                "selected_known_outcomes": [int(x["known_outcome"]) for x in selected],
                "selected_evidence": selected,
                "all_candidate_scores": candidates,
                "query_trace_summary": {},
            }
            fout.write(json.dumps(out) + "\n")
            n += 1
    print(json.dumps({"mode": args.mode, "rows": n, "out": str(args.out_jsonl)}, indent=2))


if __name__ == "__main__":
    main()
