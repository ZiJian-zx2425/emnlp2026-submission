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
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--query-trace-dir", type=Path, required=True)
    p.add_argument("--candidate-trace-dir", type=Path, required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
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
    rows = read_jsonl(args.input_jsonl)
    q_rows = read_jsonl_many(str(args.query_trace_dir / "readmission_trace_query.*.jsonl"))
    c_rows = read_jsonl_many(str(args.candidate_trace_dir / "expanded_readmission_candidate_trace.*.jsonl"))
    q_by_key = {(int(r["patient_id"]), int(r["encounter_id"])): r for r in q_rows}
    c_by_train = {int(r["train_index"]): r for r in c_rows}
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.out_jsonl.open("w") as fout:
        for row in rows:
            qm = row["query_meta"]
            q_trace = q_by_key.get((int(qm["patient_id"]), int(qm["encounter_id"])))
            if q_trace is None:
                continue
            repaired = []
            for old in row.get("selected_evidence", []):
                train_index = int(old["train_index"])
                c_trace = c_by_train.get(train_index)
                if c_trace is None:
                    continue
                cand = {
                    "train_index": train_index,
                    "patient_id": int(old["patient_id"]),
                    "encounter_id": int(old["encounter_id"]),
                    "rank": int(old.get("rank", 999)),
                    "gold": int(old["known_outcome"]),
                    "lr_prob": float(old["candidate_lr_prob"]),
                    "abs_delta_lr": float(old["abs_delta_lr"]),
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
                    score=float(old.get("score", 0.0)),
                    role=str(old.get("evidence_role", row.get("method", "repaired"))),
                )
                for k in ["source", "local_train_index", "storyline_score", "anchor_score", "storyline_judge"]:
                    if k in old:
                        rec[k] = old[k]
                repaired.append(rec)
            out = dict(row)
            out["selected_evidence"] = repaired
            out["selected_train_idx"] = [int(x["train_index"]) for x in repaired]
            out["selected_lr_probs"] = [float(x["candidate_lr_prob"]) for x in repaired]
            out["selected_known_outcomes"] = [int(x["known_outcome"]) for x in repaired]
            fout.write(json.dumps(out) + "\n")
            n += 1
    print(json.dumps({"rows": n, "out": str(args.out_jsonl)}, indent=2))


if __name__ == "__main__":
    main()
