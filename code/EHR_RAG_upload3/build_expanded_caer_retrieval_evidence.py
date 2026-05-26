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
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--expanded-l0-jsonl", type=Path, required=True)
    p.add_argument("--query-trace-dir", type=Path, required=True)
    p.add_argument("--candidate-trace-dir", type=Path, required=True)
    p.add_argument("--train-roots", type=Path, nargs="+", required=True)
    p.add_argument("--source-names", nargs="+", required=True)
    p.add_argument("--method", required=True, choices=["temporal_motif", "pp_temporal_motif"])
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--risk-top-k", type=int, default=30)
    p.add_argument("--top-k", type=int, default=5)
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
    rows = []
    with path.open() as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def read_jsonl_many(pattern: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        rows.extend(read_jsonl(Path(path)))
    return rows


def load_train_docs(
    paths: list[Path],
    source_names: list[str],
    task: str,
    needed: dict[str, set[int]],
) -> dict[tuple[str, int], str]:
    out: dict[tuple[str, int], str] = {}
    for src, root in zip(source_names, paths):
        want = needed.get(src, set())
        if not want:
            continue
        filtered_idx = -1
        with (root / task / "dataset_train.jsonl").open() as f:
            for line in f:
                if '"history_clmbr_embedding"' not in line:
                    continue
                filtered_idx += 1
                if filtered_idx not in want:
                    continue
                r = json.loads(line)
                out[(src, filtered_idx)] = r.get("history_document", "")
                if sum(1 for k in out if k[0] == src) >= len(want):
                    break
    return out


def main() -> None:
    args = parse_args()
    if len(args.train_roots) != len(args.source_names):
        raise SystemExit("--train-roots and --source-names must have same length")

    caer = load_caer_mod()
    risk_rows = sorted(read_jsonl(args.expanded_l0_jsonl), key=lambda r: int(r["query_meta"]["query_index"]))
    start = args.shard_index * len(risk_rows) // args.num_shards
    end = (args.shard_index + 1) * len(risk_rows) // args.num_shards
    shard_rows = risk_rows[start:end]

    q_rows = read_jsonl_many(str(args.query_trace_dir / "readmission_trace_query.*.jsonl"))
    c_rows = read_jsonl_many(str(args.candidate_trace_dir / "expanded_readmission_candidate_trace.*.jsonl"))
    q_by_key = {(int(r["patient_id"]), int(r["encounter_id"])): r for r in q_rows}
    c_by_train = {int(r["train_index"]): r for r in c_rows}

    need_q = {
        (int(r["query_meta"]["patient_id"]), int(r["query_meta"]["encounter_id"]))
        for r in shard_rows
    }
    need_local: dict[str, set[int]] = {}
    for r in shard_rows:
        for ev in (r.get("selected_evidence") or [])[: args.risk_top_k]:
            need_local.setdefault(str(ev["source"]), set()).add(int(ev["local_train_index"]))

    test_docs = caer.load_test_docs(args.root / args.task / "dataset_test.jsonl", need_q)
    train_docs_by_local = load_train_docs(args.train_roots, args.source_names, args.task, need_local)
    query_entities = {k: caer.section_entities(v) for k, v in test_docs.items()}
    local_to_global = {
        (str(tr.get("source")), int(tr.get("local_train_index"))): int(tr["train_index"])
        for tr in c_rows
    }
    train_entities: dict[int, set[str]] = {}
    for (src, local_idx), doc in train_docs_by_local.items():
        global_idx = local_to_global.get((src, int(local_idx)))
        if global_idx is not None:
            train_entities[global_idx] = caer.section_entities(doc)

    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.out_jsonl.open("w") as fout:
        for r in shard_rows:
            qm = r["query_meta"]
            qkey = (int(qm["patient_id"]), int(qm["encounter_id"]))
            q_trace = q_by_key.get(qkey)
            if q_trace is None:
                continue
            q_ent = query_entities.get(qkey, set())
            scored = []
            for cand0 in (r.get("selected_evidence") or [])[: args.risk_top_k]:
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
                sp = caer.sim_parts(q_trace, c_trace, top_k=args.top_factor_k, mode="temporal")
                ent_sim = caer.jaccard(q_ent, train_entities.get(train_index, set()))
                score = caer.base_score(cand, sp, ent_sim, "temporal_motif")
                rec = caer.candidate_record(cand, c_trace, sp, score=score, role=args.method)
                rec["source"] = str(cand0["source"])
                rec["local_train_index"] = int(cand0["local_train_index"])
                rec["entity_overlap"] = float(ent_sim)
                rec["base_mechanism_score"] = float(score)
                scored.append(rec)
            if args.method == "pp_temporal_motif":
                selected = caer.choose_prevalence_preserving(scored, args.top_k)
            else:
                selected = caer.choose_balanced(scored, args.top_k)
            out = {
                "query_meta": {
                    "query_index": int(qm["query_index"]),
                    "patient_id": int(qm["patient_id"]),
                    "encounter_id": int(qm["encounter_id"]),
                    "gold": int(qm["gold"]),
                },
                "task": args.task,
                "method": f"expanded_0_59_CAER_{args.method}",
                "q_lr_prob": float(r["q_lr_prob"]),
                "candidate_limit": args.risk_top_k,
                "selected_train_idx": [int(x["train_index"]) for x in selected],
                "selected_lr_probs": [float(x["candidate_lr_prob"]) for x in selected],
                "selected_known_outcomes": [int(x["known_outcome"]) for x in selected],
                "selected_evidence": selected,
                "all_candidate_scores": sorted(scored, key=lambda x: -float(x["score"]))[: args.risk_top_k],
                "query_trace_summary": {},
            }
            fout.write(json.dumps(out) + "\n")
            n += 1
    print(json.dumps({
        "method": args.method,
        "rows": n,
        "out": str(args.out_jsonl),
        "candidate_traces_available": len(c_by_train),
    }, indent=2), flush=True)


if __name__ == "__main__":
    main()
