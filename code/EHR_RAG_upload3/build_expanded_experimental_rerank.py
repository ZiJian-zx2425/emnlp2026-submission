#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import importlib.util
import json
import math
import sys
from pathlib import Path
from typing import Any


CAER_MOD = Path(__file__).with_name("build_caer_retrieval_evidence.py")
METHODS = [
    "attr_gated_top12",
    "doc_grounded_attr_overlap",
    "adaptive_risk_low_mid_high",
    "same_logit_same_mechanism",
    "rrf_l0_attr_doc_temporal",
    "mechanism_diverse_top5",
    "l0_heavy_attr_tiebreak",
    "l0_heavy_doc_tiebreak",
    "l0_heavy_adaptive_tiebreak",
    "top8_attr_gated",
    "top10_doc_gated",
    "rank_window_rrf_top12",
    "l0_safe_mechanism_boost",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, required=True)
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--expanded-l0-jsonl", type=Path, required=True)
    p.add_argument("--query-trace-dir", type=Path, required=True)
    p.add_argument("--candidate-trace-dir", type=Path, required=True)
    p.add_argument("--train-roots", type=Path, nargs="+", required=True)
    p.add_argument("--source-names", nargs="+", required=True)
    p.add_argument("--method", required=True, choices=METHODS)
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


def load_train_docs(paths: list[Path], source_names: list[str], task: str, needed: dict[str, set[int]]) -> dict[tuple[str, int], str]:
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


def rank_scores(vals: list[tuple[int, float]], reverse: bool = True) -> dict[int, int]:
    vals = sorted(vals, key=lambda x: x[1], reverse=reverse)
    return {idx: rank + 1 for rank, (idx, _) in enumerate(vals)}


def mechanism_key(row: dict[str, Any]) -> str:
    for key in ("matched_recent_codes", "matched_positive_codes", "matched_negative_codes"):
        vals = row.get(key) or []
        if vals:
            token = str(vals[0]).split("|", 1)[0]
            return token.split("/", 1)[0] + ":" + token[:24]
    for vals in (
        row.get("candidate_most_recent_trace") or [],
        row.get("candidate_top_risk_increasing") or [],
        row.get("candidate_top_risk_decreasing") or [],
    ):
        if vals:
            token = str(vals[0]).split(" ", 1)[0]
            return token.split("/", 1)[0] + ":" + token[:24]
    return "unknown"


def select_top(rows: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    return sorted(rows, key=lambda x: -float(x["score"]))[:top_k]


def select_mmr(rows: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    pool = sorted(rows, key=lambda x: -float(x["score"]))
    selected: list[dict[str, Any]] = []
    used_keys: set[str] = set()
    while pool and len(selected) < top_k:
        best_i = 0
        best_score = -1e9
        for i, row in enumerate(pool):
            key = mechanism_key(row)
            penalty = 0.18 if key in used_keys and key != "unknown" else 0.0
            val = float(row["score"]) - penalty
            if val > best_score:
                best_score = val
                best_i = i
        chosen = pool.pop(best_i)
        chosen = dict(chosen)
        chosen["score"] = float(best_score)
        chosen["evidence_role"] = "mechanism_diverse"
        selected.append(chosen)
        used_keys.add(mechanism_key(chosen))
    return selected


def score_rows(rows: list[dict[str, Any]], method: str, q_lr_prob: float) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    risk_ranks = rank_scores([(i, -float(r["abs_delta_lr"])) for i, r in enumerate(rows)])
    signed_ranks = rank_scores([(i, float(r["signed_trace_overlap"])) for i, r in enumerate(rows)])
    recent_ranks = rank_scores([(i, float(r["recent_trace_overlap"])) for i, r in enumerate(rows)])
    entity_ranks = rank_scores([(i, float(r.get("entity_overlap", 0.0))) for i, r in enumerate(rows)])
    temporal_ranks = rank_scores([
        (i, float(r["recent_trace_overlap"]) + 0.5 * float(r["signed_trace_overlap"]) - float(r["opposing_trace_overlap"]))
        for i, r in enumerate(rows)
    ])
    for i, row in enumerate(rows):
        r = dict(row)
        risk = float(r["risk_proximity"])
        signed = float(r["signed_trace_overlap"])
        pos = float(r["positive_driver_overlap"])
        neg = float(r["negative_driver_overlap"])
        recent = float(r["recent_trace_overlap"])
        remote = float(r["remote_trace_overlap"])
        opp = float(r["opposing_trace_overlap"])
        ent = float(r.get("entity_overlap", 0.0))
        mech = 0.38 * signed + 0.34 * recent + 0.12 * remote - 0.20 * opp
        if method == "attr_gated_top12":
            if int(r["rank"]) > 12:
                continue
            score = 0.72 * risk + 0.28 * mech
        elif method == "doc_grounded_attr_overlap":
            grounded = mech * (0.5 + ent)
            score = 0.58 * risk + 0.27 * grounded + 0.15 * ent
        elif method == "adaptive_risk_low_mid_high":
            if q_lr_prob >= 0.50:
                intent = 0.52 * pos + 0.30 * recent + 0.10 * ent - 0.18 * opp
            elif q_lr_prob < 0.20:
                intent = 0.48 * neg + 0.28 * recent + 0.12 * ent - 0.12 * opp
            else:
                intent = 0.34 * signed + 0.34 * recent + 0.12 * ent - 0.16 * opp
            score = 0.62 * risk + 0.38 * intent
        elif method == "same_logit_same_mechanism":
            score = 0.78 * risk + 0.22 * max(mech, 0.0)
        elif method == "rrf_l0_attr_doc_temporal":
            score = sum(
                1.0 / (20.0 + rank)
                for rank in (
                    risk_ranks[i],
                    signed_ranks[i],
                    recent_ranks[i],
                    entity_ranks[i],
                    temporal_ranks[i],
                )
            )
        elif method == "mechanism_diverse_top5":
            score = 0.60 * risk + 0.28 * mech + 0.12 * ent
        elif method == "l0_heavy_attr_tiebreak":
            score = 0.92 * risk + 0.08 * max(mech, 0.0)
        elif method == "l0_heavy_doc_tiebreak":
            score = 0.90 * risk + 0.06 * max(mech, 0.0) + 0.04 * ent
        elif method == "l0_heavy_adaptive_tiebreak":
            if q_lr_prob >= 0.50:
                intent = 0.55 * pos + 0.25 * recent + 0.10 * ent - 0.10 * opp
            elif q_lr_prob < 0.20:
                intent = 0.55 * neg + 0.25 * recent + 0.10 * ent - 0.08 * opp
            else:
                intent = 0.36 * signed + 0.34 * recent + 0.10 * ent - 0.10 * opp
            score = 0.88 * risk + 0.12 * max(intent, 0.0)
        elif method == "top8_attr_gated":
            if int(r["rank"]) > 8:
                continue
            score = 0.84 * risk + 0.16 * max(mech, 0.0)
        elif method == "top10_doc_gated":
            if int(r["rank"]) > 10:
                continue
            score = 0.82 * risk + 0.10 * max(mech, 0.0) + 0.08 * ent
        elif method == "rank_window_rrf_top12":
            if int(r["rank"]) > 12:
                continue
            score = (
                2.2 / (20.0 + risk_ranks[i])
                + 0.8 / (20.0 + signed_ranks[i])
                + 0.8 / (20.0 + recent_ranks[i])
                + 0.5 / (20.0 + entity_ranks[i])
                + 0.7 / (20.0 + temporal_ranks[i])
            )
        elif method == "l0_safe_mechanism_boost":
            rank_penalty = 0.0 if int(r["rank"]) <= 5 else 0.025 * (int(r["rank"]) - 5)
            score = risk + 0.045 * max(mech, 0.0) + 0.025 * ent - rank_penalty
        else:
            raise ValueError(method)
        r["score"] = float(score)
        r["base_mechanism_score"] = float(mech)
        r["evidence_role"] = method
        out.append(r)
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

    need_q = {(int(r["query_meta"]["patient_id"]), int(r["query_meta"]["encounter_id"])) for r in shard_rows}
    need_local: dict[str, set[int]] = {}
    for r in shard_rows:
        for ev in (r.get("selected_evidence") or [])[: args.risk_top_k]:
            need_local.setdefault(str(ev["source"]), set()).add(int(ev["local_train_index"]))
    test_docs = caer.load_test_docs(args.root / args.task / "dataset_test.jsonl", need_q)
    train_docs_by_local = load_train_docs(args.train_roots, args.source_names, args.task, need_local)
    query_entities = {k: caer.section_entities(v) for k, v in test_docs.items()}
    local_to_global = {(str(tr.get("source")), int(tr.get("local_train_index"))): int(tr["train_index"]) for tr in c_rows}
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
            scored_input = []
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
                sp_family = caer.sim_parts(q_trace, c_trace, top_k=args.top_factor_k, mode="family")
                sp_temporal = caer.sim_parts(q_trace, c_trace, top_k=args.top_factor_k, mode="temporal")
                sp = dict(sp_family)
                sp["recent"] = max(float(sp_family["recent"]), float(sp_temporal["recent"]))
                sp["opposing"] = max(float(sp_family["opposing"]), float(sp_temporal["opposing"]))
                sp["matched_recent"] = list(dict.fromkeys(list(sp_family["matched_recent"]) + list(sp_temporal["matched_recent"])))
                ent_sim = caer.jaccard(q_ent, train_entities.get(train_index, set()))
                rec = caer.candidate_record(cand, c_trace, sp, score=0.0, role=args.method)
                rec["source"] = str(cand0["source"])
                rec["local_train_index"] = int(cand0["local_train_index"])
                rec["entity_overlap"] = float(ent_sim)
                scored_input.append(rec)
            scored = score_rows(scored_input, args.method, float(r["q_lr_prob"]))
            selected = select_mmr(scored, args.top_k) if args.method == "mechanism_diverse_top5" else select_top(scored, args.top_k)
            out = {
                "query_meta": {
                    "query_index": int(qm["query_index"]),
                    "patient_id": int(qm["patient_id"]),
                    "encounter_id": int(qm["encounter_id"]),
                    "gold": int(qm["gold"]),
                },
                "task": args.task,
                "method": f"expanded_0_59_experimental_{args.method}",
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
    print(json.dumps({"method": args.method, "rows": n, "out": str(args.out_jsonl)}, indent=2), flush=True)


if __name__ == "__main__":
    main()
