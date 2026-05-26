#!/usr/bin/env python3
from __future__ import annotations

import argparse
import glob
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(
        "/path/to/project/results_all/s1_ehrshot/batch_0_19"
    ))
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--method", required=True, choices=[
        "car",
        "entity_car",
        "temporal_motif",
        "prototype_car",
        "intent_car",
        "pp_car",
        "pp_entity_car",
        "pp_temporal_motif",
    ])
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--risk-top-k", type=int, default=30)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--top-factor-k", type=int, default=12)
    return p.parse_args()


def read_jsonl_many(pattern: str) -> list[dict[str, Any]]:
    rows = []
    for path in sorted(glob.glob(pattern)):
        with open(path) as f:
            for line in f:
                if line.strip():
                    rows.append(json.loads(line))
    return rows


def key_patient(r: dict[str, Any]) -> tuple[int, int]:
    return int(r["patient_id"]), int(r["encounter_id"])


def row_key_from_dataset(r: dict[str, Any]) -> tuple[int, int]:
    m = r.get("metadata") or {}
    return int(m["patient_id"]), int(m["encounter_id"])


def load_test_docs(path: Path, needed: set[tuple[int, int]]) -> dict[tuple[int, int], str]:
    out: dict[tuple[int, int], str] = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = row_key_from_dataset(r)
            if k in needed:
                out[k] = r.get("history_document", "")
                if len(out) >= len(needed):
                    break
    return out


def load_train_docs(path: Path, needed_train_idx: set[int]) -> dict[int, str]:
    out: dict[int, str] = {}
    filtered_idx = -1
    with path.open() as f:
        for line in f:
            if '"history_clmbr_embedding"' not in line:
                continue
            filtered_idx += 1
            if filtered_idx not in needed_train_idx:
                continue
            r = json.loads(line)
            out[filtered_idx] = r.get("history_document", "")
            if len(out) >= len(needed_train_idx):
                break
    return out


def clean_term(s: str) -> str:
    s = s.lower()
    s = re.sub(r"\b\d+(\.\d+)?\b", " ", s)
    s = re.sub(r"[^a-z0-9/+\- ]+", " ", s)
    s = re.sub(r"\s+", " ", s).strip()
    return s[:80]


def section_entities(doc: str) -> set[str]:
    entities: set[str] = set()
    patterns = {
        "dx": r"Diagnoses:\n((?:\s+- .+\n?){1,12})",
        "proc": r"Procedures:\n((?:\s+- .+\n?){1,8})",
        "med": r"Medications:\n((?:\s+- .+\n?){1,16})",
        "lab": r"Abnormal lab measurements:\n((?:\s+- .+\n?){1,12})",
    }
    for prefix, pat in patterns.items():
        m = re.search(pat, doc)
        if not m:
            continue
        for line in m.group(1).splitlines():
            mm = re.match(r"\s+-\s+(.+)", line)
            if not mm:
                continue
            val = mm.group(1)
            if prefix == "lab":
                val = val.split(":", 1)[0]
            if prefix == "med":
                val = re.sub(r"^\d+\s*M?L?\s+", "", val, flags=re.I)
                val = re.split(r"\s+\d", val, maxsplit=1)[0]
            val = clean_term(val)
            if val:
                entities.add(f"{prefix}:{val}")
    return entities


def code_of(ev: dict[str, Any]) -> str:
    return str(ev.get("code") or str(ev.get("token", "")).split(" || ")[0])


def family(code: str) -> str:
    if "/" not in code:
        return code
    prefix, rest = code.split("/", 1)
    if prefix == "LOINC":
        return code
    if prefix == "RxNorm":
        return code
    if prefix == "SNOMED":
        return f"SNOMED/{rest[:4]}"
    return code


def time_bin(ev: dict[str, Any]) -> str:
    h = ev.get("hours_before_anchor")
    if h is None:
        return "unknown"
    h = float(h)
    if h <= 24:
        return "d0_1"
    if h <= 7 * 24:
        return "d2_7"
    if h <= 30 * 24:
        return "d8_30"
    if h <= 365 * 24:
        return "m1_12"
    return "remote"


def weight_map(events: list[dict[str, Any]], *, sign: str | None, top_k: int, mode: str) -> dict[str, float]:
    out: dict[str, float] = {}
    for ev in events[:top_k]:
        code = code_of(ev)
        if not code:
            continue
        v = float(ev.get("trace_contribution", ev.get("contribution", 0.0)))
        if sign == "pos" and v <= 0:
            continue
        if sign == "neg" and v >= 0:
            continue
        if mode == "exact":
            key = code
        elif mode == "family":
            key = family(code)
        elif mode == "temporal":
            key = f"{family(code)}|{time_bin(ev)}|{'pos' if v > 0 else 'neg'}"
        else:
            raise ValueError(mode)
        out[key] = max(out.get(key, 0.0), abs(v))
    return out


def overlap(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    denom = sum(a.values()) + 1e-8
    return sum(min(v, b[k]) for k, v in a.items() if k in b) / denom


def jaccard(a: set[str], b: set[str]) -> float:
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)


def matched(a: dict[str, float], b: dict[str, float], limit: int = 8) -> list[str]:
    vals = [(k, min(v, b[k])) for k, v in a.items() if k in b]
    vals.sort(key=lambda x: -x[1])
    return [k for k, _ in vals[:limit]]


def profile(row: dict[str, Any], *, top_k: int, mode: str) -> dict[str, dict[str, float]]:
    return {
        "pos": weight_map(row.get("top_pos_events", []), sign="pos", top_k=top_k, mode=mode),
        "neg": weight_map(row.get("top_neg_events", []), sign="neg", top_k=top_k, mode=mode),
        "recent": weight_map(row.get("most_recent_top_events", []), sign=None, top_k=top_k, mode=mode),
        "remote": weight_map(row.get("remote_top_events", []), sign=None, top_k=top_k, mode=mode),
    }


def sim_parts(q: dict[str, Any], c: dict[str, Any], *, top_k: int, mode: str) -> dict[str, float | list[str]]:
    qp = profile(q, top_k=top_k, mode=mode)
    cp = profile(c, top_k=top_k, mode=mode)
    pos = overlap(qp["pos"], cp["pos"])
    neg = overlap(qp["neg"], cp["neg"])
    recent = overlap(qp["recent"], cp["recent"])
    remote = overlap(qp["remote"], cp["remote"])
    opp = 0.5 * (overlap(qp["pos"], cp["neg"]) + overlap(qp["neg"], cp["pos"]))
    signed = 0.5 * (pos + neg)
    return {
        "signed": signed,
        "positive": pos,
        "negative": neg,
        "recent": recent,
        "remote": remote,
        "opposing": opp,
        "matched_pos": matched(qp["pos"], cp["pos"]),
        "matched_neg": matched(qp["neg"], cp["neg"]),
        "matched_recent": matched(qp["recent"], cp["recent"]),
    }


def brief_events(events: list[dict[str, Any]], n: int = 5) -> list[str]:
    out = []
    for ev in events[:n]:
        v = float(ev.get("trace_contribution", ev.get("contribution", 0.0)))
        out.append(f"{ev.get('display')} at {ev.get('relative_time_text')} ({v:+.3f})")
    return out


def candidate_record(
    cand: dict[str, Any],
    c_trace: dict[str, Any],
    sp: dict[str, Any],
    *,
    score: float,
    role: str,
) -> dict[str, Any]:
    return {
        "train_index": int(cand["train_index"]),
        "patient_id": int(cand["patient_id"]),
        "encounter_id": int(cand["encounter_id"]),
        "rank": int(cand.get("rank", 999)),
        "known_outcome": int(cand["gold"]),
        "candidate_lr_prob": float(cand["lr_prob"]),
        "abs_delta_lr": float(cand.get("abs_delta_lr", 0.0)),
        "score": float(score),
        "signed_trace_overlap": float(sp["signed"]),
        "positive_driver_overlap": float(sp["positive"]),
        "negative_driver_overlap": float(sp["negative"]),
        "recent_trace_overlap": float(sp["recent"]),
        "remote_trace_overlap": float(sp["remote"]),
        "opposing_trace_overlap": float(sp["opposing"]),
        "risk_proximity": float(math.exp(-float(cand.get("abs_delta_lr", 0.0)) / 0.05)),
        "matched_positive_codes": list(sp["matched_pos"]),
        "matched_negative_codes": list(sp["matched_neg"]),
        "matched_recent_codes": list(sp["matched_recent"]),
        "candidate_top_risk_increasing": brief_events(c_trace.get("top_pos_events", [])),
        "candidate_top_risk_decreasing": brief_events(c_trace.get("top_neg_events", [])),
        "candidate_most_recent_trace": brief_events(c_trace.get("most_recent_top_events", [])),
        "evidence_role": role,
    }


def base_score(cand: dict[str, Any], sp: dict[str, Any], entity_sim: float, method: str) -> float:
    risk = math.exp(-float(cand.get("abs_delta_lr", 0.0)) / 0.05)
    rank = 1.0 / max(int(cand.get("rank", 999)), 1)
    trace = 0.34 * float(sp["signed"]) + 0.26 * float(sp["recent"]) + 0.12 * float(sp["remote"]) - 0.20 * float(sp["opposing"])
    if method == "car":
        return 0.46 * risk + 0.18 * rank + 0.36 * trace
    if method == "entity_car":
        return 0.36 * risk + 0.14 * rank + 0.30 * trace + 0.20 * entity_sim
    if method == "temporal_motif":
        return 0.36 * risk + 0.14 * rank + 0.42 * float(sp["recent"]) + 0.08 * float(sp["signed"]) - 0.18 * float(sp["opposing"])
    if method == "prototype_car":
        return 0.38 * risk + 0.12 * rank + 0.34 * trace + 0.16 * entity_sim
    if method == "intent_car":
        coverage = 0.45 * float(sp["recent"]) + 0.35 * float(sp["signed"]) + 0.20 * entity_sim
        return 0.30 * risk + 0.12 * rank + 0.58 * coverage - 0.20 * float(sp["opposing"])
    raise ValueError(method)


def choose_balanced(scored: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    rows = sorted(scored, key=lambda r: -float(r["score"]))
    selected: list[dict[str, Any]] = []
    used: set[int] = set()

    def add(role: str, pool: list[dict[str, Any]], n: int) -> None:
        for r in pool:
            if len(selected) >= top_k or n <= 0:
                return
            if int(r["train_index"]) in used:
                continue
            rr = dict(r)
            rr["evidence_role"] = role
            selected.append(rr)
            used.add(int(rr["train_index"]))
            n -= 1

    pos = [r for r in rows if int(r["known_outcome"]) == 1]
    neg = [r for r in rows if int(r["known_outcome"]) == 0]
    add("counterfactual_positive_mechanism", pos, 2)
    add("counterfactual_negative_mechanism", neg, 2)
    add("nearest_mechanism_reference", rows, 1)
    add("score_fill", rows, top_k - len(selected))
    return selected[:top_k]


def choose_prototype(scored: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    pos_scores = [float(r["base_mechanism_score"]) for r in scored if int(r["known_outcome"]) == 1]
    neg_scores = [float(r["base_mechanism_score"]) for r in scored if int(r["known_outcome"]) == 0]
    pos_support = float(np.mean(sorted(pos_scores, reverse=True)[:5])) if pos_scores else 0.0
    neg_support = float(np.mean(sorted(neg_scores, reverse=True)[:5])) if neg_scores else 0.0
    out = []
    for r in scored:
        rr = dict(r)
        support = pos_support if int(r["known_outcome"]) == 1 else neg_support
        rr["score"] = float(0.65 * support + 0.35 * float(r["score"]))
        out.append(rr)
    return choose_balanced(out, top_k)


def choose_prevalence_preserving(scored: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    rows = sorted(scored, key=lambda r: int(r.get("rank", 999)))
    if not rows:
        return []
    local_pos_rate = float(np.mean([int(r["known_outcome"]) for r in rows]))
    n_pos = int(round(local_pos_rate * top_k))
    if any(int(r["known_outcome"]) == 1 for r in rows):
        n_pos = max(1 if local_pos_rate > 0 else 0, n_pos)
    if any(int(r["known_outcome"]) == 0 for r in rows):
        n_pos = min(top_k - 1 if local_pos_rate < 1 else top_k, n_pos)
    n_neg = top_k - n_pos
    selected: list[dict[str, Any]] = []
    used: set[int] = set()

    def add(role: str, pool: list[dict[str, Any]], n: int) -> None:
        for r in sorted(pool, key=lambda x: -float(x["score"])):
            if n <= 0:
                return
            if int(r["train_index"]) in used:
                continue
            rr = dict(r)
            rr["evidence_role"] = role
            selected.append(rr)
            used.add(int(rr["train_index"]))
            n -= 1

    pos = [r for r in scored if int(r["known_outcome"]) == 1]
    neg = [r for r in scored if int(r["known_outcome"]) == 0]
    add("prevalence_preserved_positive_mechanism", pos, n_pos)
    add("prevalence_preserved_negative_mechanism", neg, n_neg)
    if len(selected) < top_k:
        add("prevalence_preserved_rank_fill", rows, top_k - len(selected))
    selected.sort(key=lambda r: (int(r["known_outcome"]) == 0, -float(r["score"])))
    return selected[:top_k]


def main() -> None:
    args = parse_args()
    risk_rows = read_jsonl_many(str(args.trace_dir / "readmission_trace_risk_top30.*.jsonl"))
    q_rows = read_jsonl_many(str(args.trace_dir / "readmission_trace_query.*.jsonl"))
    c_rows = read_jsonl_many(str(args.trace_dir / "readmission_trace_candidate_index.*.jsonl"))
    q_by_key = {key_patient(r): r for r in q_rows}
    c_by_train = {int(r["train_index"]): r for r in c_rows}

    risk_rows = sorted(risk_rows, key=lambda r: int(r["query_index"]))
    start = args.shard_index * len(risk_rows) // args.num_shards
    end = (args.shard_index + 1) * len(risk_rows) // args.num_shards
    shard_rows = risk_rows[start:end]

    need_q = {(int(r["patient_id"]), int(r["encounter_id"])) for r in shard_rows}
    need_train = {
        int(c["train_index"])
        for r in shard_rows
        for c in list(r.get("candidates", []))[: args.risk_top_k]
    }
    test_docs = load_test_docs(args.root / args.task / "dataset_test.jsonl", need_q)
    train_docs = load_train_docs(args.root / args.task / "dataset_train.jsonl", need_train)
    query_entities = {k: section_entities(v) for k, v in test_docs.items()}
    train_entities = {k: section_entities(v) for k, v in train_docs.items()}

    trace_mode = "temporal" if args.method in {"temporal_motif", "pp_temporal_motif"} else "family"
    base_method = {
        "pp_car": "car",
        "pp_entity_car": "entity_car",
        "pp_temporal_motif": "temporal_motif",
    }.get(args.method, args.method)
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    n = 0
    with args.out_jsonl.open("w") as fout:
        for r in shard_rows:
            qkey = (int(r["patient_id"]), int(r["encounter_id"]))
            q_trace = q_by_key.get(qkey)
            if q_trace is None:
                continue
            q_ent = query_entities.get(qkey, set())
            scored = []
            for cand in list(r.get("candidates", []))[: args.risk_top_k]:
                c_trace = c_by_train.get(int(cand["train_index"]))
                if c_trace is None:
                    continue
                sp = sim_parts(q_trace, c_trace, top_k=args.top_factor_k, mode=trace_mode)
                ent_sim = jaccard(q_ent, train_entities.get(int(cand["train_index"]), set()))
                score = base_score(cand, sp, ent_sim, base_method)
                rec = candidate_record(
                    cand,
                    c_trace,
                    sp,
                    score=score,
                    role=args.method,
                )
                rec["entity_overlap"] = float(ent_sim)
                rec["base_mechanism_score"] = float(score)
                scored.append(rec)
            if args.method.startswith("pp_"):
                selected = choose_prevalence_preserving(scored, args.top_k)
            elif args.method == "prototype_car":
                selected = choose_prototype(scored, args.top_k)
            else:
                selected = choose_balanced(scored, args.top_k)
            out = {
                "query_meta": {
                    "query_index": int(r["query_index"]),
                    "patient_id": int(r["patient_id"]),
                    "encounter_id": int(r["encounter_id"]),
                    "gold": int(r["gold"]),
                },
                "task": args.task,
                "method": f"CAER_{args.method}",
                "q_lr_prob": float(r["lr_prob"]),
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
        "out": str(args.out_jsonl),
        "rows": n,
        "shard": args.shard_index,
        "num_shards": args.num_shards,
    }, indent=2))


if __name__ == "__main__":
    main()
