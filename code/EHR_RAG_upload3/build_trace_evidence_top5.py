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
    p.add_argument("--trace-dir", type=Path, required=True)
    p.add_argument("--out-jsonl", type=Path, required=True)
    p.add_argument("--out-rerank-decisions", type=Path, default=None)
    p.add_argument("--candidate-limit", type=int, default=10)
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


def event_weight_map(events: list[dict[str, Any]], *, sign: str, top_k: int) -> dict[str, float]:
    out: dict[str, float] = {}
    for ev in events[:top_k]:
        code = ev.get("code") or str(ev.get("token", "")).split(" || ")[0]
        if not code:
            continue
        v = float(ev.get("trace_contribution", ev.get("contribution", 0.0)))
        if sign == "pos" and v <= 0:
            continue
        if sign == "neg" and v >= 0:
            continue
        out[str(code)] = max(out.get(str(code), 0.0), abs(v))
    return out


def recent_weight_map(events: list[dict[str, Any]], top_k: int) -> dict[str, float]:
    out: dict[str, float] = {}
    for ev in events[:top_k]:
        code = ev.get("code") or str(ev.get("token", "")).split(" || ")[0]
        if not code:
            continue
        v = abs(float(ev.get("trace_contribution", ev.get("contribution", 0.0))))
        hours = ev.get("hours_before_anchor")
        if hours is None:
            recency = 0.25
        elif float(hours) <= 24:
            recency = 1.0
        elif float(hours) <= 7 * 24:
            recency = 0.8
        elif float(hours) <= 30 * 24:
            recency = 0.55
        else:
            recency = 0.25
        out[str(code)] = max(out.get(str(code), 0.0), v * recency)
    return out


def overlap(a: dict[str, float], b: dict[str, float]) -> float:
    if not a or not b:
        return 0.0
    denom = sum(a.values()) + 1e-8
    return sum(min(v, b[k]) for k, v in a.items() if k in b) / denom


def matched_codes(a: dict[str, float], b: dict[str, float], limit: int = 8) -> list[str]:
    scored = [(k, min(v, b[k])) for k, v in a.items() if k in b]
    scored.sort(key=lambda kv: -kv[1])
    return [k for k, _ in scored[:limit]]


def brief_events(events: list[dict[str, Any]], n: int = 5) -> list[str]:
    out = []
    for ev in events[:n]:
        v = float(ev.get("trace_contribution", ev.get("contribution", 0.0)))
        out.append(
            f"{ev.get('display')} at {ev.get('relative_time_text')} ({v:+.3f})"
        )
    return out


def profile(row: dict[str, Any], top_k: int) -> dict[str, Any]:
    pos = event_weight_map(row.get("top_pos_events", []), sign="pos", top_k=top_k)
    neg = event_weight_map(row.get("top_neg_events", []), sign="neg", top_k=top_k)
    recent = recent_weight_map(row.get("most_recent_top_events", []), top_k=top_k)
    remote = recent_weight_map(row.get("remote_top_events", []), top_k=top_k)
    return {
        "pos": pos,
        "neg": neg,
        "recent": recent,
        "remote": remote,
    }


def score_candidate(
    q_trace: dict[str, Any],
    c_trace: dict[str, Any],
    cand_meta: dict[str, Any],
    *,
    top_factor_k: int,
) -> dict[str, Any]:
    qp = profile(q_trace, top_factor_k)
    cp = profile(c_trace, top_factor_k)
    pos_overlap = overlap(qp["pos"], cp["pos"])
    neg_overlap = overlap(qp["neg"], cp["neg"])
    recent_overlap = overlap(qp["recent"], cp["recent"])
    remote_overlap = overlap(qp["remote"], cp["remote"])
    contradiction = 0.5 * (
        overlap(qp["pos"], cp["neg"]) + overlap(qp["neg"], cp["pos"])
    )
    signed_overlap = 0.5 * (pos_overlap + neg_overlap)
    abs_delta = float(cand_meta.get("abs_delta_lr", abs(
        float(c_trace.get("lr_prob", 0.0)) - float(q_trace.get("lr_prob", 0.0))
    )))
    risk_proximity = math.exp(-abs_delta / 0.05)
    rank = int(cand_meta.get("rank", 999))
    rank_bonus = 1.0 / max(rank, 1)
    score = (
        0.42 * signed_overlap
        + 0.22 * recent_overlap
        + 0.12 * remote_overlap
        + 0.18 * risk_proximity
        + 0.06 * rank_bonus
        - 0.18 * contradiction
    )
    return {
        "train_index": int(cand_meta["train_index"]),
        "patient_id": int(cand_meta["patient_id"]),
        "encounter_id": int(cand_meta["encounter_id"]),
        "rank": rank,
        "known_outcome": int(cand_meta["gold"]),
        "candidate_lr_prob": float(cand_meta["lr_prob"]),
        "abs_delta_lr": abs_delta,
        "score": float(score),
        "signed_trace_overlap": float(signed_overlap),
        "positive_driver_overlap": float(pos_overlap),
        "negative_driver_overlap": float(neg_overlap),
        "recent_trace_overlap": float(recent_overlap),
        "remote_trace_overlap": float(remote_overlap),
        "opposing_trace_overlap": float(contradiction),
        "risk_proximity": float(risk_proximity),
        "matched_positive_codes": matched_codes(qp["pos"], cp["pos"]),
        "matched_negative_codes": matched_codes(qp["neg"], cp["neg"]),
        "matched_recent_codes": matched_codes(qp["recent"], cp["recent"]),
        "candidate_top_risk_increasing": brief_events(c_trace.get("top_pos_events", [])),
        "candidate_top_risk_decreasing": brief_events(c_trace.get("top_neg_events", [])),
        "candidate_most_recent_trace": brief_events(c_trace.get("most_recent_top_events", [])),
    }


def select_top5(scored: list[dict[str, Any]], top_k: int) -> list[dict[str, Any]]:
    selected: list[dict[str, Any]] = []
    used: set[int] = set()

    def add_best(role: str, rows: list[dict[str, Any]], key) -> None:
        nonlocal selected, used
        if len(selected) >= top_k:
            return
        pool = [r for r in rows if int(r["train_index"]) not in used]
        if not pool:
            return
        best = max(pool, key=key)
        best = dict(best)
        best["evidence_role"] = role
        selected.append(best)
        used.add(int(best["train_index"]))

    rows = sorted(scored, key=lambda r: -float(r["score"]))
    add_best("primary_same_mechanism", rows, lambda r: r["score"])
    add_best("positive_outcome_support", [r for r in rows if r["known_outcome"] == 1], lambda r: r["score"])
    add_best("negative_outcome_contrast", [r for r in rows if r["known_outcome"] == 0], lambda r: r["score"])
    add_best("recent_trace_match", rows, lambda r: (r["recent_trace_overlap"], r["score"]))
    add_best("mechanism_check_low_opposition", rows, lambda r: (r["signed_trace_overlap"] - r["opposing_trace_overlap"], r["score"]))
    while len(selected) < top_k:
        add_best("score_fill", rows, lambda r: r["score"])
        if len(used) >= len(rows):
            break
    return selected[:top_k]


def main() -> None:
    args = parse_args()
    q_rows = read_jsonl_many(str(args.trace_dir / "readmission_trace_query.*.jsonl"))
    c_rows = read_jsonl_many(str(args.trace_dir / "readmission_trace_candidate_index.*.jsonl"))
    map_rows = read_jsonl_many(str(args.trace_dir / "readmission_trace_risk_top30.*.jsonl"))
    q_by_key = {key_patient(r): r for r in q_rows}
    c_by_train = {int(r["train_index"]): r for r in c_rows}
    args.out_jsonl.parent.mkdir(parents=True, exist_ok=True)
    rerank_path = args.out_rerank_decisions
    if rerank_path is not None:
        rerank_path.parent.mkdir(parents=True, exist_ok=True)

    n_written = 0
    with args.out_jsonl.open("w") as fout, (
        rerank_path.open("w") if rerank_path is not None else open("/dev/null", "w")
    ) as rout:
        for m in sorted(map_rows, key=lambda r: int(r["query_index"])):
            qkey = (int(m["patient_id"]), int(m["encounter_id"]))
            q_trace = q_by_key.get(qkey)
            if q_trace is None:
                continue
            scored = []
            for cand in m.get("candidates", [])[: args.candidate_limit]:
                c_trace = c_by_train.get(int(cand["train_index"]))
                if c_trace is None:
                    continue
                scored.append(score_candidate(
                    q_trace, c_trace, cand, top_factor_k=args.top_factor_k
                ))
            scored.sort(key=lambda r: -float(r["score"]))
            selected = select_top5(scored, args.top_k)
            rec = {
                "query_meta": {
                    "query_index": int(m["query_index"]),
                    "patient_id": int(m["patient_id"]),
                    "encounter_id": int(m["encounter_id"]),
                    "gold": int(m["gold"]),
                },
                "task": q_trace.get("task", "Readmission30d"),
                "method": "A_trace_top10_deterministic_evidence_top5",
                "q_lr_prob": float(m["lr_prob"]),
                "candidate_limit": args.candidate_limit,
                "selected_train_idx": [int(x["train_index"]) for x in selected],
                "selected_lr_probs": [float(x["candidate_lr_prob"]) for x in selected],
                "selected_known_outcomes": [int(x["known_outcome"]) for x in selected],
                "selected_evidence": selected,
                "all_candidate_scores": scored,
                "query_trace_summary": {
                    "risk_increasing": brief_events(q_trace.get("top_pos_events", []), 8),
                    "risk_decreasing": brief_events(q_trace.get("top_neg_events", []), 8),
                    "most_recent": brief_events(q_trace.get("most_recent_top_events", []), 8),
                },
            }
            fout.write(json.dumps(rec) + "\n")
            if rerank_path is not None:
                rout.write(json.dumps({
                    "query_meta": rec["query_meta"],
                    "task": rec["task"],
                    "q_lr_prob": rec["q_lr_prob"],
                    "selected_train_idx": rec["selected_train_idx"],
                    "selected_lr_probs": rec["selected_lr_probs"],
                    "selected_known_outcomes": rec["selected_known_outcomes"],
                    "rerank_status": "trace_deterministic_top5",
                    "all_candidate_scores": scored,
                    "selected_evidence": selected,
                }) + "\n")
            n_written += 1
    print(f"[done] wrote {n_written} query evidence rows to {args.out_jsonl}")
    if rerank_path is not None:
        print(f"[done] wrote rerank decisions to {rerank_path}")


if __name__ == "__main__":
    main()
