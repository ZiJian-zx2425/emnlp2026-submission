#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    with path.open() as f:
        for line in f:
            if line.strip():
                out.append(json.loads(line))
    return out


def meta_key(row: dict[str, Any]) -> tuple[int, int]:
    md = row.get("metadata") or {}
    return int(md["patient_id"]), int(md["encounter_id"])


def event_code_set(row: dict[str, Any]) -> set[str]:
    out: set[str] = set()
    for ev in row.get("history_events") or []:
        code = ev.get("code")
        if code is not None:
            out.add(str(code))
    return out


def cosine(a: np.ndarray, b: np.ndarray) -> float:
    den = (float(np.linalg.norm(a)) * float(np.linalg.norm(b))) + 1e-12
    return float(np.dot(a, b) / den)


def event_overlap_stats(q_codes: set[str], c_codes: set[str]) -> dict[str, float | int]:
    inter = len(q_codes & c_codes)
    union = len(q_codes | c_codes)
    return {
        "event_intersection_n": inter,
        "query_event_n": len(q_codes),
        "candidate_event_n": len(c_codes),
        "event_union_n": union,
        "event_jaccard_intersection_over_union": float(inter / union) if union else float("nan"),
        "event_overlap_over_query": float(inter / len(q_codes)) if q_codes else float("nan"),
        "event_overlap_over_candidate": float(inter / len(c_codes)) if c_codes else float("nan"),
    }


def mean_float(rows: list[dict[str, Any]], key: str) -> float:
    vals = [float(r[key]) for r in rows if r.get(key) is not None and not np.isnan(float(r[key]))]
    return float(np.mean(vals)) if vals else float("nan")


def percentile_float(rows: list[dict[str, Any]], key: str, q: float) -> float:
    vals = [float(r[key]) for r in rows if r.get(key) is not None and not np.isnan(float(r[key]))]
    return float(np.percentile(vals, q)) if vals else float("nan")


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--dataset", type=Path, default=Path("results_all/s1_ehrshot/batch_0_19/Readmission30d/dataset_all.jsonl"))
    p.add_argument("--l0-dir", type=Path, default=Path("paper/research/analyses/trace/l0_logit_neighbor_readmission"))
    p.add_argument("--prefix", default="repLR500_L0")
    p.add_argument("--out-dir", type=Path, default=Path("paper/research/analyses/trace/l0_clmbr_side_similarity_readmission500"))
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)

    train_rows: list[dict[str, Any]] = []
    query_by_key: dict[tuple[int, int], dict[str, Any]] = {}
    with args.dataset.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            md = row.get("metadata") or {}
            if md.get("split") == "train":
                train_rows.append(row)
            key = (int(md.get("patient_id", -1)), int(md.get("encounter_id", -1)))
            query_by_key[key] = row

    train_emb = [np.asarray(r["history_clmbr_embedding"], dtype=np.float32) for r in train_rows]
    train_events = [event_code_set(r) for r in train_rows]

    detail_rows: list[dict[str, Any]] = []
    summary_rows: list[dict[str, Any]] = []
    for k in [5, 10, 30]:
        l0_path = args.l0_dir / f"{args.prefix}_top{k}.jsonl"
        l0_rows = read_jsonl(l0_path)
        method_rows: list[dict[str, Any]] = []
        for qrec in l0_rows:
            qm = qrec["query_meta"]
            qkey = (int(qm["patient_id"]), int(qm["encounter_id"]))
            qrow = query_by_key[qkey]
            qemb = np.asarray(qrow["history_clmbr_embedding"], dtype=np.float32)
            qevents = event_code_set(qrow)
            idxs = [int(x) for x in qrec["selected_train_idx"][:k]]
            for rank, tidx in enumerate(idxs, start=1):
                trow = train_rows[tidx]
                ev_stats = event_overlap_stats(qevents, train_events[tidx])
                row = {
                    "task": args.task,
                    "method": f"L0_top{k}",
                    "query_index": int(qm["query_index"]),
                    "query_patient_id": int(qm["patient_id"]),
                    "query_encounter_id": int(qm["encounter_id"]),
                    "gold": int(qm["gold"]),
                    "rank": rank,
                    "train_index": tidx,
                    "candidate_patient_id": int((trow.get("metadata") or {}).get("patient_id", -1)),
                    "candidate_encounter_id": int((trow.get("metadata") or {}).get("encounter_id", -1)),
                    "candidate_gold": int((trow.get("labels") or {}).get(args.task, 0) or 0),
                    "q_lr_prob": float(qrec["q_lr_prob"]),
                    "candidate_lr_prob": float(qrec["selected_lr_probs"][rank - 1]),
                    "abs_delta_lr_prob": abs(float(qrec["selected_lr_probs"][rank - 1]) - float(qrec["q_lr_prob"])),
                    "history_clmbr_embedding_cosine": cosine(qemb, train_emb[tidx]),
                    **ev_stats,
                }
                detail_rows.append(row)
                method_rows.append(row)

        summary = {
            "task": args.task,
            "method": f"L0_top{k}",
            "queries": len(l0_rows),
            "neighbor_pairs": len(method_rows),
            "mean_abs_delta_lr_prob": mean_float(method_rows, "abs_delta_lr_prob"),
            "median_abs_delta_lr_prob": percentile_float(method_rows, "abs_delta_lr_prob", 50),
            "mean_history_clmbr_embedding_cosine": mean_float(method_rows, "history_clmbr_embedding_cosine"),
            "p25_history_clmbr_embedding_cosine": percentile_float(method_rows, "history_clmbr_embedding_cosine", 25),
            "p50_history_clmbr_embedding_cosine": percentile_float(method_rows, "history_clmbr_embedding_cosine", 50),
            "p75_history_clmbr_embedding_cosine": percentile_float(method_rows, "history_clmbr_embedding_cosine", 75),
            "mean_event_intersection_n": mean_float(method_rows, "event_intersection_n"),
            "mean_query_event_n": mean_float(method_rows, "query_event_n"),
            "mean_candidate_event_n": mean_float(method_rows, "candidate_event_n"),
            "mean_event_jaccard_intersection_over_union": mean_float(method_rows, "event_jaccard_intersection_over_union"),
            "mean_event_overlap_over_query": mean_float(method_rows, "event_overlap_over_query"),
            "mean_event_overlap_over_candidate": mean_float(method_rows, "event_overlap_over_candidate"),
        }
        summary_rows.append(summary)

    detail_path = args.out_dir / "l0_clmbr_side_similarity_detail.csv"
    summary_path = args.out_dir / "l0_clmbr_side_similarity_summary.csv"
    with detail_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        w.writeheader()
        w.writerows(detail_rows)
    with summary_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)

    print(f"[wrote] {detail_path}")
    print(f"[wrote] {summary_path}")
    for r in summary_rows:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
