#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
from typing import Any

import numpy as np


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--query-root", type=Path, required=True)
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--manifest", type=Path, required=True)
    p.add_argument("--train-roots", type=Path, nargs="+", required=True)
    p.add_argument("--source-names", nargs="+", required=True)
    p.add_argument("--lr-cache", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--top-k-list", default="30,50,100")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    return p.parse_args()


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def row_key(r: dict[str, Any]) -> tuple[int, int]:
    m = r.get("metadata") or {}
    return int(m["patient_id"]), int(m["encounter_id"])


def load_manifest_rows(test_path: Path, manifest_path: Path) -> list[dict[str, Any]]:
    manifest = json.load(manifest_path.open())
    keys = list(zip([int(x) for x in manifest["patient_ids"]], [int(x) for x in manifest["encounter_ids"]]))
    want = set(keys)
    by_key: dict[tuple[int, int], dict[str, Any]] = {}
    with test_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            k = row_key(r)
            if k in want:
                by_key[k] = r
                if len(by_key) >= len(want):
                    break
    return [by_key[k] for k in keys]


def load_train_pool(paths: list[Path], source_names: list[str], task: str, coef: np.ndarray, intercept: float) -> dict[str, Any]:
    embs = []
    meta: list[dict[str, Any]] = []
    for src, root in zip(source_names, paths):
        train_path = root / task / "dataset_train.jsonl"
        local_idx = -1
        with train_path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                r = json.loads(line)
                emb = r.get("history_clmbr_embedding")
                if emb is None or len(emb) != len(coef):
                    continue
                local_idx += 1
                m = r.get("metadata") or {}
                embs.append(emb)
                meta.append({
                    "source": src,
                    "local_train_index": local_idx,
                    "patient_id": int(m["patient_id"]),
                    "encounter_id": int(m["encounter_id"]),
                    "gold": int(r["labels"][task]),
                })
    x = np.asarray(embs, dtype=np.float32)
    logits = x @ coef.astype(np.float32) + np.float32(intercept)
    probs = sigmoid(logits.astype(np.float64)).astype(np.float32)
    return {"x": x, "logits": logits.astype(np.float32), "probs": probs, "meta": meta}


def make_record(q_idx: int, q: dict[str, Any], q_prob: float, candidates: list[dict[str, Any]], top_k: int) -> dict[str, Any]:
    m = q.get("metadata") or {}
    selected = []
    for rank, c in enumerate(candidates[:top_k], start=1):
        abs_delta = abs(float(c["lr_prob"]) - q_prob)
        risk_proximity = math.exp(-abs_delta / 0.05)
        selected.append({
            "train_index": int(c["global_train_index"]),
            "source": c["source"],
            "local_train_index": int(c["local_train_index"]),
            "patient_id": int(c["patient_id"]),
            "encounter_id": int(c["encounter_id"]),
            "rank": rank,
            "known_outcome": int(c["gold"]),
            "candidate_lr_prob": float(c["lr_prob"]),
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
            "evidence_role": f"expanded_l0_top{top_k}",
        })
    return {
        "query_meta": {
            "query_index": q_idx,
            "patient_id": int(m["patient_id"]),
            "encounter_id": int(m["encounter_id"]),
            "gold": int(q["labels"]["Readmission30d"]),
        },
        "task": "Readmission30d",
        "method": f"expanded_0_59_L0_top{top_k}",
        "q_lr_prob": float(q_prob),
        "candidate_limit": top_k,
        "selected_train_idx": [int(x["train_index"]) for x in selected],
        "selected_lr_probs": [float(x["candidate_lr_prob"]) for x in selected],
        "selected_known_outcomes": [int(x["known_outcome"]) for x in selected],
        "selected_evidence": selected,
        "all_candidate_scores": selected,
        "query_trace_summary": {},
    }


def main() -> None:
    args = parse_args()
    if len(args.train_roots) != len(args.source_names):
        raise SystemExit("--train-roots and --source-names must have same length")
    topks = [int(x) for x in args.top_k_list.split(",") if x.strip()]
    max_k = max(topks)
    cache = np.load(args.lr_cache, allow_pickle=True)
    coef = np.asarray(cache["coef"], dtype=np.float32)
    intercept = float(np.asarray(cache["intercept"]).reshape(-1)[0])

    q_rows = load_manifest_rows(args.query_root / args.task / "dataset_test.jsonl", args.manifest)
    start = args.shard_index * len(q_rows) // args.num_shards
    end = (args.shard_index + 1) * len(q_rows) // args.num_shards
    q_rows = q_rows[start:end]
    pool = load_train_pool(args.train_roots, args.source_names, args.task, coef, intercept)
    cand_probs = pool["probs"]
    cand_meta = pool["meta"]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    outs = {
        k: (args.out_dir / f"expanded_L0_top{k}.shard_{args.shard_index}of{args.num_shards}.jsonl").open("w")
        for k in topks
    }
    try:
        for local_i, q in enumerate(q_rows):
            q_idx = start + local_i
            q_emb = np.asarray(q["history_clmbr_embedding"], dtype=np.float32)
            q_prob = float(sigmoid(np.asarray([float(q_emb @ coef + intercept)]))[0])
            idx = np.argpartition(np.abs(cand_probs - q_prob), max_k - 1)[:max_k]
            idx = idx[np.argsort(np.abs(cand_probs[idx] - q_prob))]
            candidates = []
            for global_idx in idx:
                c = dict(cand_meta[int(global_idx)])
                c["global_train_index"] = int(global_idx)
                c["lr_prob"] = float(cand_probs[int(global_idx)])
                candidates.append(c)
            for k in topks:
                outs[k].write(json.dumps(make_record(q_idx, q, q_prob, candidates, k)) + "\n")
    finally:
        for f in outs.values():
            f.close()
    print(json.dumps({
        "rows": len(q_rows),
        "pool_size": len(cand_meta),
        "topks": topks,
        "shard": args.shard_index,
        "num_shards": args.num_shards,
        "out_dir": str(args.out_dir),
    }, indent=2))


if __name__ == "__main__":
    main()
