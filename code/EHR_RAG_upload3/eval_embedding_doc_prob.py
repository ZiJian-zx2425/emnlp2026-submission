#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


def extract_probability(row: dict[str, Any]) -> tuple[float | None, str]:
    parsed = row.get("parsed")
    if isinstance(parsed, dict) and "probability" in parsed:
        try:
            p = float(parsed["probability"])
            if 0.0 <= p <= 1.0:
                return p, "parsed"
        except Exception:
            pass
    text = str(row.get("raw_text") or row.get("response") or row.get("text") or "")
    for m in reversed(list(re.finditer(r"\{[^{}]*\}", text, re.S))):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        if "probability" in obj:
            try:
                p = float(obj["probability"])
                if 0.0 <= p <= 1.0:
                    return p, "json"
            except Exception:
                pass
    m = re.search(r'"?probability"?\s*[:=]\s*([0-9]*\.?[0-9]+)', text, re.I)
    if m:
        try:
            p = float(m.group(1))
            if 0.0 <= p <= 1.0:
                return p, "regex"
        except Exception:
            pass
    return None, "parse_failed"


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    pred = (s >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "auprc": float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else float("nan"),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "brier": float(brier_score_loss(y, s)),
        "mean_score": float(np.mean(s)),
    }


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--raw-jsonl", type=Path, nargs="+", required=True)
    p.add_argument("--prompts-jsonl", type=Path, required=True)
    p.add_argument("--out-csv", type=Path, required=True)
    p.add_argument("--method", required=True)
    p.add_argument("--fallback-score", type=float, default=0.5)
    args = p.parse_args()

    prompts = {}
    for line in args.prompts_jsonl.open():
        if line.strip():
            r = json.loads(line)
            prompts[int(r["index"])] = r

    raw_by_idx = {}
    for raw_path in args.raw_jsonl:
        if not raw_path.exists():
            continue
        for line in raw_path.open():
            if line.strip():
                r = json.loads(line)
                raw_by_idx[int(r["index"])] = r

    rows = []
    parse_counts: dict[str, int] = {}
    for idx in sorted(prompts):
        p_row = prompts[idx]
        raw = raw_by_idx.get(idx)
        if raw is None:
            prob, status = None, "missing"
        else:
            prob, status = extract_probability(raw)
        parse_counts[status] = parse_counts.get(status, 0) + 1
        score = args.fallback_score if prob is None else prob
        rows.append({
            "index": idx,
            "gold": int(p_row["gold"]),
            "llm_prob": float(score),
            "q_lr_prob": float(p_row["q_lr_prob"]),
            "neighbor_vote": float(np.mean([int(x) for x in p_row["neighbor_outcome"]])),
            "status": status,
        })

    y = np.asarray([r["gold"] for r in rows], dtype=int)
    out_rows = []
    for name, scores in [
        (args.method, np.asarray([r["llm_prob"] for r in rows], dtype=float)),
        ("clmbr_lr_same_500", np.asarray([r["q_lr_prob"] for r in rows], dtype=float)),
        ("embedding_neighbor_vote_top5", np.asarray([r["neighbor_vote"] for r in rows], dtype=float)),
    ]:
        m = metrics(y, scores)
        out_rows.append({
            "method": name,
            "n": len(rows),
            "pos": int(y.sum()),
            **m,
            "parse_counts": json.dumps(parse_counts, sort_keys=True) if name == args.method else "",
        })

    args.out_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.out_csv.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(out_rows[0].keys()))
        w.writeheader()
        w.writerows(out_rows)
    print(f"[wrote] {args.out_csv}")
    for r in out_rows:
        print(json.dumps(r, ensure_ascii=False))


if __name__ == "__main__":
    main()
