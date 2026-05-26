#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path

import numpy as np


OLD_BUILDER = Path(
    "/path/to/project/code/EHR_RAG_upload2/"
    "build_s1_drop_first_visit_moredemo.py"
)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task-dir", type=Path, default=Path(
        "/path/to/project/results_all/s1_ehrshot/"
        "batch_0_19/Readmission30d"
    ))
    p.add_argument("--out-dir", type=Path, default=Path(
        "/path/to/project/paper/research/analyses/"
        "attribution/event_length_quantiles"
    ))
    p.add_argument("--splits", default="train,test")
    p.add_argument("--count-tokenizable", action="store_true")
    return p.parse_args()


def load_old():
    spec = importlib.util.spec_from_file_location("old_builder", str(OLD_BUILDER))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def summarize(arr: np.ndarray) -> dict:
    qs = [0, 0.25, 0.5, 0.75, 0.90, 0.95, 0.99, 0.995, 1.0]
    out = {
        "n": int(len(arr)),
        "mean": float(arr.mean()) if len(arr) else None,
        "std": float(arr.std()) if len(arr) else None,
        "quantiles": {str(q): float(np.quantile(arr, q)) for q in qs} if len(arr) else {},
        "cutoffs": {},
    }
    for cutoff in [200, 512, 1024, 1536, 2048, 4096]:
        out["cutoffs"][str(cutoff)] = {
            "le_pct": float((arr <= cutoff).mean() * 100) if len(arr) else None,
            "gt_pct": float((arr > cutoff).mean() * 100) if len(arr) else None,
        }
    return out


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)
    splits = [x.strip() for x in args.splits.split(",") if x.strip()]

    old = tokenizer = None
    if args.count_tokenizable:
        old = load_old()
        _, tokenizer = old._load_embedding_model(str(old.DEFAULT_CLMBR_MODEL), "cpu")

    raw_by_split: dict[str, list[int]] = {}
    tok_by_split: dict[str, list[int]] = {}
    for split in splits:
        path = args.task_dir / f"dataset_{split}.jsonl"
        raw_lens: list[int] = []
        tok_lens: list[int] = []
        with path.open() as f:
            for i, line in enumerate(f, start=1):
                r = json.loads(line)
                emb = r.get("history_clmbr_embedding")
                if emb is None or len(emb) != 768:
                    continue
                events = r.get("history_events") or []
                raw_lens.append(len(events))
                if args.count_tokenizable:
                    assert old is not None and tokenizer is not None
                    hf_events = old._events_to_hf_events(events)
                    n_tok = sum(
                        1 for ev in hf_events
                        if tokenizer.convert_event_to_token(ev) is not None
                    )
                    tok_lens.append(n_tok)
                if i % 10000 == 0:
                    print(f"[{split}] scanned {i}", flush=True)
        raw_by_split[split] = raw_lens
        tok_by_split[split] = tok_lens

    result = {
        "task_dir": str(args.task_dir),
        "splits": splits,
        "count_tokenizable": bool(args.count_tokenizable),
        "raw_history_events": {},
        "clmbr_tokenizable_events": {},
    }
    all_raw: list[int] = []
    all_tok: list[int] = []
    for split in splits:
        raw_arr = np.asarray(raw_by_split[split], dtype=np.int64)
        result["raw_history_events"][split] = summarize(raw_arr)
        all_raw.extend(raw_by_split[split])
        if args.count_tokenizable:
            tok_arr = np.asarray(tok_by_split[split], dtype=np.int64)
            result["clmbr_tokenizable_events"][split] = summarize(tok_arr)
            all_tok.extend(tok_by_split[split])
    result["raw_history_events"]["combined"] = summarize(np.asarray(all_raw, dtype=np.int64))
    if args.count_tokenizable:
        result["clmbr_tokenizable_events"]["combined"] = summarize(
            np.asarray(all_tok, dtype=np.int64)
        )

    out_json = args.out_dir / "readmission_batch_0_19_event_length_quantiles.json"
    out_json.write_text(json.dumps(result, indent=2) + "\n")
    print(f"wrote {out_json}", flush=True)


if __name__ == "__main__":
    main()
