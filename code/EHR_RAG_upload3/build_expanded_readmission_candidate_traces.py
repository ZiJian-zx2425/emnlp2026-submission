#!/usr/bin/env python3
from __future__ import annotations

import argparse
import importlib.util
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import torch


TRACE_MOD = Path(__file__).with_name("build_readmission_forward_trace.py")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--expanded-l0-jsonl", type=Path, required=True)
    p.add_argument("--train-roots", type=Path, nargs="+", required=True)
    p.add_argument("--source-names", nargs="+", required=True)
    p.add_argument("--lr-cache", type=Path, required=True)
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--top-events-k", type=int, default=20)
    p.add_argument("--profile-top-k", type=int, default=80)
    p.add_argument("--max-token-events", type=int, default=1024)
    p.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_trace_mod():
    spec = importlib.util.spec_from_file_location("trace_mod", str(TRACE_MOD))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def needed_candidates(path: Path) -> list[dict[str, Any]]:
    by_key: dict[tuple[str, int], dict[str, Any]] = {}
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            row = json.loads(line)
            for ev in row.get("selected_evidence") or []:
                key = (str(ev["source"]), int(ev["local_train_index"]))
                if key not in by_key:
                    by_key[key] = {
                        "source": str(ev["source"]),
                        "local_train_index": int(ev["local_train_index"]),
                        "global_train_index": int(ev["train_index"]),
                        "patient_id": int(ev["patient_id"]),
                        "encounter_id": int(ev["encounter_id"]),
                    }
    return sorted(by_key.values(), key=lambda x: (x["source"], x["local_train_index"]))


def existing_keys(path: Path) -> set[tuple[str, int]]:
    out: set[tuple[str, int]] = set()
    if not path.exists():
        return out
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            out.add((str(r.get("source")), int(r.get("local_train_index"))))
    return out


def main() -> None:
    args = parse_args()
    if len(args.train_roots) != len(args.source_names):
        raise SystemExit("--train-roots and --source-names must have same length")
    if args.num_shards < 1 or not (0 <= args.shard_index < args.num_shards):
        raise SystemExit("invalid shard arguments")

    trace_mod = load_trace_mod()
    attr_mod = trace_mod.load_attr_mod()
    needed_all = needed_candidates(args.expanded_l0_jsonl)
    needed = [
        x for i, x in enumerate(needed_all)
        if i % args.num_shards == args.shard_index
    ]
    need_by_source: dict[str, dict[int, dict[str, Any]]] = {}
    for x in needed:
        need_by_source.setdefault(x["source"], {})[int(x["local_train_index"])] = x

    args.out_dir.mkdir(parents=True, exist_ok=True)
    shard_tag = f"shard_{args.shard_index:02d}of{args.num_shards:02d}"
    out_path = args.out_dir / f"expanded_readmission_candidate_trace.{shard_tag}.jsonl"
    done = existing_keys(out_path)

    cache = np.load(args.lr_cache, allow_pickle=True)
    coef_np = np.asarray(cache["coef"], dtype=np.float32)
    intercept_float = float(np.asarray(cache["intercept"], dtype=np.float32).reshape(-1)[0])

    old = attr_mod.load_old()
    device = args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    model, tokenizer = old._load_embedding_model(str(old.DEFAULT_CLMBR_MODEL), device)
    model.eval()
    if device == "cuda" and args.precision == "bf16":
        model.to(dtype=torch.bfloat16)
    model_dtype = next(model.parameters()).dtype
    coef = torch.tensor(coef_np, dtype=model_dtype, device=device)
    intercept = torch.tensor(intercept_float, dtype=model_dtype, device=device)

    wrote = 0
    with out_path.open("a") as fout:
        for src, root in zip(args.source_names, args.train_roots):
            want = need_by_source.get(src, {})
            if not want:
                continue
            filtered_idx = -1
            train_path = root / args.task / "dataset_train.jsonl"
            with train_path.open() as fin:
                for line in fin:
                    if '"history_clmbr_embedding"' not in line:
                        continue
                    filtered_idx += 1
                    if filtered_idx not in want:
                        continue
                    if (src, filtered_idx) in done:
                        continue
                    row = json.loads(line)
                    meta = want[filtered_idx]
                    rec = trace_mod.compute_forward_trace(
                        row,
                        task=args.task,
                        old=old,
                        tokenizer=tokenizer,
                        model=model,
                        coef=coef,
                        intercept=intercept,
                        device=device,
                        top_events_k=args.top_events_k,
                        profile_top_k=args.profile_top_k,
                        max_token_events=args.max_token_events,
                        attr_mod=attr_mod,
                    )
                    rec["train_index"] = int(meta["global_train_index"])
                    rec["source"] = src
                    rec["local_train_index"] = int(filtered_idx)
                    rec["shard_index"] = int(args.shard_index)
                    rec["num_shards"] = int(args.num_shards)
                    fout.write(json.dumps(rec) + "\n")
                    fout.flush()
                    wrote += 1
                    if wrote % 25 == 0:
                        print(f"[candidate_trace] shard={args.shard_index} wrote={wrote}", flush=True)

    summary = {
        "task": args.task,
        "expanded_l0_jsonl": str(args.expanded_l0_jsonl),
        "n_needed_all": len(needed_all),
        "n_needed_shard": len(needed),
        "n_existing_before": len(done),
        "n_wrote": wrote,
        "out": str(out_path),
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
    }
    (args.out_dir / f"summary.{shard_tag}.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
