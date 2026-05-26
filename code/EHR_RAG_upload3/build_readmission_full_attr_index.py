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
from sklearn.linear_model import LogisticRegression

ATTR_MOD = Path("/path/to/project/code/EHR_RAG_upload3/build_readmission_attr_profiles.py")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(
        "/path/to/project/results_all/s1_ehrshot/batch_0_19"
    ))
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--out-dir", type=Path, default=Path(
        "/path/to/project/paper/research/analyses/attribution/"
        "readmission_batch_0_19_full_bf16"
    ))
    p.add_argument("--target-splits", default="train,test",
                   help="Comma-separated splits to attribute, usually train,test.")
    p.add_argument("--top-events-k", type=int, default=100)
    p.add_argument("--profile-top-k", type=int, default=200)
    p.add_argument("--max-token-events", type=int, default=0)
    p.add_argument("--precision", choices=["fp32", "bf16"], default="bf16")
    p.add_argument("--num-shards", type=int, default=1)
    p.add_argument("--shard-index", type=int, default=0)
    p.add_argument("--lr-max-iter", type=int, default=3000)
    p.add_argument("--device", default="cuda")
    return p.parse_args()


def load_attr_mod():
    spec = importlib.util.spec_from_file_location("attr_mod", str(ATTR_MOD))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    assert spec.loader is not None
    spec.loader.exec_module(mod)
    return mod


def iter_good_rows(path: Path, task: str):
    with path.open() as f:
        filtered_idx = -1
        for line_no, line in enumerate(f):
            r = json.loads(line)
            emb = r.get("history_clmbr_embedding")
            if emb is None or len(emb) != 768:
                continue
            filtered_idx += 1
            yield filtered_idx, line_no, r


def fit_lr(train_path: Path, task: str, attr_mod, max_iter: int):
    xs, ys = [], []
    for _, _, r in iter_good_rows(train_path, task):
        xs.append(r["history_clmbr_embedding"])
        ys.append(attr_mod.label(r, task))
    x = np.asarray(xs, dtype=np.float32)
    y = np.asarray(ys, dtype=np.int64)
    clf = LogisticRegression(max_iter=max_iter, class_weight="balanced", random_state=42)
    clf.fit(x, y)
    return clf, len(y), int(y.sum())


def main() -> None:
    args = parse_args()
    if args.num_shards < 1:
        raise SystemExit("--num-shards must be >= 1")
    if not (0 <= args.shard_index < args.num_shards):
        raise SystemExit("--shard-index must satisfy 0 <= shard_index < num_shards")
    splits = [x.strip() for x in args.target_splits.split(",") if x.strip()]
    shard_tag = f"shard_{args.shard_index:02d}of{args.num_shards:02d}"
    args.out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[setup] task={args.task}", flush=True)
    print(f"[setup] out_dir={args.out_dir}", flush=True)
    print(f"[setup] target_splits={splits}", flush=True)
    print(f"[setup] shard={args.shard_index}/{args.num_shards} tag={shard_tag}", flush=True)
    print(f"[setup] precision={args.precision} max_token_events={args.max_token_events}", flush=True)

    attr_mod = load_attr_mod()
    old = attr_mod.load_old()
    train_path = args.root / args.task / "dataset_train.jsonl"
    print("[1/4] fitting CLMBR+LR on train split ...", flush=True)
    clf, n_train, n_train_pos = fit_lr(train_path, args.task, attr_mod, args.lr_max_iter)
    print(f"[lr] train rows={n_train} pos={n_train_pos}", flush=True)

    print("[2/4] loading CLMBR model/tokenizer ...", flush=True)
    device = args.device if args.device == "cuda" and torch.cuda.is_available() else "cpu"
    model, tokenizer = old._load_embedding_model(str(old.DEFAULT_CLMBR_MODEL), device)
    model.eval()
    if device == "cuda" and args.precision == "bf16":
        model.to(dtype=torch.bfloat16)
    emb_module = attr_mod.get_embedding_module(model)
    if emb_module is None:
        raise RuntimeError("could not find input embedding module")
    model_dtype = next(model.parameters()).dtype
    coef = torch.tensor(clf.coef_[0], dtype=model_dtype, device=device)
    intercept = torch.tensor(float(clf.intercept_[0]), dtype=model_dtype, device=device)

    out_path = args.out_dir / f"readmission_batch_0_19_attr_index.{shard_tag}.jsonl"
    done = attr_mod.existing_keys(out_path)
    print(f"[3/4] writing {out_path}; resume_done={len(done)}", flush=True)
    n_seen = n_written = n_skipped = 0
    global_good_idx = -1
    with out_path.open("a") as fout:
        for split in splits:
            path = args.root / args.task / f"dataset_{split}.jsonl"
            if not path.exists():
                raise FileNotFoundError(path)
            for split_filtered_idx, line_no, r in iter_good_rows(path, args.task):
                global_good_idx += 1
                if global_good_idx % args.num_shards != args.shard_index:
                    continue
                n_seen += 1
                k = attr_mod.key_of(r)
                if k in done:
                    n_skipped += 1
                    continue
                rec = attr_mod.compute_attr_profile(
                    r, task=args.task, old=old, tokenizer=tokenizer, model=model,
                    emb_module=emb_module, coef=coef, intercept=intercept,
                    device=device, top_events_k=args.top_events_k,
                    profile_top_k=args.profile_top_k,
                    max_token_events=args.max_token_events,
                )
                rec["source_split"] = split
                rec["split_filtered_index"] = split_filtered_idx
                rec["line_no"] = line_no
                rec["global_good_index"] = global_good_idx
                rec["shard_index"] = args.shard_index
                rec["num_shards"] = args.num_shards
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                n_written += 1
                if n_written % 100 == 0:
                    print(f"  [attr] written={n_written} seen={n_seen} skipped={n_skipped}", flush=True)

    summary = {
        "task": args.task,
        "target_splits": splits,
        "n_train_for_lr": n_train,
        "n_train_pos_for_lr": n_train_pos,
        "precision": args.precision,
        "max_token_events": args.max_token_events,
        "top_events_k": args.top_events_k,
        "profile_top_k": args.profile_top_k,
        "shard_index": args.shard_index,
        "num_shards": args.num_shards,
        "n_seen_for_shard": n_seen,
        "n_skipped_existing": n_skipped,
        "n_written_this_run": n_written,
        "output": str(out_path),
    }
    summary_path = args.out_dir / f"summary.{shard_tag}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[4/4] done: {summary_path}", flush=True)


if __name__ == "__main__":
    main()
