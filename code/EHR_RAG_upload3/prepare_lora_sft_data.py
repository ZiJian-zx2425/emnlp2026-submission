#!/usr/bin/env python3
"""
Convert EHRSHOT patient-level train.jsonl into SFT (prompt, completion) pairs
for LoRA fine-tuning.

Output jsonl schema (one per line):
  {"index": <train-set index>,
   "patient_id": int,
   "gold": 0 or 1,
   "prompt": "<system_prompt>\\n\\n<user_prompt rendered by build_user>",
   "completion": "{\"probability\": 1.00}" or "{\"probability\": 0.00}"}

Prompt format is the same v2 Gemma4 thinking_proba_short template used for eval
so train-test distribution stays consistent. Completion is a strict JSON line,
matching what we parse at inference.
"""
from __future__ import annotations
import argparse, json, random, sys
from pathlib import Path
import numpy as np

CODE3 = Path("/path/to/project/code/EHR_RAG_upload3")
sys.path.insert(0, str(CODE3))
from run_outcome_codex_proba_short import (
    SYSTEM_PROMPT, TASK_LABELS, build_user, _build_neighbour_block,
    extract_summary, infer_task,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-jsonl", type=Path, required=True,
                   help="Path to dataset_all.jsonl for one task")
    p.add_argument("--out-train", type=Path, required=True)
    p.add_argument("--out-val", type=Path, required=True,
                   help="Val subset for training-time eval (separate from test)")
    p.add_argument("--top-k", type=int, default=5,
                   help="CLMBR neighbours (must match eval)")
    p.add_argument("--max-train", type=int, default=0,
                   help="0 = use all train; >0 caps for smoke test")
    p.add_argument("--max-val", type=int, default=200)
    p.add_argument("--seed", type=int, default=42)
    # Balance control
    p.add_argument("--balance", choices=["none", "undersample", "oversample"],
                   default="none",
                   help="Handle class imbalance at data level")
    return p.parse_args()


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)

    rows = [json.loads(l) for l in args.input_jsonl.open() if l.strip()]
    task = infer_task(rows)
    neg, pos = TASK_LABELS[task]

    def meta(r): return r.get("metadata") or {}
    train = [r for r in rows if meta(r).get("split") == "train"]
    val = [r for r in rows if meta(r).get("split") == "val"]

    # CLMBR kNN pool is the SAME train set (leave-one-out).
    # For each train sample, we exclude itself from its own neighbours.
    train_emb = np.asarray(
        [r["history_clmbr_embedding"] for r in train], dtype=np.float32
    )
    train_emb = train_emb / np.maximum(
        np.linalg.norm(train_emb, axis=1, keepdims=True), 1e-8
    )

    def topk_leaveout(i):
        q = train_emb[i]
        sims = train_emb @ q
        sims[i] = -1.0  # leave-one-out
        idx = np.argpartition(-sims, args.top_k)[: args.top_k]
        idx = idx[np.argsort(-sims[idx])]
        return [train[int(j)] for j in idx.tolist()], sims[idx].tolist()

    def topk_for_val(qe):
        q = qe / max(np.linalg.norm(qe), 1e-8)
        sims = train_emb @ q
        idx = np.argpartition(-sims, args.top_k)[: args.top_k]
        idx = idx[np.argsort(-sims[idx])]
        return [train[int(j)] for j in idx.tolist()], sims[idx].tolist()

    def label(r): return int(list(r.get("labels", {}).values())[0])

    # Balance
    indices = list(range(len(train)))
    if args.balance in ("undersample", "oversample"):
        pos_idx = [i for i in indices if label(train[i]) == 1]
        neg_idx = [i for i in indices if label(train[i]) == 0]
        if args.balance == "undersample":
            n = min(len(pos_idx), len(neg_idx))
            rng = random.Random(args.seed)
            pos_idx = rng.sample(pos_idx, n)
            neg_idx = rng.sample(neg_idx, n)
            indices = pos_idx + neg_idx
            random.Random(args.seed).shuffle(indices)
        else:  # oversample
            n = max(len(pos_idx), len(neg_idx))
            rng = random.Random(args.seed)
            pos_idx = (pos_idx * (n // max(1, len(pos_idx)) + 1))[:n]
            neg_idx = (neg_idx * (n // max(1, len(neg_idx)) + 1))[:n]
            indices = pos_idx + neg_idx
            random.Random(args.seed).shuffle(indices)

    if args.max_train > 0:
        indices = indices[: args.max_train]

    # Render train
    args.out_train.parent.mkdir(parents=True, exist_ok=True)
    n_pos_w = n_neg_w = 0
    with args.out_train.open("w") as fh:
        for i in indices:
            r = train[i]
            nb_rows, nb_scores = topk_leaveout(i)
            nb_txt = _build_neighbour_block(nb_rows, nb_scores, neg, pos)
            user = build_user(
                task, neg, pos,
                extract_summary(r.get("history_document", ""), 1200),
                nb_txt,
            )
            gold = label(r)
            # Full prompt = system + user (combined, we'll wrap with chat template downstream)
            rec = {
                "index": i,
                "task": task,
                "patient_id": meta(r).get("patient_id"),
                "encounter_id": meta(r).get("encounter_id"),
                "gold": gold,
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": user,
                # Target: strict JSON the eval regex can read
                "completion": f'{{"probability": {1.00 if gold == 1 else 0.00:.2f}}}',
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_pos_w += (gold == 1)
            n_neg_w += (gold == 0)

    # Render val (separate, used only for training-time eval, NOT held-out test)
    val_subset = val[: args.max_val] if args.max_val > 0 else val
    with args.out_val.open("w") as fh:
        for j, r in enumerate(val_subset):
            qe = np.asarray(r["history_clmbr_embedding"], dtype=np.float32)
            nb_rows, nb_scores = topk_for_val(qe)
            nb_txt = _build_neighbour_block(nb_rows, nb_scores, neg, pos)
            user = build_user(
                task, neg, pos,
                extract_summary(r.get("history_document", ""), 1200),
                nb_txt,
            )
            gold = label(r)
            rec = {
                "index": j,
                "task": task,
                "patient_id": meta(r).get("patient_id"),
                "encounter_id": meta(r).get("encounter_id"),
                "gold": gold,
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": user,
                "completion": f'{{"probability": {1.00 if gold == 1 else 0.00:.2f}}}',
            }
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "task": task,
        "input_jsonl": str(args.input_jsonl),
        "n_train_written": n_pos_w + n_neg_w,
        "n_train_pos": n_pos_w,
        "n_train_neg": n_neg_w,
        "n_val_written": len(val_subset),
        "balance": args.balance,
        "top_k": args.top_k,
        "seed": args.seed,
        "out_train": str(args.out_train),
        "out_val": str(args.out_val),
    }
    (args.out_train.parent / "manifest.json").write_text(
        json.dumps(manifest, indent=2) + "\n"
    )
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
