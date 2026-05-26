#!/usr/bin/env python3
"""
Evaluate a Gemma-4 + cls-head checkpoint produced by train_gemma4_clshead.py
on EHRSHOT val + test splits. Outputs AUROC / AUPRC / F1 + per-row predictions
(supports row-level resume).

A checkpoint dir is expected to contain:
   - HF Trainer state (we don't actually need this for eval — only to find ckpt)
   - cls_head.pt                      (saved by SaveClsHeadCallback)
   - LoRA adapter files (only if --lora is set, default true)
"""
from __future__ import annotations
import argparse
import csv
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

CODE3 = Path("/path/to/project/code/EHR_RAG_upload3")
sys.path.insert(0, str(CODE3))
from run_outcome_codex_proba_short import (
    SYSTEM_PROMPT, TASK_LABELS, build_user, _build_neighbour_block,
    extract_summary, infer_task,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="Checkpoint dir containing cls_head.pt + (optionally) LoRA adapter.")
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--model-path", type=str,
                   default="/path/to/workspace/hf_models/google__gemma-4-E4B-it")
    p.add_argument("--no-lora", action="store_true",
                   help="If set, skip loading LoRA adapter (matches frozen-probe training).")
    p.add_argument("--val-range", type=str, default="0:-1")
    p.add_argument("--test-range", type=str, default="0:-1")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-seq-len", type=int, default=6144)
    return p.parse_args()


def parse_range(spec, full_len):
    a, b = spec.split(":")
    a = int(a); b = full_len if int(b) < 0 else int(b)
    return max(0, a), min(full_len, b)


def select_threshold(y, s):
    best_t, best_f1 = 0.5, -1.0
    for t in np.arange(0.05, 0.96, 0.05):
        pred = (s >= t).astype(int)
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        fn = ((pred == 0) & (y == 1)).sum()
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f = 2 * prec * rec / (prec + rec) if prec + rec > 0 else 0
        if f > best_f1:
            best_f1, best_t = f, float(t)
    return best_t


def metrics(y, s, thr):
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
    pred = (s >= thr).astype(int)
    auroc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None
    auprc = float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else None
    f1v = float(f1_score(y, pred, zero_division=0))
    return auroc, auprc, f1v


def unwrap_clippable(model):
    try:
        from transformers.models.gemma4.modeling_gemma4 import Gemma4ClippableLinear
    except ImportError:
        return 0
    n = 0
    for parent in model.modules():
        for cn, child in list(parent.named_children()):
            if isinstance(child, Gemma4ClippableLinear):
                setattr(parent, cn, child.linear)
                n += 1
    return n


@torch.inference_mode()
def main():
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)

    print(f"[eval-clshead] base model from {args.model_path}", flush=True)
    tok = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True,
    )
    tok.pad_token_id = tok.pad_token_id or tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to("cuda:0")
    n = unwrap_clippable(model)
    print(f"[eval-clshead] unwrapped {n} Gemma4ClippableLinear", flush=True)

    if not args.no_lora:
        print(f"[eval-clshead] loading LoRA from {args.checkpoint}", flush=True)
        model = PeftModel.from_pretrained(model, str(args.checkpoint), is_trainable=False)

    # Build cls_head — Gemma-4 multimodal config nests text into .text_config
    cfg = model.config if not isinstance(model, PeftModel) else model.base_model.model.config
    if hasattr(cfg, "hidden_size"):
        hidden_size = cfg.hidden_size
    elif hasattr(cfg, "text_config") and hasattr(cfg.text_config, "hidden_size"):
        hidden_size = cfg.text_config.hidden_size
    else:
        emb_w = (model.base_model.model if isinstance(model, PeftModel) else model).get_input_embeddings().weight
        hidden_size = emb_w.shape[-1]
    cls_head = nn.Linear(hidden_size, 1).to("cuda:0").to(torch.bfloat16)
    head_path = args.checkpoint / "cls_head.pt"
    if not head_path.exists():
        raise FileNotFoundError(f"cls_head.pt not found at {head_path}")
    sd = torch.load(head_path, map_location="cuda:0")
    cls_head.load_state_dict(sd)
    cls_head.eval()
    model.eval()
    print(f"[eval-clshead] loaded cls_head from {head_path}", flush=True)

    # Data
    rows = [json.loads(l) for l in args.input_jsonl.open() if l.strip()]
    task = infer_task(rows)
    neg, pos = TASK_LABELS[task]
    def meta(r): return r.get("metadata") or {}
    train = [r for r in rows if meta(r).get("split") == "train"]
    val = [r for r in rows if meta(r).get("split") == "val"]
    test = [r for r in rows if meta(r).get("split") == "test"]
    val_a, val_b = parse_range(args.val_range, len(val))
    test_a, test_b = parse_range(args.test_range, len(test))

    train_emb = np.asarray(
        [r["history_clmbr_embedding"] for r in train], dtype=np.float32
    )
    train_emb = train_emb / np.maximum(
        np.linalg.norm(train_emb, axis=1, keepdims=True), 1e-8
    )

    def topk(qe):
        q = qe / max(np.linalg.norm(qe), 1e-8)
        sims = train_emb @ q
        idx = np.argpartition(-sims, args.top_k)[: args.top_k]
        idx = idx[np.argsort(-sims[idx])]
        return [train[int(j)] for j in idx.tolist()], sims[idx].tolist()

    def run_slice(split_name, rows_, lo, hi):
        pred_path = args.out_root / f"{split_name}_predictions.jsonl"
        done_idx = set()
        out = []
        if pred_path.exists():
            for ln in pred_path.open():
                if not ln.strip():
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if "index" in rec:
                    done_idx.add(int(rec["index"]))
                    out.append(rec)
            print(f"[eval-clshead] {split_name}: resuming, {len(done_idx)} done", flush=True)
        with pred_path.open("a") as fout:
            for i in range(lo, hi):
                if i in done_idx:
                    continue
                r = rows_[i]
                nb_rows, nb_scores = topk(
                    np.asarray(r["history_clmbr_embedding"], dtype=np.float32)
                )
                nb_txt = _build_neighbour_block(nb_rows, nb_scores, neg, pos)
                user = build_user(
                    task, neg, pos,
                    extract_summary(r.get("history_document", ""), 1200),
                    nb_txt,
                )
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ]
                pt = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True,
                    enable_thinking=False,
                )
                enc = tok(pt, return_tensors="pt", truncation=True,
                          max_length=args.max_seq_len).to("cuda:0")
                base_out = model(
                    input_ids=enc["input_ids"],
                    attention_mask=enc["attention_mask"],
                    output_hidden_states=True,
                    use_cache=False,
                    return_dict=True,
                )
                hidden = base_out.hidden_states[-1]
                last_idx = enc["attention_mask"].long().sum(dim=1).clamp_min(1) - 1
                pooled = hidden[torch.arange(hidden.size(0), device=hidden.device), last_idx]
                logit = cls_head(pooled.to(cls_head.weight.dtype)).squeeze(-1)
                prob = float(torch.sigmoid(logit).item())
                gold = int(list(r.get("labels", {}).values())[0])
                rec = {"index": i, "gold": gold, "score": prob}
                out.append(rec)
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                if len(out) % 50 == 0:
                    print(f"  [{split_name}] {len(out)}/{hi - lo}", flush=True)
        return out

    print(f"[eval-clshead] running val[{val_a}:{val_b}]  test[{test_a}:{test_b}]", flush=True)
    val_items = run_slice("val", val, val_a, val_b)
    test_items = run_slice("test", test, test_a, test_b)

    yv = np.array([x["gold"] for x in val_items])
    sv = np.array([x["score"] for x in val_items])
    yt = np.array([x["gold"] for x in test_items])
    st = np.array([x["score"] for x in test_items])
    thr = select_threshold(yv, sv) if len(yv) > 0 else 0.5
    auc, ap, f1 = metrics(yt, st, thr) if len(yt) > 0 else (None, None, None)

    arm_name = ("gemma4_frozen_probe" if args.no_lora else "gemma4_lora_clshead") + f"@{args.checkpoint.name}"
    csv_path = args.out_root / "comparison.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "arm", "auroc", "auprc", "f1", "thr", "n_val", "n_test"])
        w.writerow([task, arm_name, auc, ap, f1, thr, len(val_items), len(test_items)])
    print(json.dumps({
        "task": task, "arm": arm_name,
        "auroc": auc, "auprc": ap, "f1": f1, "thr": thr,
        "n_val": len(val_items), "n_test": len(test_items),
    }, indent=2))


if __name__ == "__main__":
    main()
