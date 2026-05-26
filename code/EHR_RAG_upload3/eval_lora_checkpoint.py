#!/usr/bin/env python3
"""
Run a Gemma-4-E4B LoRA adapter on EHRSHOT val + test splits.
Works on any adapter checkpoint directory (intermediate or final).
Outputs AUROC / AUPRC / F1 and a per-sample jsonl.
"""
from __future__ import annotations
import argparse, csv, json, re, sys
from pathlib import Path
import numpy as np
import torch
from transformers import AutoTokenizer, AutoModelForCausalLM
from peft import PeftModel

CODE3 = Path("/path/to/project/code/EHR_RAG_upload3")
sys.path.insert(0, str(CODE3))
from run_outcome_codex_proba_short import (
    SYSTEM_PROMPT, TASK_LABELS, build_user, _build_neighbour_block,
    extract_summary, infer_task, parse_proba_resp,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--checkpoint", type=Path, required=True,
                   help="LoRA adapter checkpoint directory.")
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--model-path", type=str,
                   default="/path/to/workspace/hf_models/google__gemma-4-E4B-it")
    p.add_argument("--val-range", type=str, default="0:-1")
    p.add_argument("--test-range", type=str, default="0:-1")
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--max-seq-len", type=int, default=6144)
    p.add_argument("--max-new-tokens", type=int, default=32)
    p.add_argument("--batch-size", type=int, default=4,
                   help="How many patients per model.generate call")
    return p.parse_args()


def parse_range(spec, full_len):
    a, b = spec.split(":")
    a = int(a); b = full_len if int(b) < 0 else int(b)
    return max(0, a), min(full_len, b)


def select_threshold(y, s):
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.05, 0.96, 0.05):
        pred = (s >= t).astype(int)
        tp = ((pred==1)&(y==1)).sum(); fp = ((pred==1)&(y==0)).sum(); fn = ((pred==0)&(y==1)).sum()
        p = tp/max(tp+fp,1); r = tp/max(tp+fn,1); f = 2*p*r/(p+r) if p+r>0 else 0
        if f > best_f1: best_f1, best_t = f, float(t)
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
                setattr(parent, cn, child.linear); n += 1
    return n


def main():
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)

    print(f"[eval] loading base model from {args.model_path}", flush=True)
    tok = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True
    )
    tok.pad_token_id = tok.pad_token_id or tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to("cuda:0")
    n = unwrap_clippable(model)
    print(f"[eval] unwrapped {n} Gemma4ClippableLinear", flush=True)

    print(f"[eval] attaching LoRA adapter from {args.checkpoint}", flush=True)
    model = PeftModel.from_pretrained(model, str(args.checkpoint), is_trainable=False)
    model.eval()

    # Data
    rows = [json.loads(l) for l in args.input_jsonl.open() if l.strip()]
    task = infer_task(rows)
    neg, pos = TASK_LABELS[task]
    def meta(r): return r.get("metadata") or {}
    train = [r for r in rows if meta(r).get("split") == "train"]
    val   = [r for r in rows if meta(r).get("split") == "val"]
    test  = [r for r in rows if meta(r).get("split") == "test"]
    val_a, val_b   = parse_range(args.val_range, len(val))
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
        # Resume support: append predictions to <split>_predictions.jsonl as we
        # go; on startup, read what's already there and skip those indices.
        pred_path = args.out_root / f"{split_name}_predictions.jsonl"
        done_idx = set()
        out = []
        if pred_path.exists():
            for ln in pred_path.open():
                ln = ln.strip()
                if not ln:
                    continue
                try:
                    rec = json.loads(ln)
                except json.JSONDecodeError:
                    continue
                if "index" not in rec:
                    continue
                done_idx.add(int(rec["index"]))
                out.append(rec)
            print(f"[eval] {split_name}: resuming, {len(done_idx)} already done", flush=True)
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
                enc = tok(pt, return_tensors="pt", truncation=True, max_length=args.max_seq_len).to("cuda:0")
                with torch.inference_mode():
                    gen = model.generate(**enc, max_new_tokens=args.max_new_tokens, do_sample=False)
                text = tok.decode(
                    gen[0][enc["input_ids"].shape[1]:], skip_special_tokens=True
                )
                p, status = parse_proba_resp(text)
                if p is None:
                    p = 0.5
                    status = "parse_failed"
                gold = int(list(r.get("labels", {}).values())[0])
                rec = {
                    "index": i, "gold": gold, "score": float(p),
                    "status": status, "raw_text": text[:500],
                }
                out.append(rec)
                fout.write(json.dumps(rec) + "\n")
                fout.flush()
                if len(out) % 50 == 0:
                    print(f"  [{split_name}] {len(out)}/{hi - lo} (incl {len(done_idx)} resumed)", flush=True)
        return out

    print(f"[eval] running val[{val_a}:{val_b}]  test[{test_a}:{test_b}]", flush=True)
    val_items  = run_slice("val",  val,  val_a,  val_b)
    test_items = run_slice("test", test, test_a, test_b)

    # Metrics
    yv = np.array([x["gold"] for x in val_items])
    sv = np.array([x["score"] for x in val_items])
    yt = np.array([x["gold"] for x in test_items])
    st = np.array([x["score"] for x in test_items])
    thr = select_threshold(yv, sv) if len(yv) > 0 else 0.5
    auc, ap, f1 = metrics(yt, st, thr) if len(yt) > 0 else (None, None, None)

    row = [task, f"lora_gemma4_e4b@{args.checkpoint.name}",
           auc, ap, f1, thr, len(val_items), len(test_items)]
    csv_path = args.out_root / "comparison.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "arm", "auroc", "auprc", "f1", "thr", "n_val", "n_test"])
        w.writerow(row)
    print(json.dumps({
        "task": task, "checkpoint": str(args.checkpoint),
        "auroc": auc, "auprc": ap, "f1": f1, "thr": thr,
        "n_val": len(val_items), "n_test": len(test_items),
    }, indent=2))


if __name__ == "__main__":
    main()
