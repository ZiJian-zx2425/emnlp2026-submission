#!/usr/bin/env python3
"""
CLMBR-cosine + Gemma4 with thinking enabled, **probability output**, and
**short-thinking prompt constraints**.

Differences vs run_outcome_gemma4_ehrshot_clmbrcosine_thinking_ddp.py:
  - User prompt asks the model to return `{"probability": 0.X}` (continuous)
    instead of `{"label": 0/1}`, breaking the 0/1 logit saturation.
  - User prompt adds a "Reasoning Constraints" section that caps thinking at
    4 sentences and forbids listing every similar patient individually.
  - max_new_tokens default lowered to 1024 (short thinking should fit easily).
  - Parse failures fall back to `score_prompt_tail` (pre-generation logit P(1))
    instead of 0.5 noise.

DDP launch via `torchrun --nproc_per_node=N`. Resumes any partial chunks.
"""
from __future__ import annotations
import argparse, csv, json, os, re, random
from datetime import timedelta
from pathlib import Path
import numpy as np
import torch
import torch.distributed as dist
from transformers import AutoTokenizer, AutoModelForCausalLM

TASK_LABELS = {
    "InHospitalMortality": ("no in-hospital death", "in-hospital death"),
    "LongLengthOfStay": ("not long length of stay", "long length of stay"),
    "Readmission30d": ("no 30-day readmission", "30-day readmission"),
    "ICUTransfer": ("no ICU transfer", "ICU transfer"),
}
SYSTEM_PROMPT = (
    "You are an experienced clinical outcome predictor. Return strict JSON only."
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--model-path",
        type=str,
        default="/path/to/workspace/hf_models/Gemma-4-26B-A4B-it",
    )
    p.add_argument("--chunk-size", type=int, default=200)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--max-samples", type=int, default=0)
    p.add_argument("--skip-val", action="store_true",
                   help="If set, skip val inference and use thr=0.5 on test only.")
    return p.parse_args()


def meta(r):
    return r.get("metadata") or {}


def infer_task(rows):
    keys = list((rows[0].get("labels") or {}).keys())
    if len(keys) != 1:
        raise ValueError(keys)
    return keys[0]


def extract_summary(doc, max_chars=1200):
    return str(doc)[:max_chars]


_PROBA_KEY_RE = re.compile(r'"?probability"?\s*[:=]\s*([0-9]*\.?[0-9]+)', re.I)
_LABEL_KEY_RE = re.compile(r'"?label"?\s*[:=]\s*([01])')


def parse_proba_resp(text):
    """Return (proba_float_or_None, status).

    Strategy:
      1. Find last {...} block, json.loads it, take 'probability' key.
      2. If 'probability' missing, accept 'label' key (cast 0/1 to float).
      3. Regex-fallback: match probability then label across whole text.
    """
    matches = list(re.finditer(r"\{[^{}]*\}", text, re.S))
    for m in reversed(matches):
        try:
            obj = json.loads(m.group(0))
        except Exception:
            continue
        if "probability" in obj:
            try:
                p = float(obj["probability"])
                if 0.0 <= p <= 1.0:
                    return p, "ok"
            except Exception:
                pass
        if "label" in obj:
            try:
                lab = int(obj["label"])
                if lab in (0, 1):
                    return float(lab), "ok_label_only"
            except Exception:
                pass
    # Regex fallback over the full text
    pm = _PROBA_KEY_RE.search(text)
    if pm:
        try:
            p = float(pm.group(1))
            if 0.0 <= p <= 1.0:
                return p, "regex_proba"
        except Exception:
            pass
    lm = _LABEL_KEY_RE.search(text)
    if lm:
        try:
            return float(int(lm.group(1))), "regex_label"
        except Exception:
            pass
    return None, "parse_failed"


def build_user(task, neg, pos, current_summary, nb_txt):
    return (
        f"# Task\nClinical Outcome Prediction: {task}\n\n"
        f"# Label Definition\n0 = {neg}\n1 = {pos}\n\n"
        f"# Current Patient\n{current_summary}\n\n"
        f"# Similar Patients from Database\n{nb_txt}\n\n"
        "# Reasoning Constraints\n"
        "- Reason concisely. Limit your thinking to at most 4 sentences total.\n"
        "- Do NOT list each similar patient's features individually; only mention\n"
        "  the 1-2 most decisive ones.\n"
        "- Focus on whether the current patient's clinical picture suggests "
        f"{pos}.\n\n"
        "# Response Format\n"
        "After reasoning, output ONLY valid JSON with one key: probability.\n"
        f"The value should be a real number between 0.0 and 1.0 representing\n"
        f"your estimated probability that the outcome is {pos}.\n"
        'Example: {"probability": 0.73}'
    )


def select_threshold(y, s):
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.05, 0.96, 0.05):
        pred = (s >= t).astype(int)
        tp = ((pred == 1) & (y == 1)).sum()
        fp = ((pred == 1) & (y == 0)).sum()
        fn = ((pred == 0) & (y == 1)).sum()
        p = tp / max(tp + fp, 1)
        r = tp / max(tp + fn, 1)
        f = 2 * p * r / (p + r) if p + r > 0 else 0
        if f > best_f1:
            best_f1, best_t = f, float(t)
    return best_t


def metrics(y, s, thr):
    from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
    pred = (s >= thr).astype(int)
    auroc = float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None
    auprc = (
        float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else None
    )
    f1val = float(f1_score(y, pred, zero_division=0))
    return auroc, auprc, f1val


def setup_dist():
    if int(os.environ.get("WORLD_SIZE", 1)) > 1:
        # Long timeout so the early-finishing rank can wait through the
        # other rank's remaining chunks without NCCL killing the job.
        dist.init_process_group("nccl", timeout=timedelta(hours=8))


def cleanup_dist():
    if dist.is_initialized():
        dist.destroy_process_group()


def main():
    args = parse_args()
    setup_dist()

    local_rank = int(os.environ.get("LOCAL_RANK", 0))
    rank = int(os.environ.get("RANK", local_rank))
    world_size = int(os.environ.get("WORLD_SIZE", 1))

    torch.cuda.set_device(local_rank)
    device = torch.device(f"cuda:{local_rank}")

    random.seed(args.seed + rank)
    np.random.seed(args.seed + rank)
    torch.manual_seed(args.seed)

    args.run_root.mkdir(parents=True, exist_ok=True)
    pred_dir = args.run_root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.run_root / f"progress_rank{rank}.json"

    rows = [json.loads(line) for line in args.input_jsonl.open() if line.strip()]
    task = infer_task(rows)
    neg, pos = TASK_LABELS[task]

    train = [r for r in rows if meta(r).get("split") == "train"]
    val   = [r for r in rows if meta(r).get("split") == "val"]
    test  = [r for r in rows if meta(r).get("split") == "test"]
    if args.skip_val:
        val = []   # skip val inference; use thr=0.5 directly on test
    if args.max_samples > 0:
        val  = val[: args.max_samples]
        test = test[: args.max_samples]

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

    if rank == 0:
        print(
            f"[rank{rank}] world_size={world_size}  "
            f"train={len(train)} val={len(val)} test={len(test)}",
            flush=True,
        )

    tok = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True
    )
    tok.pad_token_id = tok.pad_token_id or tok.eos_token_id

    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()

    tok0 = tok.encode("0", add_special_tokens=False)[0]
    tok1 = tok.encode("1", add_special_tokens=False)[0]

    mode_tag = "thinking_proba_short"

    def score_split(split_name, target_rows):
        n_total = len(target_rows)
        for start in range(0, n_total, args.chunk_size):
            end = min(start + args.chunk_size, n_total)
            chunk_idx = start // args.chunk_size
            if chunk_idx % world_size != rank:
                continue
            cp = (
                pred_dir
                / f"{task}_{split_name}_{mode_tag}_{start:06d}_{end - 1:06d}.json"
            )
            if cp.exists():
                continue
            print(
                f"[rank{rank}] {split_name} chunk {chunk_idx} "
                f"({start}-{end-1}) starting",
                flush=True,
            )
            out = []
            for i in range(start, end):
                r = target_rows[i]
                nb_rows, nb_scores = topk(
                    np.asarray(r["history_clmbr_embedding"], dtype=np.float32)
                )
                nb_parts = []
                for j, (n, s) in enumerate(zip(nb_rows, nb_scores)):
                    n_label = list(n.get("labels", {}).values())[0]
                    n_outcome = pos if n_label == 1 else neg
                    nb_parts.append(
                        f"Patient {j+1} (similarity: {s:.3f}):\n"
                        f"{extract_summary(n.get('history_document',''), 800)}\n"
                        f"Outcome: {n_outcome} ({n_label})"
                    )
                nb_txt = "\n\n".join(nb_parts)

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
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                    enable_thinking=True,
                )
                enc = tok(pt, return_tensors="pt", truncation=True, max_length=8192)
                enc = {k: v.to(device) for k, v in enc.items()}

                with torch.inference_mode():
                    outm = model(**enc)
                    gen_out = model.generate(
                        **enc,
                        max_new_tokens=args.max_new_tokens,
                        do_sample=False,
                    )
                logits_p = outm.logits[0, -1, :]
                probs_p = torch.softmax(
                    logits_p[
                        torch.tensor([tok0, tok1], device=logits_p.device)
                    ],
                    dim=0,
                )
                score_prompt_tail = float(probs_p[1].cpu())

                gen_ids = gen_out[0][enc["input_ids"].shape[1] :]
                text_with_special = tok.decode(gen_ids, skip_special_tokens=False)
                text_clean = tok.decode(gen_ids, skip_special_tokens=True)

                thinking_txt = ""
                final_txt = text_clean
                m_split = re.search(
                    r"<\|channel\|?>thought(.*?)<channel\|?>",
                    text_with_special, re.S,
                )
                if m_split:
                    thinking_txt = m_split.group(1).strip()
                    final_txt = text_with_special[m_split.end():]
                else:
                    if "```json" in text_clean:
                        idx = text_clean.find("```json")
                        thinking_txt = text_clean[:idx].strip()
                        final_txt = text_clean[idx:]

                proba, status = parse_proba_resp(final_txt)
                if proba is None:
                    proba = score_prompt_tail  # fallback
                    score_source = "prompt_tail_fallback"
                else:
                    score_source = status

                gold = list(r.get("labels", {}).values())[0]
                out.append(
                    {
                        "index": i,
                        "gold": int(gold),
                        "score": float(proba),
                        "score_prompt_tail": score_prompt_tail,
                        "score_source": score_source,
                        "n_gen_tokens": int(len(gen_ids)),
                        "thinking_chars": len(thinking_txt),
                        "thinking": thinking_txt[:1500],
                        "final_response": str(final_txt)[:1000],
                        "raw_response_with_special": text_with_special[:3000],
                        "status": status,
                        "rank": rank,
                    }
                )
            cp.write_text(json.dumps(out, ensure_ascii=False))
            progress_path.write_text(
                json.dumps(
                    {
                        "task": task,
                        "rank": rank,
                        "world_size": world_size,
                        "mode": mode_tag,
                        "split_completed": split_name,
                        "last_chunk": cp.name,
                    },
                    indent=2,
                )
                + "\n"
            )
            print(
                f"[rank{rank}] {split_name} chunk {chunk_idx} done",
                flush=True,
            )

    score_split("val", val)
    score_split("test", test)

    if world_size > 1:
        dist.barrier()

    if rank == 0:
        val_items, test_items = [], []
        for cp in sorted(pred_dir.glob(f"{task}_val_{mode_tag}_*.json")):
            val_items.extend(json.loads(cp.read_text()))
        for cp in sorted(pred_dir.glob(f"{task}_test_{mode_tag}_*.json")):
            test_items.extend(json.loads(cp.read_text()))
        val_items.sort(key=lambda x: x["index"])
        test_items.sort(key=lambda x: x["index"])

        yv = np.array([x["gold"] for x in val_items])
        yt = np.array([x["gold"] for x in test_items])

        sv = np.array([x["score"] for x in val_items])
        st = np.array([x["score"] for x in test_items])
        # Use fixed thr=0.5 for fair cross-method comparison (no val tuning).
        thr = 0.5
        auc, ap, f1v = metrics(yt, st, thr)

        rows_out = [
            ["task", "arm", "auroc", "auprc", "f1", "thr"],
            [task, "clmbrcosine_gemma4_thinking_proba_short",
             auc, ap, f1v, thr],
        ]
        # also report fallback comparison
        sv_pt = np.array([x["score_prompt_tail"] for x in val_items])
        st_pt = np.array([x["score_prompt_tail"] for x in test_items])
        thr_pt = 0.5
        auc_pt, ap_pt, f1_pt = metrics(yt, st_pt, thr_pt)
        rows_out.append(
            [task, "clmbrcosine_gemma4_thinking_proba_short_prompt_tail",
             auc_pt, ap_pt, f1_pt, thr_pt]
        )

        resdir = args.run_root / "results"
        resdir.mkdir(parents=True, exist_ok=True)
        csv_path = resdir / "comparison_clmbrcosine_gemma4_thinking_proba_short.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.writer(f)
            for row in rows_out:
                w.writerow(row)

        # Summary stats
        from collections import Counter
        status_counts = Counter(x["status"] for x in test_items)
        source_counts = Counter(x["score_source"] for x in test_items)
        avg_gen = float(np.mean([x["n_gen_tokens"] for x in test_items]))
        avg_think_chars = float(np.mean([x["thinking_chars"] for x in test_items]))

        # Score distribution buckets
        score_hist = {}
        for lo in np.arange(0.0, 1.0, 0.1):
            mask = (st >= lo) & (st < lo + 0.1)
            if lo + 0.1 >= 1.0:
                mask = (st >= lo) & (st <= 1.0)
            n0 = int(((yt == 0) & mask).sum())
            n1 = int(((yt == 1) & mask).sum())
            score_hist[f"[{lo:.1f},{lo+0.1:.1f})"] = {
                "gold0": n0, "gold1": n1, "total": n0 + n1
            }

        summary = {
            "task": task,
            "mode": mode_tag,
            "world_size": world_size,
            "val_n": len(val_items),
            "test_n": len(test_items),
            "test_status_counts": dict(status_counts),
            "test_score_source_counts": dict(source_counts),
            "avg_test_gen_tokens": avg_gen,
            "avg_test_thinking_chars": avg_think_chars,
            "test_score_distribution": score_hist,
            "results": rows_out[1:],
        }
        (resdir / "summary_thinking_proba_short.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(json.dumps(summary, indent=2))

    cleanup_dist()


if __name__ == "__main__":
    main()
