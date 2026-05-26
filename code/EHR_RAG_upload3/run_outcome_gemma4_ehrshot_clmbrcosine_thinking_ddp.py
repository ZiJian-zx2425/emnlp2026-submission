#!/usr/bin/env python3
"""
Multi-GPU (data-parallel) version of the Gemma4 thinking baseline.

Each rank loads its own copy of the model on a single GPU and processes a
disjoint subset of chunks (round-robin by chunk index). Chunk filenames are
identical to the single-GPU version, so this script transparently RESUMES
work left over by an interrupted single-GPU run: any chunk file that already
exists on disk is skipped.

Aggregation (CSV + summary) runs only on rank 0 after all ranks finish.

Launch with: torchrun --nproc_per_node=N this_script.py ...
"""
from __future__ import annotations
import argparse, csv, json, os, re, random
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
    p.add_argument("--max-new-tokens", type=int, default=2048)
    p.add_argument("--max-samples", type=int, default=0)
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


def parse_json_resp(text):
    matches = list(re.finditer(r"\{[^{}]*\}", text, re.S))
    if not matches:
        m = re.search(r"\{.*\}", text, re.S)
        if not m:
            return None, "parse_failed"
        try:
            obj = json.loads(m.group(0))
            return int(obj.get("label")), "ok"
        except Exception:
            return None, "parse_failed"
    for m in reversed(matches):
        try:
            obj = json.loads(m.group(0))
            if "label" in obj:
                return int(obj["label"]), "ok"
        except Exception:
            continue
    return None, "parse_failed"


def build_user(task, neg, pos, current_summary, nb_txt):
    return (
        f"# Task\nClinical Outcome Prediction: {task}\n\n"
        f"# Label Definition\n0 = {neg}\n1 = {pos}\n\n"
        f"# Current Patient\n{current_summary}\n\n"
        f"# Similar Patients from Database\n{nb_txt}\n\n"
        f"# Response Format\nReturn ONLY valid JSON with one key: label. "
        f"Use 0 for {neg}. Use 1 for {pos}. "
        'Example: {"label": 1}'
    )


def find_final_label_token_score(gen_out, gen_ids, tok, tok0, tok1):
    last_score = None
    for idx in range(len(gen_ids)):
        decoded = tok.decode([gen_ids[idx]]).strip()
        if decoded in ("0", "1"):
            prefix = tok.decode(gen_ids[max(0, idx - 8): idx]).lower()
            if "label" in prefix:
                logits_at = gen_out.scores[idx][0]
                probs = torch.softmax(
                    logits_at[
                        torch.tensor([tok0, tok1], device=logits_at.device)
                    ],
                    dim=0,
                )
                last_score = float(probs[1].cpu())
    return last_score if last_score is not None else 0.5


def select_threshold(y, s):
    best_t, best_f1 = 0.5, -1
    for t in np.arange(0.1, 0.91, 0.05):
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
        dist.init_process_group("nccl")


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

    # Each rank loads its own full-model copy on its own GPU
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
    ).to(device)
    model.eval()

    tok0 = tok.encode("0", add_special_tokens=False)[0]
    tok1 = tok.encode("1", add_special_tokens=False)[0]

    mode_tag = "thinking"

    def score_split(split_name, target_rows):
        n_total = len(target_rows)
        for start in range(0, n_total, args.chunk_size):
            end = min(start + args.chunk_size, n_total)
            chunk_idx = start // args.chunk_size
            if chunk_idx % world_size != rank:
                continue  # this chunk belongs to another rank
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
                        return_dict_in_generate=True,
                        output_scores=True,
                    )
                logits_p = outm.logits[0, -1, :]
                probs_p = torch.softmax(
                    logits_p[
                        torch.tensor([tok0, tok1], device=logits_p.device)
                    ],
                    dim=0,
                )
                score_prompt_tail = float(probs_p[1].cpu())

                gen_ids = gen_out.sequences[0][enc["input_ids"].shape[1] :]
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

                pred, status = parse_json_resp(final_txt)
                score_label_token = find_final_label_token_score(
                    gen_out, gen_ids, tok, tok0, tok1
                )

                gold = list(r.get("labels", {}).values())[0]
                out.append(
                    {
                        "index": i,
                        "gold": int(gold),
                        "score": score_label_token,
                        "score_prompt_tail": score_prompt_tail,
                        "score_label_token": score_label_token,
                        "pred_label": pred,
                        "n_gen_tokens": int(len(gen_ids)),
                        "thinking": thinking_txt,
                        "final_response": str(final_txt)[:2000],
                        "raw_response_with_special": text_with_special[:4000],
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

    # Wait for every rank to finish before aggregation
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

        rows_out = []
        arm_base = "clmbrcosine_gemma4_thinking"

        sv = np.array([x["score_label_token"] for x in val_items])
        st = np.array([x["score_label_token"] for x in test_items])
        thr = select_threshold(yv, sv)
        auc, ap, f1v = metrics(yt, st, thr)
        rows_out.append([task, arm_base + "_label_token_logit", auc, ap, f1v])

        sv2 = np.array([x["score_prompt_tail"] for x in val_items])
        st2 = np.array([x["score_prompt_tail"] for x in test_items])
        thr2 = select_threshold(yv, sv2)
        auc2, ap2, f1v2 = metrics(yt, st2, thr2)
        rows_out.append([task, arm_base + "_prompt_tail", auc2, ap2, f1v2])

        sv3 = np.array(
            [
                float(x["pred_label"]) if x["pred_label"] is not None
                else x["score_prompt_tail"]
                for x in val_items
            ]
        )
        st3 = np.array(
            [
                float(x["pred_label"]) if x["pred_label"] is not None
                else x["score_prompt_tail"]
                for x in test_items
            ]
        )
        thr3 = select_threshold(yv, sv3)
        auc3, ap3, f1v3 = metrics(yt, st3, thr3)
        rows_out.append([task, arm_base + "_pred_label", auc3, ap3, f1v3])

        resdir = args.run_root / "results"
        resdir.mkdir(parents=True, exist_ok=True)
        csv_path = resdir / f"comparison_{arm_base}.csv"
        with csv_path.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["task", "arm", "auroc", "auprc", "f1"])
            w.writerows(rows_out)

        n_ok = sum(1 for x in test_items if x["status"] == "ok")
        n_pf = sum(1 for x in test_items if x["status"] == "parse_failed")
        avg_gen_tokens = float(np.mean([x["n_gen_tokens"] for x in test_items]))
        summary = {
            "task": task,
            "mode": mode_tag,
            "world_size": world_size,
            "val_n": len(val_items),
            "test_n": len(test_items),
            "test_ok": n_ok,
            "test_parse_failed": n_pf,
            "avg_test_gen_tokens": avg_gen_tokens,
            "results": rows_out,
        }
        (resdir / "summary_thinking.json").write_text(
            json.dumps(summary, indent=2) + "\n"
        )
        print(json.dumps(summary, indent=2))

    cleanup_dist()


if __name__ == "__main__":
    main()
