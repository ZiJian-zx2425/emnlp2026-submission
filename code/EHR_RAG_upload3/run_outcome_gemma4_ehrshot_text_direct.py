#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, random
from pathlib import Path
import numpy as np
import torch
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
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--model-path",
        type=str,
        default="/path/to/workspace/hf_models/Gemma-4-26B-A4B-it",
    )
    p.add_argument("--chunk-size", type=int, default=500)
    return p.parse_args()


def meta(r):
    return r.get("metadata") or {}


def infer_task(rows):
    keys = list((rows[0].get("labels") or {}).keys())
    if len(keys) != 1:
        raise ValueError(keys)
    return keys[0]


def extract_summary(doc, max_chars=1400):
    return str(doc)[:max_chars]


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
    auprc = float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else None
    f1 = float(f1_score(y, pred, zero_division=0))
    return auroc, auprc, f1


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    args.run_root.mkdir(parents=True, exist_ok=True)
    pred_dir = args.run_root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)
    progress_path = args.run_root / "progress.json"
    rows = [json.loads(line) for line in args.input_jsonl.open() if line.strip()]
    task = infer_task(rows)
    neg, pos = TASK_LABELS[task]
    val = [r for r in rows if meta(r).get("split") == "val"]
    test = [r for r in rows if meta(r).get("split") == "test"]
    tok = AutoTokenizer.from_pretrained(
        args.model_path, trust_remote_code=True, local_files_only=True
    )
    tok.pad_token_id = tok.pad_token_id or tok.eos_token_id
    model = AutoModelForCausalLM.from_pretrained(
        args.model_path,
        trust_remote_code=True,
        local_files_only=True,
        torch_dtype=torch.bfloat16,
        device_map="auto",
    )
    model.eval()
    tok0 = tok.encode("0", add_special_tokens=False)[0]
    tok1 = tok.encode("1", add_special_tokens=False)[0]

    def score_split(split_name, target_rows):
        for start in range(0, len(target_rows), args.chunk_size):
            end = min(start + args.chunk_size, len(target_rows))
            cp = pred_dir / f"{task}_{split_name}_{start:06d}_{end - 1:06d}.json"
            if cp.exists():
                continue
            out = []
            for i in range(start, end):
                r = target_rows[i]
                current = extract_summary(r.get("history_document", ""))
                user = f'# Task\nClinical Outcome Prediction: {task}\n\n# Label Definition\n0 = {neg}\n1 = {pos}\n\n# Current Patient\n{current}\n\n# Response Format\nReturn ONLY valid JSON with one key: label. Use 0 for {neg}. Use 1 for {pos}. Example: {{"label": 1}}'
                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ]
                pt = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                enc = tok(pt, return_tensors="pt", truncation=True, max_length=8192)
                enc = {k: v.to(model.device) for k, v in enc.items()}
                with torch.inference_mode():
                    outm = model(**enc)
                    gen = model.generate(**enc, max_new_tokens=4, do_sample=False)
                logits = outm.logits[0, -1, :]
                probs = torch.softmax(
                    logits[torch.tensor([tok0, tok1], device=logits.device)], dim=0
                )
                raw = tok.decode(
                    gen[0][enc["input_ids"].shape[1] :], skip_special_tokens=True
                )
                try:
                    import re, json as _json

                    m = re.search(r"\{.*\}", raw, re.S)
                    if m:
                        pred = int(_json.loads(m.group(0)).get("label"))
                    else:
                        pred_txt = raw.strip().split()[0] if raw.strip() else ""
                        pred = 0 if pred_txt == "0" else 1 if pred_txt == "1" else None
                except Exception:
                    pred_txt = raw.strip().split()[0] if raw.strip() else ""
                    pred = 0 if pred_txt == "0" else 1 if pred_txt == "1" else None
                gold = list(r.get("labels", {}).values())[0]
                out.append(
                    {
                        "index": i,
                        "gold": int(gold),
                        "score": float(probs[1].cpu()),
                        "pred_label": pred,
                        "raw_response": raw,
                        "status": "ok" if pred is not None else "parse_failed",
                    }
                )
            cp.write_text(json.dumps(out, ensure_ascii=False))
            progress_path.write_text(
                json.dumps(
                    {
                        "task": task,
                        "split_completed": split_name,
                        "last_chunk": cp.name,
                        "n_chunks_val": len(list(pred_dir.glob(f"{task}_val_*.json"))),
                        "n_chunks_test": len(
                            list(pred_dir.glob(f"{task}_test_*.json"))
                        ),
                    },
                    indent=2,
                )
                + "\n"
            )

    score_split("val", val)
    score_split("test", test)
    val_items = []
    test_items = []
    for cp in sorted(pred_dir.glob(f"{task}_val_*.json")):
        val_items.extend(json.loads(cp.read_text()))
    for cp in sorted(pred_dir.glob(f"{task}_test_*.json")):
        test_items.extend(json.loads(cp.read_text()))
    yv = np.array([x["gold"] for x in val_items])
    sv = np.array([x["score"] for x in val_items])
    yt = np.array([x["gold"] for x in test_items])
    st = np.array([x["score"] for x in test_items])
    thr = select_threshold(yv, sv)
    auc, ap, f1 = metrics(yt, st, thr)
    resdir = args.run_root / "results"
    resdir.mkdir(parents=True, exist_ok=True)
    with (resdir / "comparison_outcome_gemma4_ehrshot_text_direct.csv").open(
        "w", newline=""
    ) as f:
        w = csv.writer(f)
        w.writerow(["task", "arm", "auroc", "auprc", "f1"])
        w.writerow([task, "text_direct", auc, ap, f1])


if __name__ == "__main__":
    main()
