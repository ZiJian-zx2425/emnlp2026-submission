#!/usr/bin/env python3
"""
Single-GPU version of the Gemma4 thinking + probability + short-thinking baseline.

No torch.distributed; pick a slice of val/test via --val-range and --test-range
("start:end", end-exclusive, "0:0" to skip a split). Writes per-chunk JSON files
named with absolute indices, so multiple jobs can write to the same predictions/
directory without overwriting each other. Aggregation runs at the end ONLY if
every expected chunk for the FULL split is already on disk; otherwise it just
exits and you run aggregate_proba_short.py separately when all jobs finish.
"""
from __future__ import annotations
import argparse, csv, json, os, re, random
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
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--model-path",
        type=str,
        default="/path/to/workspace/hf_models/Gemma-4-26B-A4B-it",
    )
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument(
        "--val-range", type=str, default="0:-1",
        help='"start:end" absolute indices into val (end exclusive); '
             '"0:-1" means full split; "0:0" means skip val.',
    )
    p.add_argument(
        "--test-range", type=str, default="0:-1",
        help='Same semantics as --val-range, but for test.',
    )
    return p.parse_args()


def parse_range(spec, full_len):
    a, b = spec.split(":")
    a = int(a)
    b = full_len if int(b) < 0 else int(b)
    return max(0, a), min(full_len, b)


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


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)

    args.run_root.mkdir(parents=True, exist_ok=True)
    pred_dir = args.run_root / "predictions"
    pred_dir.mkdir(parents=True, exist_ok=True)

    rows = [json.loads(line) for line in args.input_jsonl.open() if line.strip()]
    task = infer_task(rows)
    neg, pos = TASK_LABELS[task]

    train = [r for r in rows if meta(r).get("split") == "train"]
    val   = [r for r in rows if meta(r).get("split") == "val"]
    test  = [r for r in rows if meta(r).get("split") == "test"]

    val_a, val_b   = parse_range(args.val_range,  len(val))
    test_a, test_b = parse_range(args.test_range, len(test))
    print(f"Slice: val[{val_a}:{val_b}]  test[{test_a}:{test_b}]  "
          f"(full sizes val={len(val)} test={len(test)})", flush=True)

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

    if val_b > val_a or test_b > test_a:
        device = torch.device("cuda:0")
        torch.cuda.set_device(0)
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
    else:
        print("Empty slice for both val and test; skipping inference.", flush=True)
        tok = model = device = tok0 = tok1 = None

    mode_tag = "thinking_proba_short"

    def score_split(split_name, full_rows, lo, hi):
        if hi <= lo:
            return
        for start in range(lo, hi, args.chunk_size):
            end = min(start + args.chunk_size, hi)
            cp = (
                pred_dir
                / f"{task}_{split_name}_{mode_tag}_{start:06d}_{end - 1:06d}.json"
            )
            if cp.exists():
                print(f"  skip existing {cp.name}", flush=True)
                continue
            print(f"  start chunk {cp.name}", flush=True)
            out = []
            for i in range(start, end):
                r = full_rows[i]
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
                    proba = score_prompt_tail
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
                    }
                )
            cp.write_text(json.dumps(out, ensure_ascii=False))
            print(f"  wrote {cp.name} ({len(out)} samples)", flush=True)

    score_split("val", val, val_a, val_b)
    score_split("test", test, test_a, test_b)

    # Optional in-script aggregation: only runs if every chunk for the FULL
    # split (not just our slice) is already on disk.
    def have_all_chunks(split_name, full_len):
        covered = np.zeros(full_len, dtype=bool)
        for cp in pred_dir.glob(f"{task}_{split_name}_{mode_tag}_*.json"):
            m = re.search(r"_(\d{6})_(\d{6})\.json$", cp.name)
            if m:
                lo_, hi_ = int(m.group(1)), int(m.group(2))
                covered[lo_: hi_ + 1] = True
        return bool(covered.all()), int(covered.sum()), int(full_len)

    val_full, vc, vt = have_all_chunks("val", len(val))
    test_full, tc, tt = have_all_chunks("test", len(test))
    print(f"After this job: val coverage = {vc}/{vt}  "
          f"test coverage = {tc}/{tt}", flush=True)
    if not (val_full and test_full):
        print("Not all chunks present yet; skipping aggregation. "
              "Run aggregate_proba_short.py later.", flush=True)
        return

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
    thr = select_threshold(yv, sv)
    auc, ap, f1v = metrics(yt, st, thr)

    sv_pt = np.array([x["score_prompt_tail"] for x in val_items])
    st_pt = np.array([x["score_prompt_tail"] for x in test_items])
    thr_pt = select_threshold(yv, sv_pt)
    auc_pt, ap_pt, f1_pt = metrics(yt, st_pt, thr_pt)

    rows_out = [
        ["task", "arm", "auroc", "auprc", "f1", "thr"],
        [task, "clmbrcosine_gemma4_thinking_proba_short", auc, ap, f1v, thr],
        [task, "clmbrcosine_gemma4_thinking_proba_short_prompt_tail",
         auc_pt, ap_pt, f1_pt, thr_pt],
    ]
    resdir = args.run_root / "results"
    resdir.mkdir(parents=True, exist_ok=True)
    with (
        resdir / "comparison_clmbrcosine_gemma4_thinking_proba_short.csv"
    ).open("w", newline="") as f:
        w = csv.writer(f)
        for row in rows_out:
            w.writerow(row)
    print("Aggregation done. Wrote csv to results/.", flush=True)


if __name__ == "__main__":
    main()
