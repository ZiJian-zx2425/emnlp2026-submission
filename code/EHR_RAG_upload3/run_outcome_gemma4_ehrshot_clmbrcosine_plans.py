#!/usr/bin/env python3
"""
CLMBR-cosine + Gemma4 with three scoring improvements (label_then_reason only).

Plan A: Score from generated label-token logit (instead of pre-generation prompt logit)
Plan B: pred_label as score + parse-failure fallback + val-set calibration
Plan C: Reasoning-first prompt; score from post-reasoning label-token logit
"""
from __future__ import annotations
import argparse, csv, json, re, random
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
SYSTEM_PROMPT = "You are an experienced clinical outcome predictor. Return strict JSON only."


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument(
        "--model-path", type=str,
        default="/path/to/workspace/hf_models/Gemma-4-26B-A4B-it",
    )
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--plan", choices=["A", "B", "C"], required=True)
    p.add_argument("--max-samples", type=int, default=0,
                   help="Max samples per split; 0 = all")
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
    m = re.search(r"\{.*\}", text, re.S)
    if not m:
        return None, text, "parse_failed"
    try:
        obj = json.loads(m.group(0))
        pred = int(obj.get("label"))
        return pred, str(obj.get("reasoning", "")), "ok"
    except Exception:
        return None, text, "parse_failed"


# ── prompt builders ──────────────────────────────────────────────
def _base_prompt(task, neg, pos, current_summary, nb_txt):
    return (
        f"# Task\nClinical Outcome Prediction: {task}\n\n"
        f"# Label Definition\n0 = {neg}\n1 = {pos}\n\n"
        f"# Current Patient\n{current_summary}\n\n"
        f"# Similar Patients from Database\n{nb_txt}\n\n"
    )


def build_user_label_first(task, neg, pos, current_summary, nb_txt):
    """Plan A / B: label before reasoning (same as original)."""
    return (
        _base_prompt(task, neg, pos, current_summary, nb_txt)
        + "# Response Format\n"
          "Return ONLY valid JSON with keys: label, reasoning. "
          f"First decide label. Use 0 for {neg}. Use 1 for {pos}. "
          'Then explain briefly in reasoning. '
          'Example: {"label": 1, "reasoning": "..."}'
    )


def build_user_reason_first(task, neg, pos, current_summary, nb_txt):
    """Plan C: reasoning before label."""
    return (
        _base_prompt(task, neg, pos, current_summary, nb_txt)
        + "# Response Format\n"
          "Return ONLY valid JSON with keys: reasoning, label. "
          "First explain your clinical reasoning briefly, "
          f"then decide the label. Use 0 for {neg}. Use 1 for {pos}. "
          'Example: {"reasoning": "...", "label": 1}'
    )


# ── scoring helpers ──────────────────────────────────────────────
def find_label_token_score(gen_out, gen_ids, tok, tok0, tok1):
    """Return P(label=1) from the logit at the generated label-digit position."""
    for idx in range(len(gen_ids)):
        decoded = tok.decode([gen_ids[idx]]).strip()
        if decoded in ("0", "1"):
            prefix = tok.decode(gen_ids[:idx]).lower()
            if "label" in prefix:
                logits_at = gen_out.scores[idx][0]
                probs = torch.softmax(
                    logits_at[torch.tensor([tok0, tok1],
                                           device=logits_at.device)],
                    dim=0,
                )
                return float(probs[1].cpu())
    return 0.5  # fallback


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
    f1val = float(f1_score(y, pred, zero_division=0))
    return auroc, auprc, f1val


# ── main ─────────────────────────────────────────────────────────
def main():
    args = parse_args()
    plan = args.plan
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

    train = [r for r in rows if meta(r).get("split") == "train"]
    val   = [r for r in rows if meta(r).get("split") == "val"]
    test  = [r for r in rows if meta(r).get("split") == "test"]
    if args.max_samples > 0:
        val  = val[: args.max_samples]
        test = test[: args.max_samples]

    # CLMBR index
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

    # model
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

    mode_tag = f"plan{plan}"

    def score_split(split_name, target_rows):
        for start in range(0, len(target_rows), args.chunk_size):
            end = min(start + args.chunk_size, len(target_rows))
            cp = (
                pred_dir
                / f"{task}_{split_name}_{mode_tag}_{start:06d}_{end - 1:06d}.json"
            )
            if cp.exists():
                continue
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

                # ── build prompt ──
                if plan == "C":
                    user = build_user_reason_first(
                        task, neg, pos,
                        extract_summary(r.get("history_document", ""), 1200),
                        nb_txt,
                    )
                else:
                    user = build_user_label_first(
                        task, neg, pos,
                        extract_summary(r.get("history_document", ""), 1200),
                        nb_txt,
                    )

                messages = [
                    {"role": "system", "content": SYSTEM_PROMPT},
                    {"role": "user", "content": user},
                ]
                pt = tok.apply_chat_template(
                    messages, tokenize=False, add_generation_prompt=True
                )
                enc = tok(pt, return_tensors="pt", truncation=True, max_length=8192)
                enc = {k: v.to(model.device) for k, v in enc.items()}

                # ── inference ──
                with torch.inference_mode():
                    if plan in ("A", "C"):
                        max_tok = 300 if plan == "C" else 128
                        gen_out = model.generate(
                            **enc,
                            max_new_tokens=max_tok,
                            do_sample=False,
                            return_dict_in_generate=True,
                            output_scores=True,
                        )
                        gen_ids = gen_out.sequences[0][enc["input_ids"].shape[1] :]
                        text = tok.decode(gen_ids, skip_special_tokens=True)
                        score = find_label_token_score(
                            gen_out, gen_ids, tok, tok0, tok1
                        )

                    else:  # Plan B
                        outm = model(**enc)
                        gen = model.generate(
                            **enc, max_new_tokens=128, do_sample=False
                        )
                        logits = outm.logits[0, -1, :]
                        probs = torch.softmax(
                            logits[
                                torch.tensor(
                                    [tok0, tok1], device=logits.device
                                )
                            ],
                            dim=0,
                        )
                        orig_score = float(probs[1].cpu())
                        text = tok.decode(
                            gen[0][enc["input_ids"].shape[1] :],
                            skip_special_tokens=True,
                        )

                pred, reasoning, status = parse_json_resp(text)
                gold = list(r.get("labels", {}).values())[0]

                # ── Plan B scoring ──
                if plan == "B":
                    if status == "ok" and pred is not None:
                        # pred_label + tiny perturbation for AUROC tie-breaking
                        score = float(pred) + (orig_score - 0.5) * 0.01
                    else:
                        # regex fallback
                        m_fb = re.search(r'"?label"?\s*[:=]\s*([01])', text)
                        if m_fb:
                            pred = int(m_fb.group(1))
                            score = float(pred) + (orig_score - 0.5) * 0.01
                            reasoning = text
                            status = "regex_fallback"
                        else:
                            # neighbour majority-vote fallback
                            nb_labels = [
                                list(n.get("labels", {}).values())[0]
                                for n in nb_rows
                            ]
                            score = float(np.mean(nb_labels))
                            pred = int(round(score))
                            reasoning = f"fallback_neighbor_vote: {nb_labels}"
                            status = "neighbor_fallback"

                out.append(
                    {
                        "index": i,
                        "gold": int(gold),
                        "score": score,
                        "pred_label": pred,
                        "reasoning": reasoning,
                        "raw_response": text,
                        "status": status,
                    }
                )
            cp.write_text(json.dumps(out, ensure_ascii=False))
            progress_path.write_text(
                json.dumps(
                    {
                        "task": task,
                        "plan": plan,
                        "split_completed": split_name,
                        "last_chunk": cp.name,
                    },
                    indent=2,
                )
                + "\n"
            )

    score_split("val", val)
    score_split("test", test)

    # ── aggregate ────────────────────────────────────────────────
    val_items, test_items = [], []
    for cp in sorted(pred_dir.glob(f"{task}_val_{mode_tag}_*.json")):
        val_items.extend(json.loads(cp.read_text()))
    for cp in sorted(pred_dir.glob(f"{task}_test_{mode_tag}_*.json")):
        test_items.extend(json.loads(cp.read_text()))
    val_items.sort(key=lambda x: x["index"])
    test_items.sort(key=lambda x: x["index"])

    yv = np.array([x["gold"] for x in val_items])
    sv = np.array([x["score"] for x in val_items])
    yt = np.array([x["gold"] for x in test_items])
    st = np.array([x["score"] for x in test_items])

    rows_out = []
    arm = f"clmbrcosine_gemma4_ltr_plan{plan}"

    if plan == "B":
        # calibrated via logistic regression on val set
        from sklearn.linear_model import LogisticRegression

        clf = LogisticRegression(max_iter=1000, random_state=args.seed)
        clf.fit(sv.reshape(-1, 1), yv)
        sv_cal = clf.predict_proba(sv.reshape(-1, 1))[:, 1]
        st_cal = clf.predict_proba(st.reshape(-1, 1))[:, 1]
        thr = select_threshold(yv, sv_cal)
        auc, ap, f1val = metrics(yt, st_cal, thr)
        rows_out.append([task, arm + "_calibrated", auc, ap, f1val])
        # also raw
        thr_raw = select_threshold(yv, sv)
        auc_r, ap_r, f1_r = metrics(yt, st, thr_raw)
        rows_out.append([task, arm + "_raw", auc_r, ap_r, f1_r])
    else:
        thr = select_threshold(yv, sv)
        auc, ap, f1val = metrics(yt, st, thr)
        rows_out.append([task, arm, auc, ap, f1val])

    resdir = args.run_root / "results"
    resdir.mkdir(parents=True, exist_ok=True)
    csv_path = resdir / f"comparison_{arm}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "arm", "auroc", "auprc", "f1"])
        w.writerows(rows_out)

    # summary
    n_ok = sum(1 for x in test_items if x["status"] == "ok")
    n_pf = sum(1 for x in test_items if x["status"] == "parse_failed")
    n_rf = sum(1 for x in test_items if x["status"] == "regex_fallback")
    n_nf = sum(1 for x in test_items if x["status"] == "neighbor_fallback")
    summary = {
        "plan": plan, "task": task,
        "val_n": len(val_items), "test_n": len(test_items),
        "test_ok": n_ok, "test_parse_failed": n_pf,
        "test_regex_fallback": n_rf, "test_neighbor_fallback": n_nf,
        "results": rows_out,
    }
    (resdir / f"summary_plan{plan}.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
