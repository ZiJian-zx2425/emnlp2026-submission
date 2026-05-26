#!/usr/bin/env python3
"""
Codex CLI port of the Gemma4 thinking_proba_short pipeline.

Two subcommands:

  1. prepare  — read EHRSHOT patient-level jsonl, build CLMBR k-NN neighbours,
                render the same thinking_proba_short user prompt, write one
                jsonl row per patient to --out-prompts.
  2. finalize — read Codex CLI's per-patient verdict jsonl (raw_jsonl), extract
                the "probability" field, aggregate with existing/other slices,
                select threshold on val, compute AUROC/AUPRC/F1 on test.

Sequencing / continuation:
  --val-range and --test-range (both "start:end", end exclusive) pick a slice.
  Chunk filenames carry the absolute indices, so multiple jobs writing to the
  same {run-root}/predictions/ directory do not collide.

Codex CLI does the inference OUTSIDE this script; this file never imports an
LLM backend and never reads any API key.
"""
from __future__ import annotations
import argparse, csv, json, re, random
from collections import Counter
from pathlib import Path
import numpy as np

TASK_LABELS = {
    "InHospitalMortality": ("no in-hospital death", "in-hospital death"),
    "MortalityNextAdmission": ("no in-hospital death during the next admission",
                               "in-hospital death during the next admission"),
    "LongLengthOfStay": ("not long length of stay", "long length of stay"),
    "Readmission30d": ("no 30-day readmission", "30-day readmission"),
    "ICUTransfer": ("no ICU transfer", "ICU transfer"),
}

# Per-task prompt scaffolding (role, binary definition, and clinical context).
# cutoff: the exact definition EHRSHOT uses for label=1.
# clinical_context: a short list of clinically-grounded risk factors the model
# should weigh. These anchors help calibration (cf. llm4healthcare IJCAI 2024,
# +~19 AUROC points from adding clinical ranges/context).
TASK_DEFINITIONS = {
    "LongLengthOfStay": {
        "role": (
            "You are an experienced hospitalist reviewing an admitted patient "
            "and estimating the probability that they will have a prolonged "
            "hospital stay."
        ),
        "pos_label_text": "long length of stay",
        "pos_cutoff":   "length of stay \u2265 7 days",
        "neg_cutoff":   "length of stay < 7 days",
        "clinical_context": (
            "Factors commonly associated with prolonged LOS include: advanced "
            "age, multiple comorbidities, ICU admission, abnormal vitals or "
            "labs on admission, need for procedures/surgery, poor functional "
            "status, social or discharge-planning barriers, and sepsis or "
            "other acute complications."
        ),
        "pos_short": "LONG",
        "neg_short": "NOT LONG",
    },
    "Readmission30d": {
        "role": (
            "You are an experienced hospitalist reviewing an admitted patient "
            "at discharge and estimating the probability that they will be "
            "readmitted within 30 days."
        ),
        "pos_label_text": "30-day readmission",
        "pos_cutoff": "unplanned hospital readmission within 30 days of the discharge date",
        "neg_cutoff": "no unplanned readmission within 30 days",
        "clinical_context": (
            "Factors commonly associated with 30-day readmission include: "
            "recent prior admissions, multiple chronic comorbidities (CHF, "
            "COPD, CKD, diabetes), polypharmacy, poor medication adherence, "
            "abnormal discharge labs, unresolved acute issues, frailty, "
            "substance use, and social or post-acute care barriers."
        ),
        "pos_short": "READMITTED",
        "neg_short": "NOT READMITTED",
    },
    "ICUTransfer": {
        "role": (
            "You are an experienced hospitalist reviewing an admitted ward "
            "patient and estimating the probability that they will require "
            "transfer to an intensive care unit."
        ),
        "pos_label_text": "ICU transfer",
        "pos_cutoff": "an ICU transfer occurs during the current admission",
        "neg_cutoff": "no ICU transfer occurs during the current admission",
        "clinical_context": (
            "Factors commonly associated with ICU transfer include: "
            "hemodynamic instability (hypotension, tachycardia), respiratory "
            "distress or hypoxemia, sepsis or positive blood cultures, "
            "altered mental status, severe metabolic derangement, acute "
            "kidney or liver injury, and escalating oxygen or vasopressor "
            "requirements."
        ),
        "pos_short": "ICU_TRANSFER",
        "neg_short": "NO_ICU_TRANSFER",
    },
    "InHospitalMortality": {
        "role": (
            "You are an experienced hospitalist reviewing an admitted patient "
            "and estimating the probability that they will die during the "
            "current hospitalization."
        ),
        "pos_label_text": "in-hospital death",
        "pos_cutoff": "death occurs before discharge",
        "neg_cutoff": "the patient is discharged alive",
        "clinical_context": (
            "Factors commonly associated with in-hospital mortality include: "
            "advanced age, ICU admission, sepsis, multi-organ failure, high "
            "illness severity on admission, malignancy, frailty, DNR/comfort "
            "care status, and severe abnormalities in vitals or labs."
        ),
        "pos_short": "DIED",
        "neg_short": "SURVIVED",
    },
}
SYSTEM_PROMPT = (
    "You are an experienced clinical outcome predictor. Return strict JSON only."
)

_PROBA_KEY_RE = re.compile(r'"?probability"?\s*[:=]\s*([0-9]*\.?[0-9]+)', re.I)
_LABEL_KEY_RE = re.compile(r'"?label"?\s*[:=]\s*([01])')


# ───────────────────────── shared helpers ─────────────────────────
def meta(r):
    return r.get("metadata") or {}


def infer_task(rows):
    keys = list((rows[0].get("labels") or {}).keys())
    if len(keys) != 1:
        raise ValueError(keys)
    return keys[0]


def extract_summary(doc, max_chars=1200):
    return str(doc)[:max_chars]


def parse_range(spec, full_len):
    a, b = spec.split(":")
    a = int(a)
    b = full_len if int(b) < 0 else int(b)
    return max(0, a), min(full_len, b)


def parse_proba_resp(text):
    """Same extraction rules as the Gemma4 version so metrics are comparable."""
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


def build_user_long(task, neg, pos, current_full, nb_txt, current_pred_time=None):
    """No truncation, no reasoning-style constraints. 4-section layout with
    strong header bars so the model clearly distinguishes (1) overall task,
    (2) reference (similar) patients, (3) the actual patient to predict, and
    (4) the action it must take. Target patient is last so the model doesn't
    habitually echo the most-recent similar-patient outcome.
    Admission/encounter ID scaffolding is stripped + dates are relativized to
    the patient's own prediction_time so the model focuses on clinical content.
    """
    bar = "=" * 60
    current_clean = _clean_history_doc(current_full, current_pred_time)
    parts = [
        bar,
        "# OVERALL TASK",
        bar,
        f"Clinical Outcome Prediction: {task}",
        "",
        "Label Definition:",
        f"- 0 = {neg}",
        f"- 1 = {pos}",
        "",
        bar,
        "# REFERENCE: SIMILAR PATIENTS FROM DATABASE (with their known outcomes)",
        "# These are NOT the patient you must predict. They are retrieved",
        "# nearest-neighbours (by CLMBR cosine similarity) shown for context only.",
        bar,
        nb_txt,
        "",
        bar,
        "# THE PATIENT TO PREDICT",
        "# This is the patient you must predict the outcome for.",
        bar,
        current_clean,
        "",
        bar,
        "# YOUR TASK",
        bar,
        f"Think about whether the current patient is more likely 0 ({neg}) or 1 ({pos}).",
        "After your reasoning, output ONLY valid JSON with one key: probability.",
        "The value should be a real number in [0.0, 1.0].",
    ]
    return "\n".join(parts)


def build_user(task, neg, pos, current_summary, nb_txt, kb_txt=None):
    """v3-style prompt: Task + Label Definition + (optional KB) + Current Patient
    + Similar Patients + Reasoning Constraints + Response Format.

    This mirrors the Gemma4 thinking_proba_short_kb template that worked best
    on LoS on the Gemma4 arm. KB section is included only if kb_txt is given.
    """
    parts = [
        f"# Task\nClinical Outcome Prediction: {task}\n",
        f"# Label Definition\n0 = {neg}\n1 = {pos}\n",
    ]
    if kb_txt:
        parts.append(f"# Medical Knowledge (relevant)\n{kb_txt}\n")
    parts.extend([
        f"# Current Patient\n{current_summary}\n",
        f"# Similar Patients from Database\n{nb_txt}\n",
        "# Reasoning Constraints\n"
        "- Reason concisely. Limit your thinking to at most 4 sentences total.\n"
        "- Do NOT list each similar patient's features individually; only mention\n"
        "  the 1-2 most decisive ones.\n"
        + (
            "- Use the medical knowledge above to ground your clinical reasoning\n"
            "  about the current patient.\n"
            if kb_txt else ""
        )
        + f"- Focus on whether the current patient's clinical picture suggests {pos}.\n",
        "# Response Format\n"
        "After reasoning, output ONLY valid JSON with one key: probability.\n"
        f"The value should be a real number between 0.0 and 1.0 representing\n"
        f"your estimated probability that the outcome is {pos}.\n"
        'Example: {"probability": 0.73}',
    ])
    return "\n".join(parts)


def _strip_admission_scaffold(doc):
    """Strip ID scaffolding so the LLM sees clean clinical content. Removes:
      - "Patient <pid> demographics." → "Patient demographics."
      - "Current encounter <eid> summary."
      - "There are X prior admission(s) before this encounter: [...]"
      - "Admission 1 (hadm_id <vid>):"
    Keeps the demographic header and all clinical sections (Lab/Diagnoses/Proc/Med).
    """
    import re
    doc = re.sub(r'^Patient \d+ demographics\.', 'Patient demographics.', doc, flags=re.M)
    doc = re.sub(r'^Current encounter \d+ summary\.\s*\n', '', doc, flags=re.M)
    doc = re.sub(
        r'^There are \d+ prior admission\(s\) before this encounter: \[[^\]]*\]\.\s*\n',
        '', doc, flags=re.M,
    )
    doc = re.sub(r'^Admission \d+ \(hadm_id \d+\):\s*\n', '', doc, flags=re.M)
    # Collapse runs of blank lines that may result.
    doc = re.sub(r'\n{3,}', '\n\n', doc)
    return doc.strip()


def _format_days_back(days):
    """Turn an integer "days before prediction" into a human-readable
    rolling-window label. Negative shouldn't occur (events after pred_t are
    excluded by the builder); guard anyway."""
    if days < 0:
        return f"future ({-days} days ahead)"
    if days == 0:
        return "last day"
    if days < 14:
        return f"last {days + 1} days"
    if days < 60:
        weeks = (days + 1) // 7
        return f"last {weeks} weeks"
    if days < 730:
        months = (days + 1) // 30
        return f"last {months} months"
    years = (days + 1) // 365
    return f"last {years} years"


def _relativize_dates(doc, pred_time_str):
    """Replace absolute dates in the rendered history_document with relative
    labels framed from prediction_time. Pattern matched is the one emitted by
    `_build_lab_measurement_lines` in the legacy builder:
        "YYYY-MM-DD (time from admission: N days)"
    -> "(last N+1 days)" framed from prediction_time.
    Falls back to no-op if pred_time_str is missing/unparseable."""
    import re
    from datetime import datetime
    if not pred_time_str:
        return doc
    pt = None
    s = str(pred_time_str).replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f",
                "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            pt = datetime.strptime(s, fmt)
            break
        except Exception:
            continue
    if pt is None:
        return doc
    pt_date = pt.date()

    def to_relative(m):
        date_str = m.group(1)
        try:
            d = datetime.strptime(date_str, "%Y-%m-%d").date()
        except Exception:
            return m.group(0)
        days_back = (pt_date - d).days
        # Drop the absolute YYYY-MM-DD entirely; use a rolling-window label
        # framed from prediction_time. Format reads naturally in lab lines:
        #   "values=[at last 2 days: 33.8 %; at last day: 35.2 %]"
        return f"at {_format_days_back(days_back)}"

    return re.sub(
        r'(\d{4}-\d{2}-\d{2}) \(time from admission: \d+ days?\)',
        to_relative,
        doc,
    )


def _clean_history_doc(doc, pred_time_str):
    """Strip ID scaffolding + relativize absolute dates."""
    return _relativize_dates(_strip_admission_scaffold(doc), pred_time_str)


def _build_neighbour_block_long(nb_rows, nb_scores, neg, pos):
    """Long-style neighbour block: full history_document (no 800-char trunc),
    with strong per-neighbour sub-headers showing similarity + outcome up front,
    and admission-ID scaffolding stripped + dates relativized to each
    neighbour's own prediction_time."""
    parts = []
    for j, (n, s) in enumerate(zip(nb_rows, nb_scores)):
        n_label = list(n.get("labels", {}).values())[0]
        n_outcome = pos if n_label == 1 else neg
        n_pred_time = (n.get("metadata") or {}).get("prediction_time")
        clean_doc = _clean_history_doc(n.get("history_document", ""), n_pred_time)
        parts.append(
            f"--- NEIGHBOR {j+1}  (similarity={s:.3f}, outcome={n_label}: {n_outcome}) ---\n"
            f"{clean_doc}"
        )
    return "\n\n".join(parts)


# ───────────────────────── prepare ─────────────────────────
def _build_neighbour_block(nb_rows, nb_scores, neg, pos):
    """v3-style neighbour rendering (matches Gemma4 thinking_proba_short_kb):
        Patient N (similarity: 0.XXX):
        <history_document>
        Outcome: <full pos/neg label text> (<0|1>)
    """
    parts = []
    for j, (n, s) in enumerate(zip(nb_rows, nb_scores)):
        n_label = list(n.get("labels", {}).values())[0]
        n_outcome = pos if n_label == 1 else neg
        parts.append(
            f"Patient {j+1} (similarity: {s:.3f}):\n"
            f"{extract_summary(n.get('history_document',''), 800)}\n"
            f"Outcome: {n_outcome} ({n_label})"
        )
    return "\n\n".join(parts)


def cmd_prepare(args):
    random.seed(args.seed)
    np.random.seed(args.seed)

    rows = [json.loads(line) for line in args.input_jsonl.open() if line.strip()]
    task = infer_task(rows)
    neg, pos = TASK_LABELS[task]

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

    args.out_prompts.parent.mkdir(parents=True, exist_ok=True)

    style = getattr(args, "prompt_style", "short")
    print(f"[prepare] prompt_style = {style}", flush=True)

    def emit_slice(split_name, full_rows, lo, hi, out_handle):
        n_written = 0
        for i in range(lo, hi):
            r = full_rows[i]
            nb_rows, nb_scores = topk(
                np.asarray(r["history_clmbr_embedding"], dtype=np.float32)
            )
            if style == "long":
                nb_txt = _build_neighbour_block_long(nb_rows, nb_scores, neg, pos)
                user = build_user_long(
                    task, neg, pos,
                    r.get("history_document", ""),   # ← no truncation
                    nb_txt,
                    current_pred_time=meta(r).get("prediction_time"),
                )
            else:
                nb_txt = _build_neighbour_block(nb_rows, nb_scores, neg, pos)
                user = build_user(
                    task, neg, pos,
                    extract_summary(r.get("history_document", ""), 1200),
                    nb_txt,
                )
            gold = list(r.get("labels", {}).values())[0]
            md = meta(r)
            rec = {
                "task": task,
                "split": split_name,
                "index": i,
                "patient_id": md.get("patient_id"),
                "encounter_id": md.get("encounter_id"),
                "gold": int(gold),
                "system_prompt": SYSTEM_PROMPT,
                "user_prompt": user,
            }
            out_handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
            n_written += 1
        return n_written

    with args.out_prompts.open("w") as fh:
        n_val = emit_slice("val", val, val_a, val_b, fh) if val_b > val_a else 0
        n_test = emit_slice("test", test, test_a, test_b, fh) if test_b > test_a else 0

    manifest = {
        "task": task,
        "input_jsonl": str(args.input_jsonl),
        "val_range": [val_a, val_b],
        "test_range": [test_a, test_b],
        "n_val_written": n_val,
        "n_test_written": n_test,
        "n_total_written": n_val + n_test,
        "full_val": len(val),
        "full_test": len(test),
        "full_train": len(train),
        "top_k": args.top_k,
        "out_prompts": str(args.out_prompts),
    }
    manifest_path = args.out_prompts.with_suffix(".manifest.json")
    manifest_path.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


# ───────────────────────── finalize ─────────────────────────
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


def _read_verdict_row(row):
    """Extract (gold, score, status, text_used_for_parsing) from a raw-jsonl row."""
    gold = row.get("gold")
    # prefer explicit parsed.probability if Codex provided it
    parsed = row.get("parsed")
    if isinstance(parsed, dict):
        if "probability" in parsed:
            try:
                p = float(parsed["probability"])
                if 0.0 <= p <= 1.0:
                    return gold, p, "ok", str(parsed)
            except Exception:
                pass
        if "label" in parsed:
            try:
                lab = int(parsed["label"])
                if lab in (0, 1):
                    return gold, float(lab), "ok_label_only", str(parsed)
            except Exception:
                pass
    # fall back to raw_text regex
    text = row.get("raw_text") or row.get("text") or ""
    p, status = parse_proba_resp(text)
    if p is not None:
        return gold, p, status, text
    return gold, None, "parse_failed", text


def cmd_finalize(args):
    raw_rows = []
    for fp in args.raw_jsonl:
        for line in fp.open():
            line = line.strip()
            if not line:
                continue
            try:
                raw_rows.append(json.loads(line))
            except Exception:
                continue
    print(f"[finalize] loaded {len(raw_rows)} verdict rows from "
          f"{len(args.raw_jsonl)} file(s).")

    val_items, test_items = [], []
    n_miss_gold = 0
    n_miss_split = 0
    for row in raw_rows:
        split = row.get("split")
        gold, score, status, _ = _read_verdict_row(row)
        if gold is None:
            n_miss_gold += 1
            continue
        if split not in {"val", "test"}:
            n_miss_split += 1
            continue
        rec = {
            "index": row.get("index"),
            "gold": int(gold),
            "score": score,
            "status": status,
        }
        (val_items if split == "val" else test_items).append(rec)

    # Dedup by index (latest row wins — Codex reruns)
    def _dedup(items):
        by_idx = {}
        for x in items:
            by_idx[x["index"]] = x
        return sorted(by_idx.values(), key=lambda x: (x["index"] is None, x["index"]))

    val_items = _dedup(val_items)
    test_items = _dedup(test_items)
    print(f"[finalize] val={len(val_items)}  test={len(test_items)}  "
          f"miss_gold={n_miss_gold}  miss_split={n_miss_split}")

    # Fill parse failures with fallback value (default 0.5)
    def _arr(items, fallback):
        return np.array([
            x["score"] if x["score"] is not None else fallback
            for x in items
        ])

    yv = np.array([x["gold"] for x in val_items])
    yt = np.array([x["gold"] for x in test_items])
    sv = _arr(val_items, args.fallback_score)
    st = _arr(test_items, args.fallback_score)

    if len(yt) == 0:
        print("[finalize] no test items to compute metrics; skipping.")
        return

    # Use a fixed threshold of 0.5 (instead of selecting on val) so this
    # method is comparable with other baselines that also use thr=0.5.
    thr = 0.5
    auc, ap, f1v = metrics(yt, st, thr)

    status_counts = Counter(x["status"] for x in test_items)
    score_hist = {}
    for lo in np.arange(0.0, 1.0, 0.1):
        hi = lo + 0.1
        mask = (st >= lo) & (st < hi) if hi < 1.0 else (st >= lo) & (st <= 1.0)
        n0 = int(((yt == 0) & mask).sum())
        n1 = int(((yt == 1) & mask).sum())
        score_hist[f"[{lo:.1f},{hi:.1f})"] = {
            "gold0": n0, "gold1": n1, "total": n0 + n1
        }

    args.out_root.mkdir(parents=True, exist_ok=True)
    csv_path = args.out_root / f"comparison_{args.out_tag}.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "arm", "auroc", "auprc", "f1", "thr", "n_val", "n_test"])
        w.writerow([
            args.task, f"codex_thinking_proba_short_{args.out_tag}",
            auc, ap, f1v, thr, len(val_items), len(test_items),
        ])
    summary = {
        "task": args.task,
        "out_tag": args.out_tag,
        "n_val": len(val_items), "n_test": len(test_items),
        "test_status_counts": dict(status_counts),
        "test_score_distribution": score_hist,
        "results": {
            "auroc": auc, "auprc": ap, "f1": f1v, "thr": thr,
        },
    }
    (args.out_root / f"summary_{args.out_tag}.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(f"[finalize] wrote {csv_path}")
    print(json.dumps(summary, indent=2))


# ───────────────────────── CLI ─────────────────────────
def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)

    pp = sub.add_parser("prepare",
                        help="Render one jsonl row per patient for Codex to adjudicate.")
    pp.add_argument("--input-jsonl", type=Path, required=True)
    pp.add_argument("--out-prompts", type=Path, required=True)
    pp.add_argument("--val-range", type=str, default="0:0",
                    help='"start:end", end exclusive; "0:0" = skip.')
    pp.add_argument("--test-range", type=str, default="0:0")
    pp.add_argument("--top-k", type=int, default=5)
    pp.add_argument("--seed", type=int, default=42)
    pp.add_argument("--prompt-style", type=str, default="short",
                    choices=["short", "long"],
                    help='"short" = current 1200/800-char truncation + reasoning constraints; '
                         '"long" = no truncation + free-form reasoning.')
    pp.set_defaults(func=cmd_prepare)

    pf = sub.add_parser("finalize",
                        help="Aggregate one or more raw.jsonl files from Codex runs.")
    pf.add_argument("--raw-jsonl", type=Path, nargs="+", required=True)
    pf.add_argument("--out-root", type=Path, required=True)
    pf.add_argument("--out-tag", type=str, required=True)
    pf.add_argument("--task", type=str, required=True)
    pf.add_argument("--fallback-score", type=float, default=0.5,
                    help="Score for parse-failed rows (default 0.5).")
    pf.set_defaults(func=cmd_finalize)

    args = p.parse_args()
    args.func(args)


if __name__ == "__main__":
    main()
