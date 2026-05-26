#!/usr/bin/env python3
"""
Evaluate a binary-decision raw.jsonl produced by run_codex_row_inference.py --binary.

For each row, gold ∈ {0,1} and parsed.decision ∈ {0,1}. Compute confusion matrix
and the metrics typically reported alongside other models:

  Sensitivity (Recall, TPR), Specificity (TNR), PPV (Precision), NPV,
  F1, Accuracy, Balanced Accuracy, MCC, Cohen's kappa.

Also write a JSON summary so it can be aggregated alongside the prob-output runs.

Usage:
    python eval_binary_metrics.py \
        --raw  /path/to/raw_val0_0_test0_500.jsonl \
        --out  /path/to/results/binary_metrics.json \
        --tag  notesrag_binary_500 \
        --task Readmission30d
"""

import argparse
import json
import math
from pathlib import Path


def load_pred_gold(raw_path: Path):
    pred, gold = [], []
    n_skip = 0
    with raw_path.open() as f:
        for line in f:
            r = json.loads(line)
            parsed = r.get("parsed")
            if parsed is None or "decision" not in parsed:
                n_skip += 1
                continue
            pred.append(int(parsed["decision"]))
            gold.append(int(r["gold"]))
    return pred, gold, n_skip


def confusion(pred, gold):
    tp = tn = fp = fn = 0
    for p, g in zip(pred, gold):
        if p == 1 and g == 1: tp += 1
        elif p == 0 and g == 0: tn += 1
        elif p == 1 and g == 0: fp += 1
        elif p == 0 and g == 1: fn += 1
    return tp, fp, tn, fn


def safe_div(a, b):
    return a / b if b > 0 else float("nan")


def metrics(tp, fp, tn, fn):
    n = tp + fp + tn + fn
    sens = safe_div(tp, tp + fn)            # TPR / recall
    spec = safe_div(tn, tn + fp)            # TNR
    ppv  = safe_div(tp, tp + fp)            # precision
    npv  = safe_div(tn, tn + fn)
    acc  = safe_div(tp + tn, n)
    bacc = (sens + spec) / 2 if not (math.isnan(sens) or math.isnan(spec)) else float("nan")
    if not (math.isnan(sens) or math.isnan(ppv)) and (sens + ppv) > 0:
        f1 = 2 * sens * ppv / (sens + ppv)
    else:
        f1 = float("nan")
    # MCC
    denom = math.sqrt((tp + fp) * (tp + fn) * (tn + fp) * (tn + fn))
    mcc = (tp * tn - fp * fn) / denom if denom > 0 else float("nan")
    # Cohen's kappa
    po = acc
    p_yes = ((tp + fp) / n) * ((tp + fn) / n) if n > 0 else 0
    p_no  = ((tn + fp) / n) * ((tn + fn) / n) if n > 0 else 0
    pe = p_yes + p_no
    kappa = (po - pe) / (1 - pe) if (1 - pe) > 0 else float("nan")
    return {
        "n": n,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
        "sensitivity": sens,
        "specificity": spec,
        "ppv_precision": ppv,
        "npv": npv,
        "f1": f1,
        "accuracy": acc,
        "balanced_accuracy": bacc,
        "mcc": mcc,
        "kappa": kappa,
        "prevalence_gold": safe_div(tp + fn, n),
        "pred_pos_rate": safe_div(tp + fp, n),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--raw", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--tag", required=True)
    ap.add_argument("--task", required=True)
    args = ap.parse_args()

    pred, gold, n_skip = load_pred_gold(args.raw)
    tp, fp, tn, fn = confusion(pred, gold)
    m = metrics(tp, fp, tn, fn)
    m["task"] = args.task
    m["tag"] = args.tag
    m["raw_jsonl"] = str(args.raw)
    m["n_unparsed_skipped"] = n_skip

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w") as f:
        json.dump(m, f, indent=2)

    print(f"\n{'=' * 60}")
    print(f"Binary metrics — {args.task} ({args.tag})")
    print('=' * 60)
    print(f"  n: {m['n']}  (skipped unparsed: {n_skip})")
    print(f"  confusion: TP={tp}  FP={fp}  TN={tn}  FN={fn}")
    print(f"  prevalence (gold): {m['prevalence_gold']:.4f}")
    print(f"  pred-pos rate:     {m['pred_pos_rate']:.4f}")
    print(f"  --")
    print(f"  Sensitivity (TPR/Recall):  {m['sensitivity']:.4f}")
    print(f"  Specificity (TNR):         {m['specificity']:.4f}")
    print(f"  PPV (Precision):           {m['ppv_precision']:.4f}")
    print(f"  NPV:                       {m['npv']:.4f}")
    print(f"  F1:                        {m['f1']:.4f}")
    print(f"  Accuracy:                  {m['accuracy']:.4f}")
    print(f"  Balanced Accuracy:         {m['balanced_accuracy']:.4f}")
    print(f"  MCC:                       {m['mcc']:.4f}")
    print(f"  Cohen's kappa:             {m['kappa']:.4f}")
    print(f"\nSaved → {args.out}")


if __name__ == "__main__":
    main()
