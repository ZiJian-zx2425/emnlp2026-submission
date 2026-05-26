#!/usr/bin/env python3
"""
Standalone aggregation for the proba_short experiment. Reads every chunk in
{run_root}/predictions/, sorts by index, and writes
results/comparison_clmbrcosine_gemma4_thinking_proba_short.csv +
results/summary_thinking_proba_short.json.

Idempotent — safe to re-run after each new chunk lands. Prints what's missing
if not all val/test indices are covered (will not produce metrics in that
case).
"""
from __future__ import annotations
import argparse, csv, json, re
from collections import Counter
from pathlib import Path
import numpy as np


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--task", type=str, required=True)
    p.add_argument("--val-len", type=int, required=True,
                   help="Expected total val sample count (e.g. 1454)")
    p.add_argument("--test-len", type=int, required=True,
                   help="Expected total test sample count (e.g. 1467)")
    p.add_argument(
        "--mode-tag", type=str, default="thinking_proba_short",
        help="Filename middle segment used by inference script.",
    )
    p.add_argument(
        "--require-full", action="store_true",
        help="Abort if not every index is covered (default: warn and continue).",
    )
    return p.parse_args()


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


def coverage(pred_dir: Path, task: str, mode_tag: str, split: str, full_len: int):
    cov = np.zeros(full_len, dtype=bool)
    for cp in pred_dir.glob(f"{task}_{split}_{mode_tag}_*.json"):
        m = re.search(r"_(\d{6})_(\d{6})\.json$", cp.name)
        if not m:
            continue
        lo_, hi_ = int(m.group(1)), int(m.group(2))
        cov[lo_: hi_ + 1] = True
    return cov


def main():
    args = parse_args()
    pred_dir = args.run_root / "predictions"
    if not pred_dir.exists():
        print(f"ERROR: {pred_dir} does not exist.")
        return

    cov_v = coverage(pred_dir, args.task, args.mode_tag, "val", args.val_len)
    cov_t = coverage(pred_dir, args.task, args.mode_tag, "test", args.test_len)
    print(f"val coverage:  {int(cov_v.sum())}/{args.val_len}")
    print(f"test coverage: {int(cov_t.sum())}/{args.test_len}")

    if not (cov_v.all() and cov_t.all()):
        msg = "Coverage incomplete."
        miss_v = np.where(~cov_v)[0]
        miss_t = np.where(~cov_t)[0]
        if len(miss_v):
            print(f"  missing val indices: {miss_v[:10].tolist()}"
                  f"{'...' if len(miss_v) > 10 else ''}  total {len(miss_v)}")
        if len(miss_t):
            print(f"  missing test indices: {miss_t[:10].tolist()}"
                  f"{'...' if len(miss_t) > 10 else ''}  total {len(miss_t)}")
        if args.require_full:
            return
        print("  proceeding with partial set (--require-full not set).")

    val_items, test_items = [], []
    for cp in sorted(pred_dir.glob(f"{args.task}_val_{args.mode_tag}_*.json")):
        val_items.extend(json.loads(cp.read_text()))
    for cp in sorted(pred_dir.glob(f"{args.task}_test_{args.mode_tag}_*.json")):
        test_items.extend(json.loads(cp.read_text()))
    # Dedup by index (in case of overlapping chunks from re-runs)
    seen_v, seen_t = set(), set()
    val_items = [x for x in val_items
                 if not (x["index"] in seen_v or seen_v.add(x["index"]))]
    test_items = [x for x in test_items
                  if not (x["index"] in seen_t or seen_t.add(x["index"]))]
    val_items.sort(key=lambda x: x["index"])
    test_items.sort(key=lambda x: x["index"])

    yv = np.array([x["gold"] for x in val_items])
    yt = np.array([x["gold"] for x in test_items])
    sv = np.array([x["score"] for x in val_items])
    st = np.array([x["score"] for x in test_items])
    sv_pt = np.array([x["score_prompt_tail"] for x in val_items])
    st_pt = np.array([x["score_prompt_tail"] for x in test_items])

    thr = select_threshold(yv, sv)
    auc, ap, f1v = metrics(yt, st, thr)
    thr_pt = select_threshold(yv, sv_pt)
    auc_pt, ap_pt, f1_pt = metrics(yt, st_pt, thr_pt)

    rows_out = [
        ["task", "arm", "auroc", "auprc", "f1", "thr", "n_val", "n_test"],
        [args.task, "clmbrcosine_gemma4_thinking_proba_short",
         auc, ap, f1v, thr, len(val_items), len(test_items)],
        [args.task, "clmbrcosine_gemma4_thinking_proba_short_prompt_tail",
         auc_pt, ap_pt, f1_pt, thr_pt, len(val_items), len(test_items)],
    ]
    resdir = args.run_root / "results"
    resdir.mkdir(parents=True, exist_ok=True)
    csv_path = resdir / "comparison_clmbrcosine_gemma4_thinking_proba_short.csv"
    with csv_path.open("w", newline="") as f:
        w = csv.writer(f)
        for row in rows_out:
            w.writerow(row)

    status_counts = Counter(x["status"] for x in test_items)
    source_counts = Counter(x["score_source"] for x in test_items)
    score_hist = {}
    for lo in np.arange(0.0, 1.0, 0.1):
        hi = lo + 0.1
        mask = (st >= lo) & (st < hi) if hi < 1.0 else (st >= lo) & (st <= 1.0)
        n0 = int(((yt == 0) & mask).sum())
        n1 = int(((yt == 1) & mask).sum())
        score_hist[f"[{lo:.1f},{hi:.1f})"] = {
            "gold0": n0, "gold1": n1, "total": n0 + n1
        }

    summary = {
        "task": args.task,
        "mode": args.mode_tag,
        "val_n": len(val_items),
        "test_n": len(test_items),
        "expected_val_n": args.val_len,
        "expected_test_n": args.test_len,
        "test_status_counts": dict(status_counts),
        "test_score_source_counts": dict(source_counts),
        "avg_test_gen_tokens": float(np.mean([x["n_gen_tokens"] for x in test_items])),
        "avg_test_thinking_chars": float(np.mean([x["thinking_chars"] for x in test_items])),
        "test_score_distribution": score_hist,
        "results": rows_out[1:],
    }
    (resdir / "summary_thinking_proba_short.json").write_text(
        json.dumps(summary, indent=2) + "\n"
    )
    print(f"Wrote {csv_path}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
