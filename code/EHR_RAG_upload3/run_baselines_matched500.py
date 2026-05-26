#!/usr/bin/env python3
"""
Re-run the supervised CLMBR baselines on the 3 EHRSHOT tasks and report
metrics on BOTH the full test set AND the first-500 test subset that the
Claude Sonnet (proba_long) pilot was evaluated on.

For each task:
  1. Load dataset_all.jsonl, split into train/val/test by metadata.split.
  2. Train CLMBR+LR (direct), CLMBR+LR (with similar-vote feature),
     CLMBR vote, majority class.
  3. Predict on test split, keep per-row (patient_id, encounter_id, prob).
  4. Load Claude's prompts file → get the 500 (patient_id, encounter_id)
     pairs that Claude saw.
  5. Subset the baseline predictions to those 500 (preserving Claude's order)
     and compute AUROC / AUPRC / F1.
  6. Append rows to a unified comparison CSV with both n_test variants.

Usage (sbatch):
    python run_baselines_matched500.py \
        --root /path/to/project/results_all/s1_ehrshot/batch_0_19 \
        --tasks LongLengthOfStay Readmission30d ICUTransfer \
        --claude-subdir outcome_claude_sonnet_proba_long_test500 \
        --out /path/to/project/results_all/s1_ehrshot/batch_0_19/comparison_matched500.csv
"""

import argparse
import csv
import json
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score


def load_dataset(path: Path):
    """Load dataset_all.jsonl, return train/val/test arrays + metadata."""
    train, val, test = [], [], []
    with path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            split = (r.get("metadata") or {}).get("split", "unknown")
            if split == "train":
                train.append(r)
            elif split == "val":
                val.append(r)
            elif split == "test":
                test.append(r)
    return train, val, test


def infer_task(rows):
    keys = list((rows[0].get("labels") or {}).keys())
    assert len(keys) == 1, keys
    return keys[0]


def label(r, task):
    return int((r.get("labels") or {}).get(task, 0) or 0)


def get_id(r):
    m = r.get("metadata") or {}
    return (m.get("patient_id"), m.get("encounter_id") or m.get("visit_id"))


def metrics(y, s, thr=0.5):
    """Return (auc, ap, f1, sens/recall, spec, prec/ppv, npv) at threshold."""
    if len(np.unique(y)) < 2:
        return (None,) * 7
    auc = float(roc_auc_score(y, s))
    ap = float(average_precision_score(y, s))
    pred = (s >= thr).astype(int)
    f1 = float(f1_score(y, pred, zero_division=0))
    tp = int(((pred == 1) & (y == 1)).sum())
    fp = int(((pred == 1) & (y == 0)).sum())
    tn = int(((pred == 0) & (y == 0)).sum())
    fn = int(((pred == 0) & (y == 1)).sum())
    sens = tp / max(tp + fn, 1)   # recall
    spec = tn / max(tn + fp, 1)
    prec = tp / max(tp + fp, 1)   # ppv
    npv  = tn / max(tn + fn, 1)
    return auc, ap, f1, sens, spec, prec, npv


def cosine_normalize(X):
    n = np.linalg.norm(X, axis=1, keepdims=True)
    return X / np.maximum(n, 1e-8)


def clmbr_vote_predict(Xtrn, ytr, Xqn, top_k=5):
    """Cosine-similarity weighted top-k vote (similarity in [-1,1] clipped at 0)."""
    out = np.zeros(len(Xqn))
    k = min(top_k, len(ytr))
    for i in range(len(Xqn)):
        sims = Xtrn @ Xqn[i]
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        w = np.maximum(sims[idx], 0.0)
        out[i] = float(np.mean(ytr[idx])) if w.sum() == 0 else float(
            (w * ytr[idx]).sum() / w.sum()
        )
    return out


def run_task(task: str, root: Path, claude_subdir: str):
    print(f"\n{'='*60}\nTask: {task}\n{'='*60}", flush=True)
    ds_path = root / task / "dataset_all.jsonl"
    print(f"Loading {ds_path} ({ds_path.stat().st_size/1e6:.1f} MB)...", flush=True)
    train, val, test = load_dataset(ds_path)
    print(f"  train={len(train)}  val={len(val)}  test={len(test)}", flush=True)

    inferred_task = infer_task(train + test)
    assert inferred_task == task, (inferred_task, task)

    # Build arrays
    Xtr = np.asarray([r["history_clmbr_embedding"] for r in train], dtype=np.float32)
    Xte = np.asarray([r["history_clmbr_embedding"] for r in test], dtype=np.float32)
    ytr = np.array([label(r, task) for r in train])
    yte = np.array([label(r, task) for r in test])
    test_ids = [get_id(r) for r in test]

    print(f"  Xtr={Xtr.shape}  Xte={Xte.shape}", flush=True)
    print(f"  ytr prevalence={ytr.mean():.4f}  yte prevalence={yte.mean():.4f}",
          flush=True)

    # Free per-row dicts (keep only arrays + IDs)
    del train, val, test

    results = {}  # arm -> per-row test predictions (np.array, aligned with test_ids)

    # ── 1. CLMBR + LR (direct) ──────────────────────────────────────────────
    print("Training CLMBR+LR (direct)...", flush=True)
    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(Xtr, ytr)
    results["clmbr_direct"] = clf.predict_proba(Xte)[:, 1]

    # ── 2. CLMBR + LR (with similar-vote feature) ───────────────────────────
    print("Training CLMBR+LR (direct_similar)...", flush=True)
    Xtrn = cosine_normalize(Xtr)
    Xten = cosine_normalize(Xte)
    trp = clmbr_vote_predict(Xtrn, ytr, Xtrn, top_k=5)
    tep = clmbr_vote_predict(Xtrn, ytr, Xten, top_k=5)
    clf2 = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf2.fit(np.concatenate([Xtr, trp[:, None]], axis=1), ytr)
    results["clmbr_direct_similar"] = clf2.predict_proba(
        np.concatenate([Xte, tep[:, None]], axis=1)
    )[:, 1]

    # ── 3. CLMBR vote (k=5, weighted by cosine sim) ─────────────────────────
    print("Computing CLMBR vote...", flush=True)
    results["clmbr_vote"] = tep  # already computed above

    # ── 4. Majority-class (always predict positive prevalence) ──────────────
    results["majority_prevalence"] = np.full(len(yte), float(ytr.mean()))

    # ── Load Claude's 500-row subset (patient_id, encounter_id) ─────────────
    prompts_f = (root / task / claude_subdir / "prompts" /
                 "prompts_val0_0_test0_500.jsonl")
    raw_f = (root / task / claude_subdir / "raw" / "raw_val0_0_test0_500.jsonl")
    if not prompts_f.exists():
        print(f"  WARNING: no Claude prompts at {prompts_f}; skipping match.")
        claude_ids, claude_probs, claude_gold = [], [], []
    else:
        claude_rows = [json.loads(l) for l in prompts_f.open()]
        claude_ids = [(r["patient_id"], r["encounter_id"]) for r in claude_rows]
        claude_gold = np.array([r["gold"] for r in claude_rows])
        # Load Claude's predictions
        if raw_f.exists():
            raw_rows = [json.loads(l) for l in raw_f.open()]
            # build lookup by index → raw row
            raw_by_idx = {r["index"]: r for r in raw_rows}
            claude_probs = np.array([
                (raw_by_idx[i]["parsed"]["probability"]
                 if raw_by_idx.get(i) and raw_by_idx[i].get("parsed") else 0.5)
                for i in range(len(claude_ids))
            ])
        else:
            claude_probs = None

    # ── Build test-id → row-index map for fast lookup ───────────────────────
    test_id_to_idx = {tid: i for i, tid in enumerate(test_ids)}

    # ── Compute metrics on FULL test set + matched 500 subset ───────────────
    out_rows = []

    def add_row(arm, scores_full, gold_full, scores_500, gold_500, n_full, n_500):
        full = metrics(gold_full, scores_full)
        m500 = metrics(gold_500, scores_500)
        out_rows.append({
            "task": task,
            "arm": arm,
            "auroc_full": full[0], "auprc_full": full[1], "f1_full": full[2],
            "sens_full": full[3], "spec_full": full[4],
            "prec_full": full[5], "npv_full":  full[6],
            "n_full": n_full,
            "auroc_500": m500[0], "auprc_500": m500[1], "f1_500": m500[2],
            "sens_500": m500[3], "spec_500": m500[4],
            "prec_500": m500[5], "npv_500":  m500[6],
            "n_500": n_500,
        })

    # Build matched-500 indices into the test array
    matched_idx = []
    matched_gold = []
    matched_count = 0
    for cid, cgold in zip(claude_ids, claude_gold):
        if cid in test_id_to_idx:
            matched_idx.append(test_id_to_idx[cid])
            matched_gold.append(cgold)
            matched_count += 1
    matched_idx = np.array(matched_idx, dtype=int)
    matched_gold = np.array(matched_gold)
    print(f"  Matched {matched_count}/{len(claude_ids)} Claude rows in test set",
          flush=True)
    # Sanity: gold from prompts file should match labels from dataset
    if matched_count > 0:
        ds_gold_at_match = yte[matched_idx]
        gold_disagree = (ds_gold_at_match != matched_gold).sum()
        print(f"  gold-label disagreements: {gold_disagree}", flush=True)

    for arm, preds in results.items():
        sub_preds = preds[matched_idx] if matched_count > 0 else np.array([])
        sub_gold = matched_gold if matched_count > 0 else np.array([])
        add_row(arm, preds, yte, sub_preds, sub_gold, len(yte), matched_count)

    # ── Save per-row predictions to npz for downstream analysis ────────────
    npz_path = root / task / "matched500_predictions.npz"
    save_dict = {
        "test_patient_ids": np.array([t[0] for t in test_ids], dtype=object),
        "test_encounter_ids": np.array([t[1] for t in test_ids], dtype=object),
        "y_test": yte,
        "matched_idx": matched_idx,
        "matched_gold": matched_gold,
    }
    for arm, preds in results.items():
        save_dict[f"pred_{arm}"] = preds
    if claude_probs is not None:
        save_dict["claude_probs"] = claude_probs
        save_dict["claude_gold"] = claude_gold
    np.savez(npz_path, **save_dict)
    print(f"  saved per-row preds → {npz_path}", flush=True)

    # ── Add Claude's own metrics to the comparison ──────────────────────────
    if claude_probs is not None and len(claude_ids) > 0:
        c = metrics(claude_gold, claude_probs)
        out_rows.append({
            "task": task,
            "arm": "claude_sonnet_proba_long",
            "auroc_full": None, "auprc_full": None, "f1_full": None,
            "sens_full": None, "spec_full": None,
            "prec_full": None, "npv_full": None,
            "n_full": 0,
            "auroc_500": c[0], "auprc_500": c[1], "f1_500": c[2],
            "sens_500": c[3], "spec_500": c[4],
            "prec_500": c[5], "npv_500": c[6],
            "n_500": len(claude_ids),
        })

    # Free memory before next task
    del Xtr, Xte, Xtrn, Xten, results
    return out_rows


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", required=True, type=Path)
    parser.add_argument("--tasks", nargs="+", required=True)
    parser.add_argument("--claude-subdir", required=True)
    parser.add_argument("--out", required=True, type=Path)
    args = parser.parse_args()

    all_rows = []
    for task in args.tasks:
        all_rows.extend(run_task(task, args.root, args.claude_subdir))

    # Write CSV
    args.out.parent.mkdir(parents=True, exist_ok=True)
    cols = ["task", "arm",
            "auroc_full", "auprc_full", "f1_full",
            "sens_full", "spec_full", "prec_full", "npv_full", "n_full",
            "auroc_500", "auprc_500", "f1_500",
            "sens_500", "spec_500", "prec_500", "npv_500", "n_500"]
    with args.out.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        for r in all_rows:
            w.writerow(r)
    print(f"\nWrote {args.out}", flush=True)

    # Pretty print
    print("\n" + "="*120)
    print(f"{'task':<18s}{'arm':<26s}{'AUROC_500':>10s}{'sens_500':>10s}{'spec_500':>10s}{'prec_500':>10s}{'F1_500':>9s}{'n_500':>7s}")
    print("-"*120)
    for r in all_rows:
        def f(v): return f"{v:.3f}" if v is not None else "—"
        print(f"{r['task']:<18s}{r['arm']:<26s}{f(r['auroc_500']):>10s}{f(r['sens_500']):>10s}{f(r['spec_500']):>10s}{f(r['prec_500']):>10s}{f(r['f1_500']):>9s}{r['n_500']:>7d}")


if __name__ == "__main__":
    main()
