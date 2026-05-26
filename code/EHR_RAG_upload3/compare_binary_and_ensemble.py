#!/usr/bin/env python3
"""
On the SAME 100-patient sample per task, compute:

  (A) Binary metrics (KARE-style) for CLMBR+LR and the 5 Opus arms
      → Accuracy, Macro-F1, Sensitivity, Specificity at thr=0.5

  (B) Logit-ensemble with CLMBR+LR for each Opus arm
      → AUROC of (mean of logits) ensemble
      Test if LLM adds info on top of supervised CLMBR
"""

import json
from pathlib import Path

import numpy as np
from sklearn.metrics import (
    accuracy_score, f1_score, roc_auc_score, average_precision_score,
    confusion_matrix, brier_score_loss
)

ROOT = Path("/path/to/project/results_all/s1_ehrshot/batch_0_19")
MANIFEST_DIR = ROOT / "_examples" / "opus_4arm_test100_manifests"

OPUS_ARMS = [
    ("baseline",    "Opus baseline"),
    ("A_taskcond",  "Opus + A_taskcond"),
    ("B_outbal",    "Opus + B_outbal (det)"),
    ("B_llmrerank", "Opus + B' LLM rerank"),
    ("C_kbfilter",  "Opus + C_kbfilter"),
]


def binary_metrics(y, p, thr=0.5):
    p = np.clip(p, 0.0, 1.0)
    pred = (p >= thr).astype(int)
    tn, fp, fn, tp = confusion_matrix(y, pred, labels=[0, 1]).ravel()
    acc = (tp + tn) / max(tp + tn + fp + fn, 1)
    sens = tp / max(tp + fn, 1)
    spec = tn / max(tn + fp, 1)
    macro_f1 = f1_score(y, pred, average="macro", zero_division=0)
    return acc, macro_f1, sens, spec, tp, fp, tn, fn


def safe_logit(p, eps=1e-6):
    p = np.clip(p, eps, 1 - eps)
    return np.log(p / (1 - p))


def logit_ensemble(p1, p2, w=0.5):
    """Average logits with weight w on first prob."""
    l_ens = w * safe_logit(p1) + (1 - w) * safe_logit(p2)
    return 1.0 / (1.0 + np.exp(-l_ens))


def load_arm_predictions(task):
    """Return dict arm_name → (y, p) for: CLMBR (clmbr_direct) + 5 Opus arms.
    All aligned to the 100-patient manifest order."""
    # Load CLMBR predictions and matched500 metadata
    npz = np.load(ROOT / task / "matched500_predictions.npz", allow_pickle=True)
    test_pids = npz["test_patient_ids"]
    test_eids = npz["test_encounter_ids"]
    y_full = npz["y_test"]
    clmbr_full = npz["pred_clmbr_direct"]
    pid2row = {(int(p), int(e)): i for i, (p, e) in enumerate(zip(test_pids, test_eids))}

    # Manifest
    manifest = json.load((MANIFEST_DIR / f"sample_manifest_{task}.json").open())
    pids = manifest["patient_ids"]
    eids = manifest["encounter_ids"]
    matched = [pid2row[(int(p), int(e))] for p, e in zip(pids, eids)
               if (int(p), int(e)) in pid2row]
    matched = np.array(matched)
    y_align = y_full[matched]

    out = {"CLMBR+LR": (y_align, np.clip(clmbr_full[matched], 0, 1))}

    # Opus arms
    for arm_id, arm_label in OPUS_ARMS:
        raw = ROOT / task / f"outcome_claude_opus_{arm_id}_test100" / "raw" / "raw_test100.jsonl"
        if not raw.exists():
            continue
        d = [json.loads(l) for l in raw.open()]
        # Build (pid, eid) → row index for the raw rows
        raw_by_id = {(int(r["patient_id"]), int(r["encounter_id"])): r for r in d}
        y_o = []
        p_o = []
        for pid, eid in zip(pids, eids):
            r = raw_by_id.get((int(pid), int(eid)))
            if r is None:
                continue
            y_o.append(r["gold"])
            p_o.append(r["parsed"]["probability"] if r["parsed"] else 0.5)
        out[arm_label] = (np.array(y_o), np.clip(np.array(p_o), 0, 1))
    return out


def main():
    for task in ["Readmission30d", "LongLengthOfStay", "ICUTransfer"]:
        preds = load_arm_predictions(task)
        # Sanity: ensure same y across all arms
        ys = [v[0] for v in preds.values()]
        assert all(np.array_equal(ys[0], y) for y in ys), f"y mismatch in {task}"
        y = ys[0]
        n = len(y)
        prev = y.mean()

        print(f"\n{'='*112}")
        print(f"  {task}  (n_aligned={n}, prev={prev:.3f})")
        print(f"{'='*112}")

        # === (A) Binary metrics at thr=0.5 ===
        print(f"\n  [A] Binary metrics @ thr=0.5 (KARE-style)")
        print(f"  {'Arm':<28s}{'AUROC':>8s}{'Acc':>8s}{'MacroF1':>9s}{'Sens':>8s}{'Spec':>8s}{'TP':>4s}{'FP':>4s}{'TN':>4s}{'FN':>4s}{'pred@.5':>9s}")
        print(f"  {'-'*108}")
        for arm_label, (_, p) in preds.items():
            auc = roc_auc_score(y, p) if len(np.unique(y)) > 1 else None
            acc, mf1, sens, spec, tp, fp, tn, fn = binary_metrics(y, p)
            n_pred_pos = int((p >= 0.5).sum())
            auc_str = f"{auc:.3f}" if auc is not None else "—"
            print(f"  {arm_label:<28s}{auc_str:>8s}{acc:>8.3f}{mf1:>9.3f}{sens:>8.3f}{spec:>8.3f}"
                  f"{tp:>4d}{fp:>4d}{tn:>4d}{fn:>4d}{n_pred_pos:>9d}")

        # === (B) Logit ensemble with CLMBR+LR ===
        print(f"\n  [B] Logit-ensemble (each LLM arm + CLMBR+LR) — does LLM add info?")
        print(f"  {'LLM arm':<28s}{'LLM AUROC':>11s}{'CLMBR AUROC':>13s}{'Ens(0.5/0.5)':>14s}{'Ens best w':>11s}{'best w':>8s}")
        print(f"  {'-'*98}")
        p_clmbr = preds["CLMBR+LR"][1]
        clmbr_auc = roc_auc_score(y, p_clmbr) if len(np.unique(y)) > 1 else None
        for arm_label, (_, p_llm) in preds.items():
            if arm_label == "CLMBR+LR":
                continue
            llm_auc = roc_auc_score(y, p_llm) if len(np.unique(y)) > 1 else None
            # 50/50 ensemble
            p_50 = logit_ensemble(p_clmbr, p_llm, w=0.5)
            ens_50_auc = roc_auc_score(y, p_50) if len(np.unique(y)) > 1 else None
            # Sweep w
            best_auc = -1
            best_w = None
            for w in np.arange(0.0, 1.01, 0.05):
                p_w = logit_ensemble(p_clmbr, p_llm, w=w)
                a = roc_auc_score(y, p_w) if len(np.unique(y)) > 1 else 0
                if a > best_auc:
                    best_auc = a
                    best_w = w
            print(f"  {arm_label:<28s}{llm_auc:>11.3f}{clmbr_auc:>13.3f}{ens_50_auc:>14.3f}{best_auc:>11.3f}{best_w:>8.2f}")

        # === (C) Binary metrics for best logit ensemble per arm ===
        print(f"\n  [C] Binary metrics for best-w ensemble (CLMBR + LLM arm)")
        print(f"  {'LLM arm':<28s}{'best w':>8s}{'Ens AUROC':>11s}{'Ens Acc':>10s}{'Ens MacroF1':>13s}{'Ens Sens':>10s}{'Ens Spec':>10s}")
        print(f"  {'-'*98}")
        for arm_label, (_, p_llm) in preds.items():
            if arm_label == "CLMBR+LR":
                continue
            # find best w again
            best_auc = -1
            best_w = None
            best_p = None
            for w in np.arange(0.0, 1.01, 0.05):
                p_w = logit_ensemble(p_clmbr, p_llm, w=w)
                a = roc_auc_score(y, p_w) if len(np.unique(y)) > 1 else 0
                if a > best_auc:
                    best_auc = a
                    best_w = w
                    best_p = p_w
            acc, mf1, sens, spec, _, _, _, _ = binary_metrics(y, best_p)
            print(f"  {arm_label:<28s}{best_w:>8.2f}{best_auc:>11.3f}{acc:>10.3f}{mf1:>13.3f}{sens:>10.3f}{spec:>10.3f}")


if __name__ == "__main__":
    main()
