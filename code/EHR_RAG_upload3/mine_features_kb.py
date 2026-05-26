#!/usr/bin/env python3
"""
Distill task-specific feature knowledge base from training data.

Uses RAW event codes from `history_events` (same vocabulary as CLMBR input).
Each unique code per patient is a binary indicator (group-by-event: 1 if the
code ever appears in the patient's pre-prediction-time history, regardless
of how many times). Time scope follows the dataset's prediction_time, which
the builder already pre-filtered:
  - Readmission30d → events up to discharge_time
  - LongLengthOfStay / ICUTransfer → events up to admission_time + 24h

Two complementary importance signals:
  D. Marginal stats: per-feature PPV, LR+, log-OR on training set
  C. XGBoost + SHAP: per-feature mean(|SHAP|) on val set

Outputs (under <out_dir>):
  marginal_features_train.json   features ranked by |log LR+|
  xgboost_shap_features.json     features ranked by SHAP importance
  feature_meta.json              joint summary
"""

import argparse
import json
from collections import defaultdict
from math import log
from pathlib import Path

import numpy as np
import scipy.sparse as sp
from sklearn.metrics import average_precision_score, roc_auc_score


# ─── Feature extraction: raw event codes (binary, group-by code per patient) ──

def extract_event_codes(history_events) -> set:
    """
    Return the SET of unique event codes for one patient.
    Multiple occurrences of the same code → single binary indicator.
    """
    codes = set()
    for ev in history_events:
        c = ev.get("code")
        if c:
            codes.add(c)
    return codes


def load_code_descriptions(parquet_path: str) -> dict:
    """Load code → description map (best-effort; missing codes return code itself)."""
    try:
        import pyarrow.parquet as pq
        t = pq.read_table(parquet_path)
        codes = t.column("code").to_pylist()
        descs = t.column("description").to_pylist()
        return {c: d for c, d in zip(codes, descs)}
    except Exception as e:
        print(f"[warn] could not load code descriptions from {parquet_path}: {e}",
              flush=True)
        return {}


def code_type(code: str) -> str:
    """Bucket prefix → human-readable type."""
    if "/" not in code:
        return "other"
    prefix = code.split("/", 1)[0]
    return {
        "LOINC": "lab",
        "SNOMED": "diag/proc",
        "RxNorm": "medication",
        "ICD10CM": "diagnosis",
        "ICD10PCS": "procedure",
        "ICD9CM": "diagnosis",
        "ICD9Proc": "procedure",
        "Gender": "demographic",
        "Race": "demographic",
        "Visit": "visit",
    }.get(prefix, prefix.lower())


# ─── Marginal mining (D) ──────────────────────────────────────────────────────

def compute_marginal(train_features, train_y, min_prev, min_log_lr,
                     code_desc=None):
    """
    Returns list of dicts ranked by |log LR+|.
    Each train_features[i] is a set of raw event codes for patient i.
    """
    n = len(train_y)
    n_pos = int(np.sum(train_y))
    n_neg = n - n_pos
    base_rate = n_pos / max(n, 1)

    counts_total = defaultdict(int)
    counts_pos = defaultdict(int)
    for fs, y in zip(train_features, train_y):
        for c in fs:
            counts_total[c] += 1
            if y == 1:
                counts_pos[c] += 1

    code_desc = code_desc or {}
    out = []
    for code, n_X in counts_total.items():
        prev_X = n_X / n
        if prev_X < min_prev:
            continue
        n_X_y1 = counts_pos[code]
        n_X_y0 = n_X - n_X_y1

        p_X_y1 = n_X_y1 / max(n_pos, 1)
        p_X_y0 = n_X_y0 / max(n_neg, 1)
        eps = 1.0 / max(n_neg, 1)
        lr_plus = p_X_y1 / max(p_X_y0, eps)
        log_lr = log(max(lr_plus, 1e-6))

        if abs(log_lr) < min_log_lr:
            continue

        ppv = n_X_y1 / max(n_X, 1)
        rate_no_X = (n_pos - n_X_y1) / max(n - n_X, 1)

        out.append({
            "code": code,
            "code_type": code_type(code),
            "description": code_desc.get(code, code),
            "n_with_X": int(n_X),
            "prevalence": float(prev_X),
            "n_X_y1": int(n_X_y1),
            "ppv": float(ppv),
            "lr_plus": float(lr_plus),
            "log_lr_plus": float(log_lr),
            "rate_with_X": float(ppv),
            "rate_without_X": float(rate_no_X),
        })

    out.sort(key=lambda r: -abs(r["log_lr_plus"]))
    return out, base_rate


# ─── XGBoost + SHAP (C) ───────────────────────────────────────────────────────

def train_xgb_shap(train_features, train_y, val_features, val_y, min_prev,
                   max_features=8000, shap_sample=2000, n_estimators=200,
                   max_depth=6, lr=0.1, seed=42, code_desc=None):
    """SHAP via XGBoost's native pred_contribs (avoids shap-lib version mismatch)."""
    from xgboost import XGBClassifier, DMatrix
    code_desc = code_desc or {}

    n_train = len(train_y)
    n_val = len(val_y)
    feat_count = defaultdict(int)
    for fs in train_features:
        for f in fs:
            feat_count[f] += 1

    keep = [f for f, c in feat_count.items() if c / n_train >= min_prev]
    keep.sort()
    if len(keep) > max_features:
        # keep top-prevalent up to max_features (rare ones get excluded)
        keep = sorted(keep, key=lambda f: -feat_count[f])[:max_features]
        keep.sort()
    feat_to_idx = {f: i for i, f in enumerate(keep)}
    n_feat = len(keep)
    print(f"  [xgb] retained {n_feat} features (prev≥{min_prev})", flush=True)

    def build_sparse(fs_list):
        rows, cols = [], []
        for ri, fs in enumerate(fs_list):
            for f in fs:
                if f in feat_to_idx:
                    rows.append(ri)
                    cols.append(feat_to_idx[f])
        data = np.ones(len(rows), dtype=np.float32)
        return sp.csr_matrix((data, (rows, cols)),
                             shape=(len(fs_list), n_feat))

    Xtr = build_sparse(train_features)
    Xva = build_sparse(val_features)
    ytr = np.asarray(train_y, dtype=np.int32)
    yva = np.asarray(val_y, dtype=np.int32)

    pos = max(int(ytr.sum()), 1)
    neg = max(int((1 - ytr).sum()), 1)
    spw = neg / pos

    print(f"  [xgb] training: ntrain={Xtr.shape[0]}  nval={Xva.shape[0]}  "
          f"pos_rate={ytr.mean():.4f}  scale_pos_weight={spw:.2f}", flush=True)

    clf = XGBClassifier(
        n_estimators=n_estimators, max_depth=max_depth,
        learning_rate=lr, scale_pos_weight=spw,
        n_jobs=4, random_state=seed, eval_metric="auc",
        tree_method="hist",
    )
    # XGBoost accepts CSR, no need for toarray (saves a lot of memory)
    clf.fit(Xtr, ytr, eval_set=[(Xva, yva)], verbose=False)

    val_pred = clf.predict_proba(Xva)[:, 1]
    val_auc = float(roc_auc_score(yva, val_pred))
    val_auprc = float(average_precision_score(yva, val_pred))
    print(f"  [xgb] val AUROC={val_auc:.4f}  AUPRC={val_auprc:.4f}", flush=True)

    # SHAP via XGBoost native pred_contribs (no shap-lib needed; works with xgb 3.x)
    rng = np.random.RandomState(seed)
    n_shap = min(shap_sample, Xva.shape[0])
    idx = rng.choice(Xva.shape[0], n_shap, replace=False)
    dmat = DMatrix(Xva[idx])
    # Returns shape (n_sample, n_feat + 1); last column is bias
    contribs = clf.get_booster().predict(dmat, pred_contribs=True)
    shap_vals = contribs[:, :-1]   # drop bias column
    mean_abs = np.abs(shap_vals).mean(axis=0)
    mean_signed = shap_vals.mean(axis=0)

    print(f"  [xgb] SHAP (pred_contribs) computed on {n_shap} val rows  "
          f"shap_shape={shap_vals.shape}", flush=True)

    out = []
    train_pos_arr = np.zeros(n_feat, dtype=np.int64)
    train_total_arr = np.zeros(n_feat, dtype=np.int64)
    Xtr_csc = Xtr.tocsc()
    for j in range(n_feat):
        col = Xtr_csc[:, j].toarray().ravel().astype(bool)
        train_total_arr[j] = int(col.sum())
        train_pos_arr[j] = int(ytr[col].sum())

    order = np.argsort(-mean_abs)
    for j in order:
        n_X = int(train_total_arr[j])
        n_X_y1 = int(train_pos_arr[j])
        prev = n_X / n_train
        ppv = n_X_y1 / max(n_X, 1)
        code = keep[j]
        out.append({
            "code": code,
            "code_type": code_type(code),
            "description": code_desc.get(code, code),
            "shap_importance":   float(mean_abs[j]),
            "shap_signed_mean":  float(mean_signed[j]),
            "n_with_X": n_X,
            "prevalence": float(prev),
            "ppv": float(ppv),
        })

    return out, val_auc, val_auprc, len(keep)


# ─── Main pipeline ────────────────────────────────────────────────────────────

def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input", required=True,
                   help="dataset_all.jsonl (must contain history_events, labels, metadata.split)")
    p.add_argument("--task", required=True,
                   help="Task name (key into labels dict)")
    p.add_argument("--out-dir", required=True,
                   help="Output directory for feature_importance JSON files")
    p.add_argument("--code-desc-parquet", default=
                   "/path/to/workspace/mimicIV/mimiciv22output/metadata/code_all_forall.parquet",
                   help="Code → description parquet (for human-readable feature names)")
    p.add_argument("--min-prev", type=float, default=0.005,
                   help="Min prevalence threshold for inclusion (0.5%% default)")
    p.add_argument("--min-log-lr", type=float, default=0.3,
                   help="Min |log LR+| for marginal mining (~exp(0.3)=1.35)")
    p.add_argument("--no-xgb", action="store_true",
                   help="Skip XGBoost + SHAP (fast marginal-only mode)")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    # ─── Code → description map for output enrichment ────────────────────────
    print(f"[mine] loading code descriptions: {args.code_desc_parquet}", flush=True)
    code_desc = load_code_descriptions(args.code_desc_parquet)
    print(f"[mine] loaded {len(code_desc)} code → description mappings", flush=True)

    # ─── Pass 1: extract codes from history_events for all train+val rows ───
    print(f"[mine] reading {args.input}", flush=True)
    print(f"[mine] task={args.task}  min_prev={args.min_prev}  min_log_lr={args.min_log_lr}",
          flush=True)

    train_features, val_features = [], []
    train_y, val_y = [], []
    n_skip = 0

    with open(args.input) as f:
        for i, line in enumerate(f):
            if not line.strip():
                continue
            r = json.loads(line)
            split = (r.get("metadata") or {}).get("split")
            if split not in ("train", "val"):
                n_skip += 1
                continue
            events = r.get("history_events", [])
            y = int((r.get("labels") or {}).get(args.task, 0) or 0)
            feats = extract_event_codes(events)
            if split == "train":
                train_features.append(feats)
                train_y.append(y)
            else:
                val_features.append(feats)
                val_y.append(y)
            if (i + 1) % 5000 == 0:
                print(f"  parsed {i+1} rows", flush=True)

    train_y = np.asarray(train_y, dtype=np.int32)
    val_y   = np.asarray(val_y, dtype=np.int32)
    print(f"[mine] train={len(train_features)} (prev={train_y.mean():.4f})  "
          f"val={len(val_features)} (prev={val_y.mean():.4f})  skipped={n_skip}",
          flush=True)

    # ─── Step 1 (D): marginal mining ─────────────────────────────────────────
    print("\n[mine] computing marginal stats ...", flush=True)
    marg, base_rate = compute_marginal(
        train_features, train_y, args.min_prev, args.min_log_lr,
        code_desc=code_desc,
    )
    print(f"[mine] marginal kept {len(marg)} features", flush=True)

    marg_path = out_dir / "marginal_features_train.json"
    with marg_path.open("w") as f:
        json.dump({
            "task": args.task,
            "n_train": int(len(train_features)),
            "base_rate": float(base_rate),
            "min_prev": args.min_prev,
            "min_log_lr": args.min_log_lr,
            "n_features": len(marg),
            "features": marg,
        }, f, indent=2)
    print(f"[mine] wrote {marg_path}", flush=True)

    # ─── Step 2 (C): XGBoost + SHAP ──────────────────────────────────────────
    if not args.no_xgb:
        print("\n[mine] training XGBoost + SHAP ...", flush=True)
        shap_feats, val_auc, val_ap, n_kept = train_xgb_shap(
            train_features, train_y, val_features, val_y,
            min_prev=args.min_prev, code_desc=code_desc,
        )
        shap_path = out_dir / "xgboost_shap_features.json"
        with shap_path.open("w") as f:
            json.dump({
                "task": args.task,
                "n_train": int(len(train_features)),
                "n_val": int(len(val_features)),
                "val_auroc": val_auc,
                "val_auprc": val_ap,
                "n_features_kept": n_kept,
                "min_prev": args.min_prev,
                "features": shap_feats,
            }, f, indent=2)
        print(f"[mine] wrote {shap_path}", flush=True)
    else:
        shap_feats, val_auc, val_ap, n_kept = None, None, None, 0

    # ─── Joint metadata ──────────────────────────────────────────────────────
    meta = {
        "task": args.task,
        "n_train": int(len(train_features)),
        "n_val": int(len(val_features)),
        "base_rate": float(base_rate),
        "marginal_n_features": len(marg),
        "xgb_val_auroc": val_auc,
        "xgb_val_auprc": val_ap,
        "xgb_n_features": n_kept,
    }
    meta_path = out_dir / "feature_meta.json"
    with meta_path.open("w") as f:
        json.dump(meta, f, indent=2)
    print(f"[mine] done. meta: {meta}", flush=True)


if __name__ == "__main__":
    main()
