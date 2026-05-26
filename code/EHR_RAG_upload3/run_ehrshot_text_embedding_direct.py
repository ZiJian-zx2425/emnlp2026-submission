#!/usr/bin/env python3
from __future__ import annotations
import argparse, csv, json, random
from pathlib import Path
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score, f1_score
from sentence_transformers import SentenceTransformer


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--input-jsonl", type=Path, required=True)
    p.add_argument("--run-root", type=Path, required=True)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--top-k", type=int, default=5)
    return p.parse_args()


def meta(r):
    return r.get("metadata") or {}


def infer_task(rows):
    keys = list((rows[0].get("labels") or {}).keys())
    assert len(keys) == 1, keys
    return keys[0]


def label(r, task):
    return int((r.get("labels") or {}).get(task, 0) or 0)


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
    pred = (s >= thr).astype(int)
    return (
        float(roc_auc_score(y, s)) if len(np.unique(y)) > 1 else None,
        float(average_precision_score(y, s)) if len(np.unique(y)) > 1 else None,
        float(f1_score(y, pred, zero_division=0)),
    )


def main():
    args = parse_args()
    random.seed(args.seed)
    np.random.seed(args.seed)
    args.run_root.mkdir(parents=True, exist_ok=True)
    rows = [json.loads(line) for line in args.input_jsonl.open() if line.strip()]
    task = infer_task(rows)
    train = [r for r in rows if meta(r).get("split") == "train"]
    val = [r for r in rows if meta(r).get("split") == "val"]
    test = [r for r in rows if meta(r).get("split") == "test"]
    st = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")
    Xtr = st.encode(
        [str(r.get("history_document", "")) for r in train],
        show_progress_bar=True,
        batch_size=256,
    ).astype(np.float32)
    Xva = st.encode(
        [str(r.get("history_document", "")) for r in val],
        show_progress_bar=True,
        batch_size=256,
    ).astype(np.float32)
    Xte = st.encode(
        [str(r.get("history_document", "")) for r in test],
        show_progress_bar=True,
        batch_size=256,
    ).astype(np.float32)
    ytr = np.array([label(r, task) for r in train])
    yva = np.array([label(r, task) for r in val])
    yte = np.array([label(r, task) for r in test])
    out = []
    # direct
    clf = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=args.seed
    )
    clf.fit(Xtr, ytr)
    vs = clf.predict_proba(Xva)[:, 1]
    ts = clf.predict_proba(Xte)[:, 1]
    thr = select_threshold(yva, vs)
    auc, ap, f1 = metrics(yte, ts, thr)
    out.append([task, "text_direct_lr", auc, ap, f1])
    # direct similar
    Xtrn = Xtr / np.maximum(np.linalg.norm(Xtr, axis=1, keepdims=True), 1e-8)
    Xvan = Xva / np.maximum(np.linalg.norm(Xva, axis=1, keepdims=True), 1e-8)
    Xten = Xte / np.maximum(np.linalg.norm(Xte, axis=1, keepdims=True), 1e-8)

    def vote(train_emb, qe):
        sims = train_emb @ qe
        idx = np.argpartition(-sims, min(args.top_k, len(ytr)) - 1)[
            : min(args.top_k, len(ytr))
        ]
        idx = idx[np.argsort(-sims[idx])]
        w = np.maximum(sims[idx], 0.0)
        return (
            float(np.mean(ytr[idx]))
            if w.sum() == 0
            else float((w * ytr[idx]).sum() / w.sum())
        )

    trp = np.array([vote(Xtrn, Xtrn[i]) for i in range(len(Xtrn))])
    vap = np.array([vote(Xtrn, Xvan[i]) for i in range(len(Xvan))])
    tep = np.array([vote(Xtrn, Xten[i]) for i in range(len(Xten))])
    clf = LogisticRegression(
        max_iter=1000, class_weight="balanced", random_state=args.seed
    )
    clf.fit(np.concatenate([Xtr, trp[:, None]], axis=1), ytr)
    vs = clf.predict_proba(np.concatenate([Xva, vap[:, None]], axis=1))[:, 1]
    ts = clf.predict_proba(np.concatenate([Xte, tep[:, None]], axis=1))[:, 1]
    thr = select_threshold(yva, vs)
    auc, ap, f1 = metrics(yte, ts, thr)
    out.append([task, "text_direct_similar_lr", auc, ap, f1])
    out_csv = args.run_root / "comparison_outcome_text_embedding_direct.csv"
    with out_csv.open("w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["task", "arm", "auroc", "auprc", "f1"])
        w.writerows(out)
    print(out_csv)


if __name__ == "__main__":
    main()
