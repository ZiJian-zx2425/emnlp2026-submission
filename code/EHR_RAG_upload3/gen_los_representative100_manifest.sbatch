#!/bin/bash
#SBATCH --job-name=gen_los_rep100
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=01:30:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PY=/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python

${PY} <<'PYEOF'
import json
import random
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, roc_auc_score, brier_score_loss

TASK = "LongLengthOfStay"
SEED = 20260516
N = 100
N_CANDIDATES = 5000
ROOT = Path("/path/to/project/results_all/s1_ehrshot/batch_0_19")
DATA = ROOT / TASK / "dataset_all.jsonl"
MAN_ROOT = ROOT / "_examples" / "opus_4arm_test100_manifests"
TAG = "repLR100"
OUT = MAN_ROOT / f"sample_manifest_{TASK}_{TAG}.json"
CHUNK_DIR = MAN_ROOT / "chunks"
METRICS = MAN_ROOT / f"sample_manifest_{TASK}_{TAG}_selection_metrics.json"

print(f"[load] {DATA}", flush=True)
train_rows = []
test_rows = []
with DATA.open() as f:
    for line in f:
        if not line.strip():
            continue
        r = json.loads(line)
        split = (r.get("metadata") or {}).get("split")
        emb = r.get("history_clmbr_embedding")
        if emb is None or len(emb) != 768:
            continue
        if split == "train":
            train_rows.append(r)
        elif split == "test":
            test_rows.append(r)

print(f"[data] train={len(train_rows)} test={len(test_rows)}", flush=True)
Xtr = np.asarray([r["history_clmbr_embedding"] for r in train_rows], dtype=np.float32)
ytr = np.asarray([int(r["labels"][TASK]) for r in train_rows], dtype=np.int32)
Xte = np.asarray([r["history_clmbr_embedding"] for r in test_rows], dtype=np.float32)
yte = np.asarray([int(r["labels"][TASK]) for r in test_rows], dtype=np.int32)

print("[fit] CLMBR+LR", flush=True)
clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
clf.fit(Xtr, ytr)
ste = clf.predict_proba(Xte)[:, 1]
full = {
    "auroc": float(roc_auc_score(yte, ste)),
    "auprc": float(average_precision_score(yte, ste)),
    "f1": float(f1_score(yte, (ste >= 0.5).astype(int), zero_division=0)),
    "brier": float(brier_score_loss(yte, ste)),
    "prevalence": float(yte.mean()),
    "n_test": int(len(yte)),
    "n_pos_test": int(yte.sum()),
}
print(f"[full] {full}", flush=True)

target_pos = int(round(full["prevalence"] * N))
pos_idx = np.flatnonzero(yte == 1)
neg_idx = np.flatnonzero(yte == 0)
rng = random.Random(SEED)

best = None
best_payload = None
for c in range(N_CANDIDATES):
    pos_pick = rng.sample(list(pos_idx), target_pos)
    neg_pick = rng.sample(list(neg_idx), N - target_pos)
    idx = pos_pick + neg_pick
    rng.shuffle(idx)
    idx = np.asarray(idx, dtype=np.int64)
    yy = yte[idx]
    ss = ste[idx]
    auc = float(roc_auc_score(yy, ss))
    ap = float(average_precision_score(yy, ss))
    f1 = float(f1_score(yy, (ss >= 0.5).astype(int), zero_division=0))
    brier = float(brier_score_loss(yy, ss))
    # Prefer matching AUROC/AUPRC/prevalence. Brier is secondary.
    loss = (
        abs(auc - full["auroc"]) / 0.05
        + abs(ap - full["auprc"]) / 0.05
        + abs(float(yy.mean()) - full["prevalence"]) / 0.02
        + abs(brier - full["brier"]) / 0.05
    )
    if best is None or loss < best:
        best = loss
        best_payload = {
            "idx": idx.tolist(),
            "auroc": auc,
            "auprc": ap,
            "f1": f1,
            "brier": brier,
            "prevalence": float(yy.mean()),
            "n_pos": int(yy.sum()),
            "candidate_id": c,
            "objective": float(loss),
        }

idx = best_payload.pop("idx")
pids = [int(test_rows[i]["metadata"]["patient_id"]) for i in idx]
eids = [int(test_rows[i]["metadata"]["encounter_id"]) for i in idx]
golds = [int(yte[i]) for i in idx]

manifest = {
    "task": TASK,
    "seed": SEED,
    "sample_tag": TAG,
    "selection": "representative_100_by_clmbr_lr_metrics",
    "n_target": N,
    "n_total_test": int(len(yte)),
    "test_prevalence": full["prevalence"],
    "n_pos_in_sample": int(sum(golds)),
    "n_neg_in_sample": int(N - sum(golds)),
    "sample_prevalence": float(sum(golds) / N),
    "patient_ids": pids,
    "encounter_ids": eids,
    "gold_labels": golds,
}
OUT.write_text(json.dumps(manifest, indent=2) + "\n")
print(f"[write] {OUT}", flush=True)

metrics = {
    "full_clmbr_lr": full,
    "selected_sample_clmbr_lr": best_payload,
    "n_candidates": N_CANDIDATES,
}
METRICS.write_text(json.dumps(metrics, indent=2) + "\n")
print(f"[write] {METRICS}", flush=True)

CHUNK_DIR.mkdir(parents=True, exist_ok=True)
for s in range(0, N, 10):
    e = min(s + 10, N)
    sub = dict(manifest)
    sub["patient_ids"] = pids[s:e]
    sub["encounter_ids"] = eids[s:e]
    sub["gold_labels"] = golds[s:e]
    sub["n_target"] = e - s
    sub["chunk_start"] = s
    sub["chunk_end"] = e
    sub["n_pos_in_sample"] = int(sum(golds[s:e]))
    sub["n_neg_in_sample"] = int((e - s) - sum(golds[s:e]))
    sub["sample_prevalence"] = float(sum(golds[s:e]) / (e - s))
    out = CHUNK_DIR / f"sample_manifest_{TASK}_{TAG}_chunk_{s:03d}_{e-1:03d}.json"
    out.write_text(json.dumps(sub, indent=2) + "\n")
    print(f"[chunk] {out.name} pos={sub['n_pos_in_sample']} neg={sub['n_neg_in_sample']}", flush=True)

print("[done]", flush=True)
PYEOF
