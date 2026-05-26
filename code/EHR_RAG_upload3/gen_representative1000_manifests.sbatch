#!/bin/bash
#SBATCH --job-name=gen_rep1000
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=96gb
#SBATCH --time=04:00:00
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
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score

ROOT = Path("/path/to/project/results_all/s1_ehrshot/batch_0_19")
MAN_ROOT = ROOT / "_examples" / "opus_4arm_test100_manifests"
CHUNK_DIR = MAN_ROOT / "chunks"
TAG = "repLR1000"
N = 1000
CHUNK_SIZE = 100
SEED = 20260516
N_CANDIDATES = 2000
TASKS = ["Readmission30d", "ICUTransfer", "LongLengthOfStay", "MortalityNextAdmission"]

CHUNK_DIR.mkdir(parents=True, exist_ok=True)

def metrics(y, s):
    return {
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "f1": float(f1_score(y, (s >= 0.5).astype(int), zero_division=0)),
        "brier": float(brier_score_loss(y, s)),
        "prevalence": float(np.mean(y)),
        "n": int(len(y)),
        "n_pos": int(np.sum(y)),
    }

def load_task(task):
    data = ROOT / task / "dataset_all.jsonl"
    train, test = [], []
    print(f"[{task}] loading {data}", flush=True)
    with data.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            split = (r.get("metadata") or {}).get("split")
            emb = r.get("history_clmbr_embedding")
            if emb is None or len(emb) != 768:
                continue
            if split == "train":
                train.append(r)
            elif split == "test":
                test.append(r)
    return train, test

def select_indices(task, y, scores, full_m, rng):
    pos_idx = np.flatnonzero(y == 1).tolist()
    neg_idx = np.flatnonzero(y == 0).tolist()
    if task == "MortalityNextAdmission":
        # Natural mortality prevalence is too low for a useful 1000-sample analysis.
        # Use all available positives and fill to 1000 with negatives. This is the
        # maximum positive count possible in the current test split.
        n_pos = min(len(pos_idx), 200)
        n_pos = min(n_pos, N)
    else:
        n_pos = int(round(full_m["prevalence"] * N))
    n_neg = N - n_pos
    if n_pos > len(pos_idx) or n_neg > len(neg_idx):
        raise RuntimeError(f"{task}: insufficient labels for n_pos={n_pos}, n_neg={n_neg}")

    best_loss = None
    best = None
    for c in range(N_CANDIDATES):
        pos_pick = rng.sample(pos_idx, n_pos)
        neg_pick = rng.sample(neg_idx, n_neg)
        idx = pos_pick + neg_pick
        rng.shuffle(idx)
        idx = np.asarray(idx, dtype=np.int64)
        yy = y[idx]
        ss = scores[idx]
        m = metrics(yy, ss)
        # AUROC is prevalence-independent; AUPRC/Brier matter for natural-prevalence
        # samples. Mortality is stratified, so emphasize AUROC and selected prevalence.
        if task == "MortalityNextAdmission":
            loss = abs(m["auroc"] - full_m["auroc"]) / 0.05
        else:
            loss = (
                abs(m["auroc"] - full_m["auroc"]) / 0.03
                + abs(m["auprc"] - full_m["auprc"]) / 0.03
                + abs(m["brier"] - full_m["brier"]) / 0.03
                + abs(m["prevalence"] - full_m["prevalence"]) / 0.01
            )
        if best_loss is None or loss < best_loss:
            best_loss = float(loss)
            best = (idx.tolist(), m, c)
    return best[0], best[1], best[2], best_loss

summary = {}
for task_i, task in enumerate(TASKS):
    rng = random.Random(SEED + task_i * 1009)
    train, test = load_task(task)
    print(f"[{task}] train={len(train)} test={len(test)}", flush=True)
    Xtr = np.asarray([r["history_clmbr_embedding"] for r in train], dtype=np.float32)
    ytr = np.asarray([int(r["labels"][task]) for r in train], dtype=np.int32)
    Xte = np.asarray([r["history_clmbr_embedding"] for r in test], dtype=np.float32)
    yte = np.asarray([int(r["labels"][task]) for r in test], dtype=np.int32)

    clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
    clf.fit(Xtr, ytr)
    ste = clf.predict_proba(Xte)[:, 1]
    full_m = metrics(yte, ste)
    print(f"[{task}] full {full_m}", flush=True)

    idx, sample_m, candidate_id, objective = select_indices(task, yte, ste, full_m, rng)
    print(f"[{task}] selected candidate={candidate_id} objective={objective:.4f} {sample_m}", flush=True)

    pids = [int(test[i]["metadata"]["patient_id"]) for i in idx]
    eids = [int(test[i]["metadata"]["encounter_id"]) for i in idx]
    golds = [int(yte[i]) for i in idx]

    sample_type = "stratified_all_positives_plus_negatives" if task == "MortalityNextAdmission" else "representative_random_natural_prevalence"
    manifest = {
        "task": task,
        "seed": SEED,
        "sample_tag": TAG,
        "selection": sample_type,
        "n_target": N,
        "n_total_test": int(len(yte)),
        "test_prevalence": full_m["prevalence"],
        "n_pos_in_sample": int(sum(golds)),
        "n_neg_in_sample": int(N - sum(golds)),
        "sample_prevalence": float(sum(golds) / N),
        "patient_ids": pids,
        "encounter_ids": eids,
        "gold_labels": golds,
    }
    out_manifest = MAN_ROOT / f"sample_manifest_{task}_{TAG}.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")

    for s in range(0, N, CHUNK_SIZE):
        e = min(s + CHUNK_SIZE, N)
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
        out_chunk = CHUNK_DIR / f"sample_manifest_{task}_{TAG}_chunk_{s:03d}_{e-1:03d}.json"
        out_chunk.write_text(json.dumps(sub, indent=2) + "\n")

    summary[task] = {
        "full_clmbr_lr": full_m,
        "selected_sample_clmbr_lr": sample_m,
        "candidate_id": candidate_id,
        "objective": objective,
        "manifest": str(out_manifest),
        "chunk_size": CHUNK_SIZE,
    }

out_metrics = MAN_ROOT / f"sample_manifest_alltasks_{TAG}_selection_metrics.json"
out_metrics.write_text(json.dumps(summary, indent=2) + "\n")
print(f"[write] {out_metrics}", flush=True)
print("[done]", flush=True)
PYEOF
