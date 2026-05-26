#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(
        "/path/to/project/results_all/s1_ehrshot/batch_0_19"
    ))
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--tag", default="repLR2000")
    p.add_argument("--n", type=int, default=2000)
    p.add_argument("--seed", type=int, default=20260516)
    p.add_argument("--chunk-size", type=int, default=100)
    p.add_argument("--n-candidates", type=int, default=2000)
    p.add_argument("--lr-cache", type=Path, default=Path(
        "/path/to/project/paper/research/analyses/trace/"
        "readmission_clmbr_lr_cache/readmission_clmbr_lr_train_cache.npz"
    ))
    return p.parse_args()


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float | int]:
    return {
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "f1": float(f1_score(y, (s >= 0.5).astype(int), zero_division=0)),
        "brier": float(brier_score_loss(y, s)),
        "prevalence": float(np.mean(y)),
        "n": int(len(y)),
        "n_pos": int(np.sum(y)),
    }


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def main() -> None:
    args = parse_args()
    test_path = args.root / args.task / "dataset_test.jsonl"
    man_root = args.root / "_examples" / "opus_4arm_test100_manifests"
    chunk_dir = man_root / "chunks"
    chunk_dir.mkdir(parents=True, exist_ok=True)

    cache = np.load(args.lr_cache, allow_pickle=True)
    coef = np.asarray(cache["coef"], dtype=np.float32)
    intercept = float(np.asarray(cache["intercept"]).reshape(-1)[0])

    rows = []
    x = []
    y = []
    with test_path.open() as f:
        for line in f:
            if not line.strip():
                continue
            r = json.loads(line)
            emb = r.get("history_clmbr_embedding")
            if emb is None or len(emb) != coef.shape[0]:
                continue
            rows.append(r)
            x.append(emb)
            y.append(int(r["labels"][args.task]))

    xte = np.asarray(x, dtype=np.float32)
    yte = np.asarray(y, dtype=np.int32)
    scores = sigmoid(xte @ coef + intercept)
    full_m = metrics(yte, scores)

    rng = random.Random(args.seed)
    pos_idx = np.flatnonzero(yte == 1).tolist()
    neg_idx = np.flatnonzero(yte == 0).tolist()
    n_pos = int(round(float(full_m["prevalence"]) * args.n))
    n_neg = args.n - n_pos
    if n_pos > len(pos_idx) or n_neg > len(neg_idx):
        raise RuntimeError(f"insufficient labels for n_pos={n_pos}, n_neg={n_neg}")

    best_loss = None
    best = None
    for candidate_id in range(args.n_candidates):
        idx = rng.sample(pos_idx, n_pos) + rng.sample(neg_idx, n_neg)
        rng.shuffle(idx)
        idx_arr = np.asarray(idx, dtype=np.int64)
        m = metrics(yte[idx_arr], scores[idx_arr])
        loss = (
            abs(float(m["auroc"]) - float(full_m["auroc"])) / 0.03
            + abs(float(m["auprc"]) - float(full_m["auprc"])) / 0.03
            + abs(float(m["brier"]) - float(full_m["brier"])) / 0.03
            + abs(float(m["prevalence"]) - float(full_m["prevalence"])) / 0.01
        )
        if best_loss is None or loss < best_loss:
            best_loss = float(loss)
            best = (idx, m, candidate_id)

    assert best is not None
    idx, sample_m, candidate_id = best
    pids = [int(rows[i]["metadata"]["patient_id"]) for i in idx]
    eids = [int(rows[i]["metadata"]["encounter_id"]) for i in idx]
    golds = [int(yte[i]) for i in idx]

    manifest = {
        "task": args.task,
        "seed": args.seed,
        "sample_tag": args.tag,
        "selection": "representative_random_natural_prevalence",
        "n_target": args.n,
        "n_total_test": int(len(yte)),
        "test_prevalence": float(full_m["prevalence"]),
        "n_pos_in_sample": int(sum(golds)),
        "n_neg_in_sample": int(args.n - sum(golds)),
        "sample_prevalence": float(sum(golds) / args.n),
        "patient_ids": pids,
        "encounter_ids": eids,
        "gold_labels": golds,
    }

    out_manifest = man_root / f"sample_manifest_{args.task}_{args.tag}.json"
    out_manifest.write_text(json.dumps(manifest, indent=2) + "\n")

    for s in range(0, args.n, args.chunk_size):
        e = min(s + args.chunk_size, args.n)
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
        out_chunk = chunk_dir / f"sample_manifest_{args.task}_{args.tag}_chunk_{s:03d}_{e-1:03d}.json"
        out_chunk.write_text(json.dumps(sub, indent=2) + "\n")

    summary = {
        "full_clmbr_lr": full_m,
        "selected_sample_clmbr_lr": sample_m,
        "candidate_id": candidate_id,
        "objective": best_loss,
        "manifest": str(out_manifest),
        "chunk_size": args.chunk_size,
    }
    out_metrics = man_root / f"sample_manifest_{args.task}_{args.tag}_selection_metrics.json"
    out_metrics.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
