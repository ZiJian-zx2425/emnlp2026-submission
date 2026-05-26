#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, roc_auc_score


ROOT = Path("/path/to/project")
DEFAULT_IN = ROOT / "paper/research/analyses/selective_rag_residual"


CANDIDATES = [
    ("ICUTransfer", "contrastive", "rag_residual_conf0.2_step1.00"),
    ("ICUTransfer", "contrastive", "move_to_vote_residual_conf0.2_step1.00"),
    ("ICUTransfer", "residual_pool", "vote_residual_conf0.4_step1.00"),
    ("ICUTransfer", "structured", "blend_prob_alpha0.50"),
    ("ICUTransfer", "structured", "vote_residual_conf0.4_step1.00"),
    ("Readmission30d", "residual_pool", "rag_residual_conf0.4_step1.00"),
    ("Readmission30d", "contrastive", "vote_residual_conf0.2_step0.30"),
    ("Readmission30d", "structured", "vote_residual_conf0.4_step0.15"),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--candidate-index", type=int, required=True)
    p.add_argument("--in-dir", type=Path, default=DEFAULT_IN)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_IN / "bootstrap")
    p.add_argument("--n-boot", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260517)
    return p.parse_args()


def logit(x: np.ndarray) -> np.ndarray:
    x = np.clip(x, 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    s = np.clip(s, 0, 1)
    return {
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "f1": float(f1_score(y, (s >= 0.5).astype(int), zero_division=0)),
        "brier": float(brier_score_loss(y, s)),
    }


def load_detail(path: Path) -> dict[str, np.ndarray]:
    rows: list[dict[str, Any]] = []
    with path.open(newline="") as f:
        for row in csv.DictReader(f):
            rows.append(row)
    cols = {}
    for key in ["y", "lr", "rag", "vote", "vote_conf", "rag_moves_toward_vote", "lr_uncertain"]:
        cols[key] = np.asarray([float(r[key]) for r in rows], dtype=float)
    cols["y"] = cols["y"].astype(int)
    return cols


def bounded_logit_residual(lr: np.ndarray, direction: np.ndarray, gate: np.ndarray, step: float) -> np.ndarray:
    return sigmoid(logit(lr) + step * gate * direction)


def compute_score(name: str, data: dict[str, np.ndarray]) -> np.ndarray:
    lr = data["lr"]
    rag = data["rag"]
    vote = data["vote"]
    vote_conf = data["vote_conf"]
    if name == "clmbr_lr":
        return lr
    m = re.fullmatch(r"blend_prob_alpha([0-9.]+)", name)
    if m:
        a = float(m.group(1))
        return (1.0 - a) * lr + a * rag
    m = re.fullmatch(r"(vote|rag|move_to_vote|uncertain_vote)_residual_conf([0-9.]+)_step([0-9.]+)", name)
    if not m:
        raise ValueError(f"unsupported score rule: {name}")
    kind, conf_s, step_s = m.groups()
    conf = float(conf_s)
    step = float(step_s)
    gate = (vote_conf >= conf).astype(float)
    if kind == "vote":
        direction = np.sign(vote - lr)
    elif kind == "rag":
        direction = np.sign(rag - lr)
    elif kind == "move_to_vote":
        direction = np.sign(rag - lr)
        gate = gate * data["rag_moves_toward_vote"]
    elif kind == "uncertain_vote":
        direction = np.sign(vote - lr)
        gate = gate * data["lr_uncertain"]
    else:
        raise ValueError(kind)
    return bounded_logit_residual(lr, direction, gate, step)


def paired_bootstrap(
    y: np.ndarray,
    baseline: np.ndarray,
    candidate: np.ndarray,
    n_boot: int,
    seed: int,
) -> dict[str, Any]:
    rng = np.random.default_rng(seed)
    observed_base = metrics(y, baseline)
    observed_cand = metrics(y, candidate)
    obs_delta = {k: observed_cand[k] - observed_base[k] for k in observed_base}
    deltas = {k: [] for k in observed_base}
    n = len(y)
    skipped = 0
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y[idx]
        if len(np.unique(yb)) < 2:
            skipped += 1
            continue
        mb = metrics(yb, baseline[idx])
        mc = metrics(yb, candidate[idx])
        for k in deltas:
            deltas[k].append(mc[k] - mb[k])
    out: dict[str, Any] = {
        "n_boot_requested": n_boot,
        "n_boot_used": len(next(iter(deltas.values()))),
        "n_boot_skipped": skipped,
        "baseline": observed_base,
        "candidate": observed_cand,
        "delta": obs_delta,
        "ci": {},
        "p_two_sided": {},
    }
    for k, vals in deltas.items():
        arr = np.asarray(vals, dtype=float)
        out["ci"][k] = {
            "lo": float(np.percentile(arr, 2.5)),
            "hi": float(np.percentile(arr, 97.5)),
        }
        if obs_delta[k] >= 0:
            p = 2.0 * min(float(np.mean(arr <= 0)), float(np.mean(arr >= 0)))
        else:
            p = 2.0 * min(float(np.mean(arr >= 0)), float(np.mean(arr <= 0)))
        out["p_two_sided"][k] = min(1.0, p)
    return out


def write_summary_csv(path: Path, row: dict[str, Any]) -> None:
    fields = [
        "task",
        "arm",
        "score",
        "n",
        "pos",
        "metric",
        "baseline",
        "candidate",
        "delta",
        "ci_lo",
        "ci_hi",
        "p_two_sided",
        "n_boot_used",
    ]
    with path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=fields)
        w.writeheader()
        for metric in ["auroc", "auprc", "f1", "brier"]:
            w.writerow({
                "task": row["task"],
                "arm": row["arm"],
                "score": row["score"],
                "n": row["n"],
                "pos": row["pos"],
                "metric": metric,
                "baseline": row["result"]["baseline"][metric],
                "candidate": row["result"]["candidate"][metric],
                "delta": row["result"]["delta"][metric],
                "ci_lo": row["result"]["ci"][metric]["lo"],
                "ci_hi": row["result"]["ci"][metric]["hi"],
                "p_two_sided": row["result"]["p_two_sided"][metric],
                "n_boot_used": row["result"]["n_boot_used"],
            })


def main() -> None:
    args = parse_args()
    task, arm, score = CANDIDATES[args.candidate_index]
    args.out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = args.in_dir / f"{task}_{arm}_selective_residual_detail.csv"
    data = load_detail(detail_path)
    y = data["y"]
    baseline = compute_score("clmbr_lr", data)
    candidate = compute_score(score, data)
    result = paired_bootstrap(
        y,
        baseline,
        candidate,
        n_boot=args.n_boot,
        seed=args.seed + args.candidate_index,
    )
    row = {
        "task": task,
        "arm": arm,
        "score": score,
        "n": int(len(y)),
        "pos": int(y.sum()),
        "result": result,
    }
    stem = f"{task}_{arm}_{score}"
    json_path = args.out_dir / f"{stem}_bootstrap.json"
    csv_path = args.out_dir / f"{stem}_bootstrap_summary.csv"
    json_path.write_text(json.dumps(row, indent=2, sort_keys=True))
    write_summary_csv(csv_path, row)
    print(json.dumps({"json": str(json_path), "csv": str(csv_path)}, indent=2))


if __name__ == "__main__":
    main()
