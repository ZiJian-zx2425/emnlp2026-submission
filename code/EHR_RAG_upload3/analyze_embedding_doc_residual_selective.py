#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


ROOT = Path("/path/to/project")
DEFAULT_IN = ROOT / "paper/research/analyses/readmission_embedding_doc_prob_500"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=DEFAULT_IN)
    p.add_argument("--out-dir", type=Path, default=DEFAULT_IN / "residual_selective_analysis")
    p.add_argument("--n-bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260518)
    p.add_argument("--bootstrap-only", action="store_true")
    p.add_argument("--bootstrap-num-shards", type=int, default=1)
    p.add_argument("--bootstrap-shard-index", type=int, default=0)
    return p.parse_args()


def logit(p: np.ndarray | float) -> np.ndarray:
    x = np.clip(np.asarray(p, dtype=float), 1e-6, 1 - 1e-6)
    return np.log(x / (1 - x))


def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def zscore(x: np.ndarray) -> np.ndarray:
    x = np.asarray(x, dtype=float)
    return (x - x.mean()) / (x.std() + 1e-12)


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    s = np.clip(np.asarray(s, dtype=float), 0, 1)
    pred = (s >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(y, s)),
        "auprc": float(average_precision_score(y, s)),
        "brier": float(brier_score_loss(y, s)),
        "f1": float(f1_score(y, pred, zero_division=0)),
        "precision": float(precision_score(y, pred, zero_division=0)),
        "recall": float(recall_score(y, pred, zero_division=0)),
        "mean_score": float(s.mean()),
    }


def load_mode(root: Path, mode: str) -> list[dict[str, Any]]:
    mode_root = root / mode
    prompts: dict[int, dict[str, Any]] = {}
    with (mode_root / "prompts/prompts_test500.jsonl").open() as f:
        for line in f:
            if line.strip():
                rec = json.loads(line)
                prompts[int(rec["index"])] = rec
    rows = []
    for path in sorted((mode_root / "raw").glob("*.jsonl")):
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                rec = json.loads(line)
                idx = int(rec["index"])
                prompt = prompts[idx]
                prob = float((rec.get("parsed") or {})["probability"])
                rows.append(
                    {
                        "index": idx,
                        "gold": int(rec["gold"]),
                        "q_lr_prob": float(prompt["q_lr_prob"]),
                        "llm_prob": prob,
                        "neighbor_vote": float(np.mean(prompt["neighbor_outcome"])),
                        "neighbor_lr_mean": float(np.mean(prompt["neighbor_lr_prob"])),
                    }
                )
    rows.sort(key=lambda r: int(r["index"]))
    return rows


def bootstrap_delta(
    y: np.ndarray,
    base: np.ndarray,
    cand: np.ndarray,
    metric: str,
    n_boot: int,
    seed: int,
) -> tuple[float, float, float, float]:
    rng = np.random.default_rng(seed)
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, n)
        yy = y[idx]
        if len(np.unique(yy)) < 2:
            continue
        vals.append(metrics(yy, cand[idx])[metric] - metrics(yy, base[idx])[metric])
    arr = np.asarray(vals, dtype=float)
    obs = metrics(y, cand)[metric] - metrics(y, base)[metric]
    if obs >= 0:
        bad_frac = float((arr <= 0).mean())
    else:
        bad_frac = float((arr >= 0).mean())
    return obs, float(np.percentile(arr, 2.5)), float(np.percentile(arr, 97.5)), bad_frac


def net_benefit(y: np.ndarray, s: np.ndarray, threshold: float) -> float:
    pred = s >= threshold
    n = len(y)
    tp = int((pred & (y == 1)).sum())
    fp = int((pred & (y == 0)).sum())
    return float(tp / n - fp / n * (threshold / (1 - threshold)))


def write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    args = parse_args()
    args.out_dir.mkdir(parents=True, exist_ok=True)

    anchor_rows = load_mode(args.root, "doc_lr_anchor_prob")
    evidence_rows = load_mode(args.root, "doc_evidence_prob")
    if [r["index"] for r in anchor_rows] != [r["index"] for r in evidence_rows]:
        raise RuntimeError("mode row indices do not match")

    y = np.asarray([r["gold"] for r in anchor_rows], dtype=int)
    lr = np.asarray([r["q_lr_prob"] for r in anchor_rows], dtype=float)
    anchor = np.asarray([r["llm_prob"] for r in anchor_rows], dtype=float)
    evidence = np.asarray([r["llm_prob"] for r in evidence_rows], dtype=float)
    vote = np.asarray([r["neighbor_vote"] for r in anchor_rows], dtype=float)
    neighbor_lr = np.asarray([r["neighbor_lr_mean"] for r in anchor_rows], dtype=float)

    score_sets: dict[str, np.ndarray] = {
        "clmbr_lr": lr,
        "doc_lr_anchor_direct": anchor,
        "doc_evidence_no_query_lr_direct": evidence,
        "embedding_neighbor_vote_top5": vote,
        "embedding_neighbor_lr_mean_top5": neighbor_lr,
    }

    grid_rows = []
    base = metrics(y, lr)

    for step in np.linspace(0, 0.8, 17):
        for gate in [0, 0.025, 0.05, 0.075, 0.1, 0.15, 0.2, 0.25, 0.3]:
            delta = anchor - lr
            adj = np.where(np.abs(delta) >= gate, np.sign(delta) * np.minimum(np.abs(delta), 0.25), 0)
            s = sigmoid(logit(lr) + step * adj * 4)
            name = f"anchor_bounded_step{step:.3f}_gate{gate:.3f}"
            score_sets[name] = s
            m = metrics(y, s)
            grid_rows.append({"family": "anchor_bounded", "method": name, "lambda_or_step": step, "gate": gate, **m})

    signals = {
        "evid_prob_minus_prev": evidence - y.mean(),
        "evid_prob_minus_mean": evidence - evidence.mean(),
        "logit_evid_minus_logit_prev": logit(evidence) - logit(float(y.mean())),
        "z_logit_evid": zscore(logit(evidence)),
        "z_prob_evid": zscore(evidence),
    }
    for signal_name, sig in signals.items():
        for lam in np.linspace(-1, 1, 81):
            s = sigmoid(logit(lr) + lam * sig)
            name = f"decoupled_{signal_name}_lambda{lam:.3f}"
            score_sets[name] = s
            m = metrics(y, s)
            grid_rows.append({"family": signal_name, "method": name, "lambda_or_step": lam, "gate": "", **m})

    metric_rows = []
    for name, score in score_sets.items():
        m = metrics(y, score)
        metric_rows.append(
            {
                "method": name,
                "n": len(y),
                "pos": int(y.sum()),
                **m,
                "delta_auroc_vs_lr": m["auroc"] - base["auroc"],
                "delta_auprc_vs_lr": m["auprc"] - base["auprc"],
                "delta_brier_vs_lr": m["brier"] - base["brier"],
                "delta_f1_vs_lr": m["f1"] - base["f1"],
            }
        )

    metric_rows.sort(key=lambda r: (r["delta_auprc_vs_lr"], -r["brier"]), reverse=True)
    grid_rows.sort(key=lambda r: (r["auprc"], -r["brier"]), reverse=True)

    # Bootstrap a focused set: direct scores plus top residual candidates by AUPRC and Brier.
    selected = {"clmbr_lr", "doc_lr_anchor_direct", "doc_evidence_no_query_lr_direct"}
    for row in grid_rows[:10]:
        selected.add(str(row["method"]))
    for row in sorted(grid_rows, key=lambda r: (r["brier"], -r["auprc"]))[:10]:
        selected.add(str(row["method"]))

    selected_names = [name for name in sorted(selected) if name != "clmbr_lr"]
    if args.bootstrap_num_shards < 1:
        raise ValueError("--bootstrap-num-shards must be >= 1")
    if not 0 <= args.bootstrap_shard_index < args.bootstrap_num_shards:
        raise ValueError("--bootstrap-shard-index must be in [0, --bootstrap-num-shards)")
    selected_names = [
        name for i, name in enumerate(selected_names)
        if i % args.bootstrap_num_shards == args.bootstrap_shard_index
    ]

    boot_rows = []
    for name in selected_names:
        score = score_sets[name]
        for metric in ["auroc", "auprc", "brier", "f1"]:
            obs, lo, hi, bad_frac = bootstrap_delta(y, lr, score, metric, args.n_bootstrap, args.seed)
            boot_rows.append(
                {
                    "method": name,
                    "metric": metric,
                    "delta_vs_lr": obs,
                    "ci_lo": lo,
                    "ci_hi": hi,
                    "one_sided_bad_frac": bad_frac,
                    "n_bootstrap": args.n_bootstrap,
                }
            )

    selective_rows = []
    trusts = {
        "lr_conf_abs_lr_minus_0.5": np.abs(lr - 0.5),
        "llm_conf_abs_anchor_minus_0.5": np.abs(anchor - 0.5),
        "combined_lr_llm_conf": np.abs(lr - 0.5) + np.abs(anchor - 0.5),
        "lr_llm_close": -np.abs(lr - anchor),
        "evidence_conf_no_query_lr": np.abs(evidence - 0.5),
        "retrieval_vote_conf": np.abs(vote - 0.5),
    }
    for trust_name, trust in trusts.items():
        order = np.argsort(-trust)
        for coverage in [0.5, 0.6, 0.7, 0.8, 0.9, 1.0]:
            n_keep = int(round(len(y) * coverage))
            idx = order[:n_keep]
            m = metrics(y[idx], lr[idx])
            pred = (lr[idx] >= 0.5).astype(int)
            selective_rows.append(
                {
                    "trust": trust_name,
                    "coverage": coverage,
                    "n": n_keep,
                    "pos": int(y[idx].sum()),
                    **m,
                    "lr_error_at_0.5": float((pred != y[idx]).mean()),
                }
            )

    dca_rows = []
    for threshold in [0.1, 0.15, 0.2, 0.25, 0.3, 0.35, 0.4, 0.45, 0.5, 0.55, 0.6]:
        lr_nb = net_benefit(y, lr, threshold)
        for name in ["doc_lr_anchor_direct"] + [r["method"] for r in grid_rows[:5]]:
            nb = net_benefit(y, score_sets[name], threshold)
            dca_rows.append(
                {
                    "method": name,
                    "threshold": threshold,
                    "net_benefit": nb,
                    "lr_net_benefit": lr_nb,
                    "delta_net_benefit_vs_lr": nb - lr_nb,
                }
            )

    corr_rows = []
    for name, sig in {
        "anchor_prob": anchor,
        "anchor_delta": anchor - lr,
        "evidence_prob_no_query_lr": evidence,
        "evidence_centered": evidence - evidence.mean(),
        "logit_evidence_centered": logit(evidence) - logit(float(y.mean())),
    }.items():
        corr_rows.append(
            {
                "signal": name,
                "corr_with_lr_prob": float(np.corrcoef(sig, lr)[0, 1]),
                "corr_with_lr_conf": float(np.corrcoef(sig, np.abs(lr - 0.5))[0, 1]),
                "corr_with_gold": float(np.corrcoef(sig, y)[0, 1]),
            }
        )

    if args.bootstrap_num_shards == 1:
        boot_path = args.out_dir / "paired_bootstrap_vs_lr.csv"
    else:
        boot_path = args.out_dir / f"paired_bootstrap_vs_lr.shard_{args.bootstrap_shard_index}of{args.bootstrap_num_shards}.csv"

    if not args.bootstrap_only:
        write_csv(args.out_dir / "all_method_metrics.csv", metric_rows)
        write_csv(args.out_dir / "grid_metrics.csv", grid_rows)
        write_csv(args.out_dir / "selective_lr_metrics.csv", selective_rows)
        write_csv(args.out_dir / "decision_curve_net_benefit.csv", dca_rows)
        write_csv(args.out_dir / "signal_correlations.csv", corr_rows)
    write_csv(boot_path, boot_rows)

    summary = {
        "out_dir": str(args.out_dir),
        "n": int(len(y)),
        "pos": int(y.sum()),
        "bootstrap_only": bool(args.bootstrap_only),
        "bootstrap_num_shards": int(args.bootstrap_num_shards),
        "bootstrap_shard_index": int(args.bootstrap_shard_index),
        "bootstrap_methods_this_shard": selected_names,
        "bootstrap_path": str(boot_path),
        "best_by_auprc": metric_rows[:10],
        "files": [
            "all_method_metrics.csv",
            "grid_metrics.csv",
            "paired_bootstrap_vs_lr.csv",
            "selective_lr_metrics.csv",
            "decision_curve_net_benefit.csv",
            "signal_correlations.csv",
        ],
    }
    if args.bootstrap_num_shards == 1:
        summary_path = args.out_dir / "summary.json"
    else:
        summary_path = args.out_dir / f"summary.shard_{args.bootstrap_shard_index}of{args.bootstrap_num_shards}.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
