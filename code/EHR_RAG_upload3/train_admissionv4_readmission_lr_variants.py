#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import pickle
import warnings
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.exceptions import ConvergenceWarning
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    brier_score_loss,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.preprocessing import StandardScaler


ROOT = Path("/path/to/project")
DATA_ROOT = ROOT / "results_all/s1_ehrshot_admissionv4"
OUT_ROOT = ROOT / "paper/research/analyses/admissionv4_readmission_lr_variants"
BATCHES = [
    "batch_0_19",
    "batch_20_29",
    "batch_30_39",
    "batch_40_49",
    "batch_50_59",
]
TASK = "Readmission30d"


@dataclass(frozen=True)
class Variant:
    name: str
    penalty: str
    solver: str
    c: float
    class_weight: str | None
    l1_ratio: float | None = None
    max_iter: int = 5000


VARIANTS = [
    Variant("l2_lbfgs_C1", "l2", "lbfgs", 1.0, None, max_iter=5000),
    Variant("l2_lbfgs_balanced_C1", "l2", "lbfgs", 1.0, "balanced", max_iter=5000),
    Variant("l1_saga_C1", "l1", "saga", 1.0, None, max_iter=8000),
    Variant("l1_saga_balanced_C1", "l1", "saga", 1.0, "balanced", max_iter=8000),
    Variant("elasticnet_saga_l1r05_C1", "elasticnet", "saga", 1.0, None, l1_ratio=0.5, max_iter=8000),
    Variant("elasticnet_saga_l1r05_balanced_C1", "elasticnet", "saga", 1.0, "balanced", l1_ratio=0.5, max_iter=8000),
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--array-index", type=int)
    p.add_argument("--variant", choices=[v.name for v in VARIANTS])
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--task", default=TASK)
    p.add_argument("--n-jobs", type=int, default=2)
    args = p.parse_args()
    if args.array_index is not None:
        if args.array_index < 0 or args.array_index >= len(VARIANTS):
            raise SystemExit(f"--array-index must be 0..{len(VARIANTS) - 1}")
        args.variant = VARIANTS[args.array_index].name
    if not args.variant:
        raise SystemExit("Provide --array-index or --variant")
    return args


def variant_by_name(name: str) -> Variant:
    for variant in VARIANTS:
        if variant.name == name:
            return variant
    raise KeyError(name)


def read_split(data_root: Path, task: str, split: str) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]]]:
    xs: list[list[float]] = []
    ys: list[int] = []
    metas: list[dict[str, Any]] = []
    for batch in BATCHES:
        path = data_root / batch / task / f"dataset_{split}.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                emb = row.get("history_clmbr_embedding")
                label = (row.get("labels") or {}).get(task)
                if not isinstance(emb, list) or len(emb) != 768 or label is None:
                    continue
                xs.append(emb)
                ys.append(int(label))
                md = row.get("metadata") or {}
                metas.append(
                    {
                        "patient_id": md.get("patient_id"),
                        "encounter_id": md.get("encounter_id"),
                        "batch": batch,
                        "split": split,
                    }
                )
    return np.asarray(xs, dtype=np.float32), np.asarray(ys, dtype=np.int8), metas


def best_f1_threshold(y_true: np.ndarray, prob: np.ndarray) -> tuple[float, float]:
    thresholds = np.unique(prob)
    if thresholds.size > 10000:
        thresholds = np.quantile(prob, np.linspace(0.0, 1.0, 10001))
        thresholds = np.unique(thresholds)
    best_thr = 0.5
    best_f1 = -1.0
    for thr in thresholds:
        pred = (prob >= thr).astype(np.int8)
        score = f1_score(y_true, pred, zero_division=0)
        if score > best_f1:
            best_f1 = float(score)
            best_thr = float(thr)
    return best_thr, best_f1


def metrics(y_true: np.ndarray, prob: np.ndarray, threshold: float) -> dict[str, float | int]:
    pred = (prob >= threshold).astype(np.int8)
    tp = int(((pred == 1) & (y_true == 1)).sum())
    tn = int(((pred == 0) & (y_true == 0)).sum())
    fp = int(((pred == 1) & (y_true == 0)).sum())
    fn = int(((pred == 0) & (y_true == 1)).sum())
    return {
        "n": int(len(y_true)),
        "positive": int(y_true.sum()),
        "prevalence": float(y_true.mean()),
        "AUROC": float(roc_auc_score(y_true, prob)),
        "AUPRC": float(average_precision_score(y_true, prob)),
        "Brier": float(brier_score_loss(y_true, prob)),
        "F1": float(f1_score(y_true, pred, zero_division=0)),
        "ACC": float(accuracy_score(y_true, pred)),
        "Precision": float(precision_score(y_true, pred, zero_division=0)),
        "Recall_Sens": float(recall_score(y_true, pred, zero_division=0)),
        "Spec": float(tn / max(tn + fp, 1)),
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
        "threshold": float(threshold),
    }


def main() -> None:
    args = parse_args()
    variant = variant_by_name(args.variant)
    out_dir = args.out_root / variant.name
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"[setup] task={args.task}")
    print(f"[setup] variant={variant}")
    print(f"[setup] data_root={args.data_root}")
    print(f"[setup] out_dir={out_dir}")

    print("[1/4] loading admissionv4 train/val/test embeddings", flush=True)
    x_train, y_train, train_meta = read_split(args.data_root, args.task, "train")
    x_val, y_val, val_meta = read_split(args.data_root, args.task, "val")
    x_test, y_test, test_meta = read_split(args.data_root, args.task, "test")
    print(f"[data] train={x_train.shape} pos={int(y_train.sum())} prev={float(y_train.mean()):.6f}")
    print(f"[data] val={x_val.shape} pos={int(y_val.sum())} prev={float(y_val.mean()):.6f}")
    print(f"[data] test={x_test.shape} pos={int(y_test.sum())} prev={float(y_test.mean()):.6f}")

    print("[2/4] scaling features", flush=True)
    scaler = StandardScaler()
    x_train_z = scaler.fit_transform(x_train)
    x_val_z = scaler.transform(x_val)
    x_test_z = scaler.transform(x_test)

    print("[3/4] fitting logistic regression", flush=True)
    params: dict[str, Any] = {
        "penalty": variant.penalty,
        "C": variant.c,
        "solver": variant.solver,
        "class_weight": variant.class_weight,
        "max_iter": variant.max_iter,
        "random_state": 42,
        "verbose": 1,
    }
    if variant.solver == "saga":
        params["n_jobs"] = args.n_jobs
        params["tol"] = 1e-4
    if variant.penalty == "elasticnet":
        params["l1_ratio"] = variant.l1_ratio
    with warnings.catch_warnings():
        warnings.filterwarnings("error", category=ConvergenceWarning)
        clf = LogisticRegression(**params)
        clf.fit(x_train_z, y_train)
    max_n_iter = int(np.max(clf.n_iter_))
    if max_n_iter >= variant.max_iter:
        raise RuntimeError(f"LR did not converge: n_iter={clf.n_iter_}, max_iter={variant.max_iter}")
    print(f"[lr] converged n_iter={clf.n_iter_}", flush=True)

    print("[4/4] evaluating", flush=True)
    val_prob = clf.predict_proba(x_val_z)[:, 1].astype(np.float32)
    test_prob = clf.predict_proba(x_test_z)[:, 1].astype(np.float32)
    train_prob = clf.predict_proba(x_train_z)[:, 1].astype(np.float32)
    threshold, val_best_f1 = best_f1_threshold(y_val, val_prob)
    report = {
        "task": args.task,
        "variant": asdict(variant),
        "data_root": str(args.data_root),
        "out_dir": str(out_dir),
        "train": metrics(y_train, train_prob, threshold),
        "val": metrics(y_val, val_prob, threshold),
        "test": metrics(y_test, test_prob, threshold),
        "selected_threshold_from_val": threshold,
        "val_best_f1": val_best_f1,
        "n_iter": [int(x) for x in np.asarray(clf.n_iter_).reshape(-1)],
    }
    (out_dir / "metrics.json").write_text(json.dumps(report, indent=2) + "\n")
    with (out_dir / "model.pkl").open("wb") as f:
        pickle.dump({"scaler": scaler, "clf": clf, "variant": variant, "report": report}, f)
    np.savez_compressed(
        out_dir / "predictions.npz",
        train_prob=train_prob,
        train_y=y_train,
        val_prob=val_prob,
        val_y=y_val,
        test_prob=test_prob,
        test_y=y_test,
        train_meta_json=np.asarray([json.dumps(x) for x in train_meta], dtype=object),
        val_meta_json=np.asarray([json.dumps(x) for x in val_meta], dtype=object),
        test_meta_json=np.asarray([json.dumps(x) for x in test_meta], dtype=object),
    )
    np.savez_compressed(
        out_dir / "linear_model_arrays.npz",
        scaler_mean=scaler.mean_.astype(np.float32),
        scaler_scale=scaler.scale_.astype(np.float32),
        coef=clf.coef_.reshape(-1).astype(np.float32),
        intercept=clf.intercept_.astype(np.float32),
    )
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
