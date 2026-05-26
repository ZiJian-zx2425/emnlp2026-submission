#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import re
from pathlib import Path
from typing import Iterable

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, roc_auc_score


TASKS = [
    "Readmission30d",
    "ICUTransfer",
    "MortalityNextAdmission",
    "LongLengthOfStay",
]


def meta(row):
    return row.get("metadata") or {}


def label(row, task: str) -> int:
    return int((row.get("labels") or {}).get(task, 0) or 0)


def norm_rows(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def norm_vec(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x) + 1e-12)


def safe_embedding(row):
    emb = row.get("history_clmbr_embedding")
    if isinstance(emb, list) and len(emb) == 768:
        return np.asarray(emb, dtype=np.float32)
    return None


SECTION_PATTERNS = {
    "diagnosis": r"Diagnoses:\n((?:  - .+\n?)+)",
    "procedure": r"Procedures:\n((?:  - .+\n?)+)",
    "medication": r"Medications:\n((?:  - .+\n?)+)",
    "abn_lab": r"Abnormal lab measurements:\n((?:  - .+\n?)+)",
}


def extract_items(doc: str, kind: str) -> set[str]:
    pat = SECTION_PATTERNS[kind]
    m = re.search(pat, str(doc))
    if not m:
        return set()
    out = set()
    for line in m.group(1).splitlines():
        mm = re.match(r"\s*-\s*(.+)", line.strip())
        if not mm:
            continue
        val = mm.group(1).strip().lower()
        if kind == "medication":
            val = re.split(r"\s+\d", val, maxsplit=1)[0].strip()
        elif kind == "abn_lab":
            val = val.split(":", 1)[0].strip()
        out.add(val)
    return out


def jaccard(a: set[str], b: set[str]) -> float:
    if not a and not b:
        return np.nan
    return len(a & b) / max(len(a | b), 1)


def score_metrics(y: list[int], scores: list[float]) -> dict:
    if len(set(y)) < 2:
        return {"auroc": None, "auprc": None}
    return {
        "auroc": float(roc_auc_score(y, scores)),
        "auprc": float(average_precision_score(y, scores)),
    }


def parse_manifest(path: Path) -> list[dict]:
    m = json.loads(path.read_text())
    return [
        {
            "patient_id": int(pid),
            "encounter_id": int(eid),
            "gold": int(gold),
        }
        for pid, eid, gold in zip(m["patient_ids"], m["encounter_ids"], m["gold_labels"])
    ]


def load_rerank_selected(path: Path) -> dict[tuple[int, int], list[int]]:
    if not path.exists():
        return {}
    out = {}
    for line in path.open():
        if not line.strip():
            continue
        d = json.loads(line)
        qm = d.get("query_meta") or {}
        if "patient_id" not in qm or "encounter_id" not in qm:
            continue
        out[(int(qm["patient_id"]), int(qm["encounter_id"]))] = [
            int(x) for x in d.get("selected_train_idx", [])
        ]
    return out


def summarize_method(task: str, method: str, query_records: list[dict],
                     train: list[dict], train_y: np.ndarray, train_emb_norm: np.ndarray,
                     train_lr_probs: np.ndarray, query_lr_probs: dict[tuple[int, int], float],
                     selected: dict[tuple[int, int], list[int]],
                     rng: np.random.Generator) -> list[dict]:
    rows = []
    n_train = len(train)
    for q in query_records:
        key = (q["patient_id"], q["encounter_id"])
        qrow = q["row"]
        q_emb = q["emb"]
        q_norm = norm_vec(q_emb)
        sims = train_emb_norm @ q_norm
        q_lr = query_lr_probs[key]

        if method == "random5":
            idxs = rng.choice(n_train, size=5, replace=False).tolist()
        elif method == "cosine5":
            idxs = np.argsort(-sims)[:5].astype(int).tolist()
        elif method == "risk5":
            delta = np.abs(train_lr_probs - q_lr)
            idxs = np.argsort(delta)[:5].astype(int).tolist()
        elif method == "risk30_cosine5":
            delta = np.abs(train_lr_probs - q_lr)
            pool = np.argsort(delta)[:30]
            idxs = pool[np.argsort(-sims[pool])[:5]].astype(int).tolist()
        elif method.startswith("rerank_"):
            idxs = selected.get(key, [])
            if len(idxs) < 5:
                continue
            idxs = idxs[:5]
        else:
            raise ValueError(method)

        nb_labels = [int(train_y[i]) for i in idxs]
        nb_risk_dist = [abs(float(train_lr_probs[i]) - q_lr) for i in idxs]
        nb_sims = [float(sims[i]) for i in idxs]

        q_doc = qrow.get("history_document", "")
        overlaps = {}
        for kind in ["diagnosis", "procedure", "medication", "abn_lab"]:
            q_items = extract_items(q_doc, kind)
            vals = [
                jaccard(q_items, extract_items(train[i].get("history_document", ""), kind))
                for i in idxs
            ]
            vals = [v for v in vals if not np.isnan(v)]
            overlaps[f"{kind}_jaccard"] = float(np.mean(vals)) if vals else np.nan

        rows.append({
            "task": task,
            "method": method,
            "patient_id": q["patient_id"],
            "encounter_id": q["encounter_id"],
            "gold": q["gold"],
            "q_lr_prob": q_lr,
            "retrieval_vote": float(np.mean(nb_labels)),
            "neighbor_pos_rate": float(np.mean(nb_labels)),
            "label_agreement": float(np.mean([int(y == q["gold"]) for y in nb_labels])),
            "mean_risk_distance": float(np.mean(nb_risk_dist)),
            "median_risk_distance": float(np.median(nb_risk_dist)),
            "mean_clmbr_cosine": float(np.mean(nb_sims)),
            **overlaps,
        })
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path(
        "/path/to/project/results_all/s1_ehrshot/batch_0_19"
    ))
    p.add_argument("--out-dir", type=Path, default=Path(
        "/path/to/project/paper/research/analyses"
    ))
    p.add_argument("--tasks", nargs="+", default=TASKS)
    p.add_argument("--seed", type=int, default=42)
    args = p.parse_args()

    args.out_dir.mkdir(parents=True, exist_ok=True)
    detail_rows = []
    summary_rows = []
    rng = np.random.default_rng(args.seed)

    for task in args.tasks:
        task_root = args.root / task
        manifest = args.root / "_examples/opus_4arm_test100_manifests" / f"sample_manifest_{task}.json"
        if not manifest.exists() or not (task_root / "dataset_all.jsonl").exists():
            print(f"[skip] {task}: missing manifest or dataset")
            continue
        queries = parse_manifest(manifest)
        wanted = {(q["patient_id"], q["encounter_id"]): q for q in queries}

        train, query_records = [], []
        for line in (task_root / "dataset_all.jsonl").open():
            r = json.loads(line)
            md = meta(r)
            emb = safe_embedding(r)
            if emb is None:
                continue
            if md.get("split") == "train":
                train.append(r)
            key = (int(md.get("patient_id", -1)), int(md.get("encounter_id", -1)))
            if key in wanted:
                q = dict(wanted[key])
                q["row"] = r
                q["emb"] = emb
                query_records.append(q)

        query_records = sorted(
            query_records,
            key=lambda q: queries.index({
                "patient_id": q["patient_id"],
                "encounter_id": q["encounter_id"],
                "gold": q["gold"],
            }),
        )

        train_emb = np.asarray([safe_embedding(r) for r in train], dtype=np.float32)
        train_emb_norm = norm_rows(train_emb)
        train_y = np.asarray([label(r, task) for r in train], dtype=np.int32)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(train_emb, train_y)
        train_lr_probs = clf.predict_proba(train_emb)[:, 1].astype(np.float32)
        query_lr_probs = {
            (q["patient_id"], q["encounter_id"]): float(
                clf.predict_proba(q["emb"].reshape(1, -1))[0, 1]
            )
            for q in query_records
        }

        rerank_sources = {
            "rerank_opus_D": task_root / "outcome_claude_opus_D_logitbucket_test100" / "rerank_decisions.jsonl",
            "rerank_gpt55_D": task_root / "outcome_codex_gpt55_D_logitbucket_test100" / "rerank_decisions.jsonl",
        }
        selected_maps = {k: load_rerank_selected(v) for k, v in rerank_sources.items()}

        methods = ["random5", "cosine5", "risk5", "risk30_cosine5"]
        for k, v in selected_maps.items():
            if v:
                methods.append(k)

        for method in methods:
            sel = selected_maps.get(method, {})
            rows = summarize_method(
                task, method, query_records, train, train_y, train_emb_norm,
                train_lr_probs, query_lr_probs, sel, rng,
            )
            detail_rows.extend(rows)
            y = [r["gold"] for r in rows]
            scores = [r["retrieval_vote"] for r in rows]
            met = score_metrics(y, scores)
            summary = {
                "task": task,
                "method": method,
                "n": len(rows),
                "pos": int(sum(y)),
                "retrieval_vote_auroc": met["auroc"],
                "retrieval_vote_auprc": met["auprc"],
            }
            for field in [
                "neighbor_pos_rate", "label_agreement", "mean_risk_distance",
                "median_risk_distance", "mean_clmbr_cosine",
                "diagnosis_jaccard", "procedure_jaccard",
                "medication_jaccard", "abn_lab_jaccard",
            ]:
                vals = [r[field] for r in rows if not np.isnan(r[field])]
                summary[field] = float(np.mean(vals)) if vals else np.nan
            summary_rows.append(summary)
            print(f"[{task}] {method}: n={len(rows)} vote_auc={summary['retrieval_vote_auroc']}")

    detail_path = args.out_dir / "similar_patient_quality_detail.csv"
    summary_path = args.out_dir / "similar_patient_quality_summary.csv"
    with detail_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0].keys()))
        w.writeheader()
        w.writerows(detail_rows)
    with summary_path.open("w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(summary_rows[0].keys()))
        w.writeheader()
        w.writerows(summary_rows)
    print(f"[wrote] {detail_path}")
    print(f"[wrote] {summary_path}")


if __name__ == "__main__":
    main()
