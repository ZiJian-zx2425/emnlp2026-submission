#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import numpy as np

import build_final_result_readmission_docs as docs
from relabel_admissionv4_mortality_postdischarge_v22 import (
    compute_label,
    load_admissions,
    load_patients,
)


ROOT = Path("/path/to/project")
DATA_ROOT = ROOT / "results_all/s1_ehrshot_admissionv4"
COHORT_CASE_INDEX = ROOT / "final_result/admissionv4_readmission_test2000_docs/case_index.jsonl"
MODEL_PATH = (
    ROOT
    / "paper/research/analyses/admissionv4_mortality_postdischarge_lr_variants/l2_lbfgs_C1/linear_model_arrays.npz"
)
OUT_ROOT = ROOT / "final_result/admissionv4_mortality30_test2000_docs"
MIMIC_ROOT = Path("/path/to/workspace/mimicIV/mimiciv/2.2")
TASK = "MortalityNextAdmission"
FALLBACK_TASK = "Readmission30d"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--cohort-case-index", type=Path, default=COHORT_CASE_INDEX)
    p.add_argument("--model-path", type=Path, default=MODEL_PATH)
    p.add_argument("--notes-path", type=Path, default=docs.NOTES_PATH)
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--mimic-root", type=Path, default=MIMIC_ROOT)
    p.add_argument("--task", default=TASK)
    p.add_argument("--fallback-task", default=FALLBACK_TASK)
    p.add_argument("--top-k-max", type=int, default=30)
    p.add_argument("--note-max-chars", type=int, default=0)
    p.add_argument("--history-doc-max-chars", type=int, default=0)
    return p.parse_args()


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def row_by_hadm_from_split_minimal(data_root: Path, task: str, split: str) -> dict[int, tuple[int, np.ndarray, int, dict[str, Any]]]:
    x, y, metas = docs.load_split_minimal(data_root, task, split)
    out: dict[int, tuple[int, np.ndarray, int, dict[str, Any]]] = {}
    for i, md in enumerate(metas):
        out[int(md["encounter_id"])] = (i, x[i], int(y[i]), md)
    return out


def apply_mortality_label(row: dict[str, Any], patients: dict[int, Any], admissions: dict[int, dict[str, str]], task: str) -> None:
    md = row.setdefault("metadata", {})
    labels = row.setdefault("labels", {})
    subject_id = int(md["patient_id"])
    hadm_id = int(md["encounter_id"])
    new_label, detail = compute_label(subject_id, hadm_id, patients, admissions)
    labels[task] = int(new_label)
    md["admissionv4_mortality_label_source"] = "mimiciv_2_2_strict_30d_postdischarge_mortality"
    md["admissionv4_mortality_label_status"] = detail["status"]
    md["admissionv4_mortality_days_after_discharge"] = detail.get("days_after_discharge")
    md["admissionv4_mortality_dod_v2_2"] = detail.get("dod")
    md["admissionv4_mortality_discharge_location_v2_2"] = detail.get("discharge_location")


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    print(f"[setup] cohort={args.cohort_case_index}", flush=True)
    print(f"[setup] out_root={args.out_root}", flush=True)
    print(f"[setup] model_path={args.model_path}", flush=True)

    cohort = read_jsonl(args.cohort_case_index)
    cohort_hadm = [int(r["encounter_id"]) for r in cohort]
    if len(cohort_hadm) != len(set(cohort_hadm)):
        raise SystemExit("cohort has duplicate encounter_id")

    print("[1/8] loading mortality train/test minimal and readmission fallback test minimal", flush=True)
    train_x, train_y, train_meta = docs.load_split_minimal(args.data_root, args.task, "train")
    mort_test_by_hadm = row_by_hadm_from_split_minimal(args.data_root, args.task, "test")
    fallback_test_by_hadm = row_by_hadm_from_split_minimal(args.data_root, args.fallback_task, "test")

    missing_from_mort_test = [h for h in cohort_hadm if h not in mort_test_by_hadm]
    missing_from_fallback = [h for h in missing_from_mort_test if h not in fallback_test_by_hadm]
    if missing_from_fallback:
        raise RuntimeError(f"{len(missing_from_fallback)} cohort hadm missing from both mortality and fallback test; first={missing_from_fallback[:10]}")
    print(
        f"[cohort] n={len(cohort_hadm)} in_mortality_test={len(cohort_hadm)-len(missing_from_mort_test)} "
        f"fallback_from_{args.fallback_task}={len(missing_from_mort_test)}",
        flush=True,
    )

    sample_x_list: list[np.ndarray] = []
    sample_y_list: list[int] = []
    sample_meta: list[dict[str, Any]] = []
    sample_source_index: list[int] = []
    sample_source_task: list[str] = []
    for h in cohort_hadm:
        if h in mort_test_by_hadm:
            idx, emb, y, md = mort_test_by_hadm[h]
            sample_x_list.append(emb)
            sample_y_list.append(y)
            sample_meta.append(dict(md))
            sample_source_index.append(idx)
            sample_source_task.append(args.task)
        else:
            idx, emb, _y, md = fallback_test_by_hadm[h]
            sample_x_list.append(emb)
            sample_y_list.append(0)
            sample_meta.append(dict(md))
            sample_source_index.append(idx)
            sample_source_task.append(args.fallback_task)
    sample_x = np.asarray(sample_x_list, dtype=np.float32)

    print("[2/8] loading MIMIC-IV v2.2 labels for full cohort", flush=True)
    needed_subjects = {int(m["patient_id"]) for m in sample_meta}
    needed_hadm = set(cohort_hadm)
    patients = load_patients(args.mimic_root, needed_subjects)
    admissions = load_admissions(args.mimic_root, needed_hadm)
    if len(admissions) != len(needed_hadm):
        missing = sorted(needed_hadm - set(admissions))
        raise RuntimeError(f"MIMIC v2.2 admissions missing {len(missing)} cohort hadm; first={missing[:10]}")

    print("[3/8] loading LR model and scoring current/train embeddings", flush=True)
    model_obj = dict(np.load(args.model_path))
    train_logits, train_probs = docs.predict_logits_matrix(model_obj, train_x)
    sample_logits, sample_probs = docs.predict_logits_matrix(model_obj, sample_x)

    print("[4/8] computing mortality-train CLMBR cosine top30 neighbors", flush=True)
    train_emb = docs.normalize(train_x)
    sample_emb = docs.normalize(sample_x)
    neighbor_refs: list[list[dict[str, Any]]] = []
    needed_train_hadm: set[int] = set()
    k = min(args.top_k_max, len(train_meta))
    for qv in sample_emb:
        sims = train_emb @ qv
        idx = np.argpartition(-sims, k - 1)[:k]
        idx = idx[np.argsort(-sims[idx])]
        nbs = []
        for rank, ti in enumerate(idx, start=1):
            ti = int(ti)
            needed_train_hadm.add(int(train_meta[ti]["encounter_id"]))
            nbs.append(
                {
                    "rank": rank,
                    "train_index": ti,
                    "similarity": float(sims[ti]),
                    "logit": float(train_logits[ti]),
                    "prob": float(train_probs[ti]),
                }
            )
        neighbor_refs.append(nbs)

    print("[5/8] loading full current rows and mortality train neighbor rows", flush=True)
    current_rows = docs.load_rows_by_hadm(args.data_root, args.task, "test", set(cohort_hadm))
    fallback_rows = docs.load_rows_by_hadm(args.data_root, args.fallback_task, "test", set(missing_from_mort_test))
    full_train_rows = docs.load_rows_by_hadm(args.data_root, args.task, "train", needed_train_hadm)
    if set(full_train_rows) != needed_train_hadm:
        missing = sorted(needed_train_hadm - set(full_train_rows))
        raise RuntimeError(f"missing full train neighbor rows {len(missing)}; first={missing[:10]}")

    sample_rows: list[dict[str, Any]] = []
    for h in cohort_hadm:
        row = current_rows.get(h)
        if row is None:
            row = fallback_rows[h]
            row = json.loads(json.dumps(row))
            md = row.setdefault("metadata", {})
            md["mortality30_current_row_source_task"] = args.fallback_task
        else:
            row = json.loads(json.dumps(row))
            row.setdefault("metadata", {})["mortality30_current_row_source_task"] = args.task
        apply_mortality_label(row, patients, admissions, args.task)
        sample_rows.append(row)

    neighbor_sets: list[list[dict[str, Any]]] = []
    for nbs in neighbor_refs:
        cur = []
        for nb in nbs:
            ti = int(nb["train_index"])
            hadm = int(train_meta[ti]["encounter_id"])
            rec = dict(nb)
            rec["row"] = full_train_rows[hadm]
            cur.append(rec)
        neighbor_sets.append(cur)

    print("[6/8] streaming discharge notes", flush=True)
    needed_note_hadm = set(cohort_hadm) | needed_train_hadm
    notes = docs.stream_notes(args.notes_path, needed_note_hadm, args.note_max_chars)
    missing_notes = sorted(needed_note_hadm - set(notes))
    if missing_notes:
        raise RuntimeError(f"Missing discharge notes for {len(missing_notes)} admissions; first={missing_notes[:10]}")

    print("[7/8] writing docs and case_index", flush=True)
    index_path = args.out_root / "case_index.jsonl"
    with index_path.open("w", encoding="utf-8") as index_out:
        for out_i, (cohort_rec, row, source_idx, source_task, q_logit, q_prob, nbs) in enumerate(
            zip(cohort, sample_rows, sample_source_index, sample_source_task, sample_logits, sample_probs, neighbor_sets),
            start=1,
        ):
            md = docs.meta(row)
            case_dir_name = docs.clean_filename(
                f"index_{out_i:03d}_patient{docs.patient_id(row)}_admission{docs.hadm_id(row)}"
            )
            case_dir = args.out_root / case_dir_name
            out_path = case_dir / "case.md"
            docs.write_case_doc(out_path, row, notes[docs.hadm_id(row)], float(q_logit), float(q_prob), nbs, notes, args)
            rec = {
                "case_number": out_i,
                "readmission2000_case_number": int(cohort_rec["case_number"]),
                "source_test_index": int(source_idx),
                "source_task_for_current_row": source_task,
                "case_dir": str(case_dir),
                "document_path": str(out_path),
                "patient_id": docs.patient_id(row),
                "encounter_id": docs.hadm_id(row),
                "true_outcome": docs.label(row, args.task),
                "clmbr_lr_logit": float(q_logit),
                "clmbr_lr_probability": float(q_prob),
                "admission_time": md.get("admission_time"),
                "discharge_time": md.get("discharge_time"),
                "prediction_time": md.get("prediction_time"),
                "top5": [
                    {
                        "rank": nb["rank"],
                        "train_index": nb["train_index"],
                        "patient_id": docs.patient_id(nb["row"]),
                        "encounter_id": docs.hadm_id(nb["row"]),
                        "similarity": nb["similarity"],
                        "true_outcome": docs.label(nb["row"], args.task),
                        "clmbr_lr_logit": nb["logit"],
                        "clmbr_lr_probability": nb["prob"],
                    }
                    for nb in nbs[:5]
                ],
                "top10": [
                    {
                        "rank": nb["rank"],
                        "train_index": nb["train_index"],
                        "patient_id": docs.patient_id(nb["row"]),
                        "encounter_id": docs.hadm_id(nb["row"]),
                        "similarity": nb["similarity"],
                        "true_outcome": docs.label(nb["row"], args.task),
                        "clmbr_lr_logit": nb["logit"],
                        "clmbr_lr_probability": nb["prob"],
                    }
                    for nb in nbs[:10]
                ],
                "top30": [
                    {
                        "rank": nb["rank"],
                        "train_index": nb["train_index"],
                        "patient_id": docs.patient_id(nb["row"]),
                        "encounter_id": docs.hadm_id(nb["row"]),
                        "similarity": nb["similarity"],
                        "true_outcome": docs.label(nb["row"], args.task),
                        "clmbr_lr_logit": nb["logit"],
                        "clmbr_lr_probability": nb["prob"],
                    }
                    for nb in nbs[:30]
                ],
            }
            index_out.write(json.dumps(rec, ensure_ascii=False) + "\n")

    manifest = {
        "task": args.task,
        "endpoint": "30-day post-discharge mortality",
        "cohort_source": str(args.cohort_case_index),
        "cohort_definition": "same encounter_id order as admissionv4_readmission_test2000_docs",
        "data_root": str(args.data_root),
        "model_path": str(args.model_path),
        "notes_path": str(args.notes_path),
        "out_root": str(args.out_root),
        "case_index": str(index_path),
        "sample_size": len(cohort_hadm),
        "n_from_mortality_test": len(cohort_hadm) - len(missing_from_mort_test),
        "n_from_readmission_fallback": len(missing_from_mort_test),
        "fallback_hadm_ids": missing_from_mort_test,
        "top_k_sets": [5, 10, 30],
        "n_train_rows": len(train_meta),
        "n_unique_notes_loaded": len(notes),
        "lr_variant": "l2_lbfgs_C1_postdischarge_mortality",
        "positive_count": int(sum(docs.label(r, args.task) for r in sample_rows)),
    }
    (args.out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    print("[8/8] done", flush=True)
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
