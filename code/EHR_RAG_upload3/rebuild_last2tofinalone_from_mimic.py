#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/project")
DEFAULT_SOURCE_ROOT = ROOT / "results_all/s1_ehrshot"
DEFAULT_OUT_ROOT = ROOT / "results_all/EMNLP2026_final_dataset_admissionv2_last2tofinalone_mimic_checked"
DEFAULT_ADMISSIONS = Path("/path/to/workspace/mimicIV/mimiciv/1.0/core/admissions.csv.gz")
BATCHES = ("batch_0_19", "batch_20_29", "batch_30_39", "batch_40_49", "batch_50_59")
TASKS = ("Readmission30d", "MortalityNextAdmission")


def parse_dt(value: Any) -> datetime | None:
    if value is None:
        return None
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text)
    except ValueError:
        return None


def load_mimic_pairs(admissions_path: Path) -> dict[int, dict[str, Any]]:
    by_subject: dict[int, list[dict[str, Any]]] = defaultdict(list)
    with gzip.open(admissions_path, "rt", newline="") as f:
        reader = csv.DictReader(f)
        for row in reader:
            try:
                sid = int(row["subject_id"])
                hadm = int(row["hadm_id"])
            except Exception:
                continue
            admit = parse_dt(row.get("admittime"))
            discharge = parse_dt(row.get("dischtime"))
            if admit is None:
                continue
            by_subject[sid].append(
                {
                    "hadm_id": hadm,
                    "admittime": admit,
                    "dischtime": discharge,
                    "hospital_expire_flag": int(row.get("hospital_expire_flag") or 0),
                    "deathtime": parse_dt(row.get("deathtime")),
                }
            )

    out: dict[int, dict[str, Any]] = {}
    for sid, admissions in by_subject.items():
        ordered = sorted(admissions, key=lambda r: (r["admittime"], r["hadm_id"]))
        if len(ordered) < 2:
            continue
        last2 = ordered[-2]
        final = ordered[-1]
        if last2["dischtime"] is None:
            continue
        delta_days = (final["admittime"] - last2["dischtime"]).total_seconds() / 86400.0
        same_day = final["admittime"].date() == last2["dischtime"].date()
        readmission_30d = int(delta_days >= 0 and not same_day and delta_days <= 30)
        mortality_next = int(
            int(final["hospital_expire_flag"] or 0) == 1 or final["deathtime"] is not None
        )
        out[sid] = {
            "patient_id": sid,
            "last2_hadm_id": int(last2["hadm_id"]),
            "final_hadm_id": int(final["hadm_id"]),
            "last2_admission_time": last2["admittime"].isoformat(sep=" "),
            "last2_discharge_time": last2["dischtime"].isoformat(sep=" "),
            "final_admission_time": final["admittime"].isoformat(sep=" "),
            "final_discharge_time": final["dischtime"].isoformat(sep=" ") if final["dischtime"] else None,
            "final_hospital_death": mortality_next,
            "readmission_delta_days": delta_days,
            "readmission_30d": readmission_30d,
            "mortality_next_admission": mortality_next,
            "n_mimic_admissions": len(ordered),
        }
    return out


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                yield json.loads(line)


def build_needed_index(source_root: Path, base_task: str, needed: set[tuple[int, int]]) -> tuple[dict[tuple[int, int], dict[str, Any]], Counter]:
    index: dict[tuple[int, int], dict[str, Any]] = {}
    counts = Counter()
    for batch in BATCHES:
        path = source_root / batch / base_task / "dataset_all.jsonl"
        for row in iter_jsonl(path):
            counts["rows_scanned"] += 1
            meta = row.get("metadata") or {}
            try:
                key = (int(meta["patient_id"]), int(meta["encounter_id"]))
            except Exception:
                counts["bad_metadata"] += 1
                continue
            if key not in needed:
                continue
            if key not in index:
                index[key] = row
                counts["matched_needed_rows"] += 1
            else:
                counts["duplicate_key_rows"] += 1
            if len(index) >= len(needed):
                break
    counts["unique_index_rows"] = len(index)
    return index, counts


def enrich_row(base_row: dict[str, Any], pair: dict[str, Any], task: str) -> dict[str, Any]:
    row = dict(base_row)
    labels = dict(row.get("labels") or {})
    if task == "Readmission30d":
        labels = {"Readmission30d": int(pair["readmission_30d"])}
    elif task == "MortalityNextAdmission":
        labels = {"MortalityNextAdmission": int(pair["mortality_next_admission"])}
    else:
        raise ValueError(task)
    meta = dict(row.get("metadata") or {})
    meta.update(
        {
            "last2tofinalone_cohort": True,
            "last2tofinalone_source": "mimic_core_admissions_checked",
            "last2tofinalone_role": "mimic_penultimate_admission_predicts_mimic_final_admission",
            "last2_encounter_id": int(pair["last2_hadm_id"]),
            "last2_admission_time": pair["last2_admission_time"],
            "last2_discharge_time": pair["last2_discharge_time"],
            "final_encounter_id": int(pair["final_hadm_id"]),
            "final_admission_time": pair["final_admission_time"],
            "final_discharge_time": pair["final_discharge_time"],
            "final_hospital_death": int(pair["final_hospital_death"]),
            "readmission_delta_days": float(pair["readmission_delta_days"]),
            "n_mimic_admissions": int(pair["n_mimic_admissions"]),
        }
    )
    row["labels"] = labels
    row["metadata"] = meta
    return row


def write_task(task: str, pairs: dict[int, dict[str, Any]], base_index: dict[tuple[int, int], dict[str, Any]], out_root: Path) -> dict[str, Any]:
    out_dir = out_root / task
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = {
        "all": (out_dir / "dataset_all.jsonl").open("w", encoding="utf-8"),
        "raw": (out_dir / "dataset_raw.jsonl").open("w", encoding="utf-8"),
        "train": (out_dir / "dataset_train.jsonl").open("w", encoding="utf-8"),
        "val": (out_dir / "dataset_val.jsonl").open("w", encoding="utf-8"),
        "test": (out_dir / "dataset_test.jsonl").open("w", encoding="utf-8"),
    }
    counts = Counter()
    label_counts = Counter()
    missing_examples = []
    try:
        for sid in sorted(pairs):
            pair = pairs[sid]
            key = (sid, int(pair["last2_hadm_id"]))
            base = base_index.get(key)
            if base is None:
                counts["missing_last2_base_row"] += 1
                if len(missing_examples) < 30:
                    missing_examples.append(pair)
                continue
            row = enrich_row(base, pair, task)
            split = str((row.get("metadata") or {}).get("split"))
            if split not in ("train", "val", "test"):
                counts["bad_split"] += 1
                continue
            y = int(row["labels"][task])
            line = json.dumps(row, ensure_ascii=False, default=str, separators=(",", ":")) + "\n"
            handles["all"].write(line)
            handles["raw"].write(line)
            handles[split].write(line)
            counts["all"] += 1
            counts[split] += 1
            label_counts[str(y)] += 1
    finally:
        for h in handles.values():
            h.close()

    manifest = {
        "task": task,
        "counts": dict(counts),
        "label_counts": dict(label_counts),
        "missing_last2_examples": missing_examples,
        "definition": "MIMIC core admissions defines true penultimate/final admission; admission-v2 row for true penultimate hadm supplies document/events/embedding; labels are recomputed from true final admission.",
    }
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    return manifest


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--source-root", type=Path, default=DEFAULT_SOURCE_ROOT)
    p.add_argument("--out-root", type=Path, default=DEFAULT_OUT_ROOT)
    p.add_argument("--admissions-path", type=Path, default=DEFAULT_ADMISSIONS)
    p.add_argument("--base-task", default="Readmission30d")
    args = p.parse_args()

    args.out_root.mkdir(parents=True, exist_ok=True)
    pairs = load_mimic_pairs(args.admissions_path)
    needed = {(sid, int(pair["last2_hadm_id"])) for sid, pair in pairs.items()}
    base_index, index_counts = build_needed_index(args.source_root, args.base_task, needed)
    task_manifests = {
        task: write_task(task, pairs, base_index, args.out_root) for task in TASKS
    }
    manifest = {
        "dataset_name": args.out_root.name,
        "source_root": str(args.source_root),
        "admissions_path": str(args.admissions_path),
        "base_task_for_features": args.base_task,
        "n_mimic_patients_with_ge2_admissions_and_last2_discharge": len(pairs),
        "base_index_counts": dict(index_counts),
        "task_manifests": task_manifests,
    }
    (args.out_root / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
