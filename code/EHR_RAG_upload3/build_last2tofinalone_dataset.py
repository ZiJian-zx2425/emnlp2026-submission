#!/usr/bin/env python3
"""Build admission-v2 last2-to-finalone cohorts.

For each patient, keep exactly the penultimate admission row from the existing
admission-level EHRSHOT-style JSONL datasets. The retained row's existing label
is then interpreted as:

  Readmission30d: whether the final admission occurred within 30 days.
  MortalityNextAdmission: whether the final admission ended in death.

The script streams the large JSONL files twice so it does not need to keep full
records in memory.
"""

from __future__ import annotations

import argparse
import json
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path
from typing import Any


TASKS = ("Readmission30d", "MortalityNextAdmission")
SPLITS = ("train", "val", "test")


@dataclass(frozen=True)
class EncounterRef:
    patient_id: int
    encounter_id: int
    admission_time: str
    discharge_time: str | None
    split: str
    source_batch: str
    source_path: str
    line_number: int


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument(
        "--source-root",
        type=Path,
        default=Path("results_all/s1_ehrshot"),
        help="Root containing batch_0_19 ... batch_50_59 task directories.",
    )
    p.add_argument(
        "--out-root",
        type=Path,
        default=Path("results_all/EMNLP2026_final_dataset_admissionv2_last2tofinalone"),
    )
    p.add_argument(
        "--batches",
        nargs="+",
        default=("batch_0_19", "batch_20_29", "batch_30_39", "batch_40_49", "batch_50_59"),
    )
    p.add_argument("--tasks", nargs="+", default=TASKS, choices=TASKS)
    p.add_argument(
        "--source-file",
        default="dataset_all.jsonl",
        help="Use dataset_all.jsonl by default so train/val/test are rebuilt consistently.",
    )
    return p.parse_args()


def iter_jsonl(path: Path):
    with path.open("r", encoding="utf-8") as f:
        for line_number, line in enumerate(f, 1):
            if not line.strip():
                continue
            yield line_number, json.loads(line)


def get_metadata(record: dict[str, Any]) -> dict[str, Any]:
    metadata = record.get("metadata")
    if not isinstance(metadata, dict):
        raise ValueError("record missing object metadata")
    return metadata


def as_int(value: Any, field: str) -> int:
    if value is None:
        raise ValueError(f"missing {field}")
    return int(value)


def collect_last_two(task: str, source_paths: list[tuple[str, Path]]) -> tuple[dict[int, tuple[EncounterRef, EncounterRef]], dict[str, Any]]:
    by_patient: dict[int, list[EncounterRef]] = defaultdict(list)
    scan_counts: Counter[str] = Counter()
    dropped: Counter[str] = Counter()

    for batch, path in source_paths:
        for line_number, rec in iter_jsonl(path):
            scan_counts["rows_scanned"] += 1
            try:
                meta = get_metadata(rec)
                patient_id = as_int(meta.get("patient_id"), "patient_id")
                encounter_id = as_int(meta.get("encounter_id"), "encounter_id")
                admission_time = str(meta.get("admission_time") or "")
                split = str(meta.get("split") or "")
                if not admission_time:
                    dropped["missing_admission_time"] += 1
                    continue
                if split not in SPLITS:
                    dropped["bad_split"] += 1
                    continue
                by_patient[patient_id].append(
                    EncounterRef(
                        patient_id=patient_id,
                        encounter_id=encounter_id,
                        admission_time=admission_time,
                        discharge_time=meta.get("discharge_time"),
                        split=split,
                        source_batch=batch,
                        source_path=str(path),
                        line_number=line_number,
                    )
                )
            except Exception:
                dropped["malformed_rows"] += 1

    selected: dict[int, tuple[EncounterRef, EncounterRef]] = {}
    patient_counts = Counter()
    duplicate_encounters = 0
    for patient_id, refs in by_patient.items():
        patient_counts["patients_seen"] += 1
        unique: dict[int, EncounterRef] = {}
        for ref in refs:
            if ref.encounter_id in unique:
                duplicate_encounters += 1
                existing = unique[ref.encounter_id]
                if (ref.admission_time, ref.source_batch, ref.line_number) < (
                    existing.admission_time,
                    existing.source_batch,
                    existing.line_number,
                ):
                    unique[ref.encounter_id] = ref
            else:
                unique[ref.encounter_id] = ref
        ordered = sorted(unique.values(), key=lambda r: (r.admission_time, r.encounter_id))
        if len(ordered) < 2:
            patient_counts["patients_excluded_lt2_admissions"] += 1
            continue
        penultimate = ordered[-2]
        final = ordered[-1]
        selected[patient_id] = (penultimate, final)
        patient_counts["patients_selected"] += 1

    summary = {
        "task": task,
        "source_file": source_paths[0][1].name if source_paths else None,
        "scan_counts": dict(scan_counts),
        "dropped": dict(dropped),
        "patient_counts": dict(patient_counts),
        "duplicate_encounter_rows": duplicate_encounters,
    }
    return selected, summary


def add_last2_metadata(record: dict[str, Any], penultimate: EncounterRef, final: EncounterRef) -> dict[str, Any]:
    out = dict(record)
    meta = dict(get_metadata(record))
    meta.update(
        {
            "last2tofinalone_cohort": True,
            "last2tofinalone_role": "penultimate_admission_predicts_final_admission",
            "last2_encounter_id": penultimate.encounter_id,
            "last2_admission_time": penultimate.admission_time,
            "last2_discharge_time": penultimate.discharge_time,
            "final_encounter_id": final.encounter_id,
            "final_admission_time": final.admission_time,
            "final_discharge_time": final.discharge_time,
            "source_batch": penultimate.source_batch,
            "source_path": penultimate.source_path,
            "source_line_number": penultimate.line_number,
        }
    )
    out["metadata"] = meta
    return out


def write_selected(
    task: str,
    source_paths: list[tuple[str, Path]],
    selected: dict[int, tuple[EncounterRef, EncounterRef]],
    out_dir: Path,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = {
        "all": (out_dir / "dataset_all.jsonl").open("w", encoding="utf-8"),
        "raw": (out_dir / "dataset_raw.jsonl").open("w", encoding="utf-8"),
        "train": (out_dir / "dataset_train.jsonl").open("w", encoding="utf-8"),
        "val": (out_dir / "dataset_val.jsonl").open("w", encoding="utf-8"),
        "test": (out_dir / "dataset_test.jsonl").open("w", encoding="utf-8"),
    }
    counts: Counter[str] = Counter()
    label_counts: Counter[str] = Counter()
    selected_pairs = {
        (pair[0].source_path, pair[0].line_number): (patient_id, pair[0], pair[1])
        for patient_id, pair in selected.items()
    }

    try:
        for _batch, path in source_paths:
            for line_number, rec in iter_jsonl(path):
                hit = selected_pairs.get((str(path), line_number))
                if hit is None:
                    continue
                _patient_id, penultimate, final = hit
                enriched = add_last2_metadata(rec, penultimate, final)
                split = str(enriched["metadata"]["split"])
                label = enriched.get("labels", {}).get(task)
                line = json.dumps(enriched, ensure_ascii=False, separators=(",", ":")) + "\n"
                handles["all"].write(line)
                handles["raw"].write(line)
                handles[split].write(line)
                counts["all"] += 1
                counts[split] += 1
                label_counts[str(label)] += 1
    finally:
        for h in handles.values():
            h.close()

    return {"counts": dict(counts), "label_counts": dict(label_counts)}


def main() -> None:
    args = parse_args()
    run_manifest: dict[str, Any] = {
        "dataset_name": "EMNLP2026_final_dataset_admissionv2_last2tofinalone",
        "definition": "one row per patient; keep the penultimate admission row from admission-v2 and use its existing next-admission label against the final admission",
        "source_root": str(args.source_root),
        "batches": list(args.batches),
        "tasks": list(args.tasks),
        "task_manifests": {},
    }

    for task in args.tasks:
        source_paths = []
        for batch in args.batches:
            path = args.source_root / batch / task / args.source_file
            if not path.exists():
                raise FileNotFoundError(path)
            source_paths.append((batch, path))

        selected, collect_summary = collect_last_two(task, source_paths)
        out_dir = args.out_root / task
        write_summary = write_selected(task, source_paths, selected, out_dir)
        manifest = {
            **collect_summary,
            **write_summary,
            "output_dir": str(out_dir),
            "source_paths": [str(p) for _, p in source_paths],
        }
        (out_dir / "dataset_manifest.json").write_text(
            json.dumps(manifest, indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        run_manifest["task_manifests"][task] = manifest
        print(json.dumps({"task": task, **write_summary}, sort_keys=True))

    args.out_root.mkdir(parents=True, exist_ok=True)
    (args.out_root / "dataset_manifest.json").write_text(
        json.dumps(run_manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
