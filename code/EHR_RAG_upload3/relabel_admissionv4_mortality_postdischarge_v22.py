#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import os
from collections import Counter, defaultdict
from datetime import datetime
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/project")
DATA_ROOT = ROOT / "results_all/s1_ehrshot_admissionv4"
MIMIC_ROOT = Path("/path/to/workspace/mimicIV/mimiciv/2.2")
OUT_ROOT = ROOT / "paper/research/analyses/admissionv4_mortality_postdischarge_label_audit"
TASK = "MortalityNextAdmission"
BATCHES = [
    "batch_0_19",
    "batch_20_29",
    "batch_30_39",
    "batch_40_49",
    "batch_50_59",
]
SPLITS = ["raw", "all", "train", "val", "test"]
LABEL_SOURCE = "mimiciv_2_2_strict_30d_postdischarge_mortality"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--mimic-root", type=Path, default=MIMIC_ROOT)
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--task", default=TASK)
    p.add_argument("--batches", nargs="+", default=BATCHES)
    p.add_argument("--splits", nargs="+", default=SPLITS)
    p.add_argument("--dry-run", action="store_true")
    return p.parse_args()


def parse_dt(value: str | None) -> datetime | None:
    if not value:
        return None
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d"):
        try:
            return datetime.strptime(value, fmt)
        except ValueError:
            pass
    raise ValueError(f"Unsupported datetime: {value!r}")


def is_hospice(discharge_location: str | None) -> bool:
    return "HOSPICE" in (discharge_location or "").upper()


def is_died_location(discharge_location: str | None) -> bool:
    return (discharge_location or "").upper().strip() == "DIED"


def collect_needed_ids(data_root: Path, task: str, batches: list[str]) -> tuple[set[int], set[int]]:
    subject_ids: set[int] = set()
    hadm_ids: set[int] = set()
    for batch in batches:
        path = data_root / batch / task / "dataset_all.jsonl"
        if not path.exists():
            raise FileNotFoundError(path)
        with path.open() as f:
            for line in f:
                if not line.strip():
                    continue
                row = json.loads(line)
                md = row.get("metadata") or {}
                subject_ids.add(int(md["patient_id"]))
                hadm_ids.add(int(md["encounter_id"]))
    return subject_ids, hadm_ids


def load_patients(mimic_root: Path, needed: set[int]) -> dict[int, datetime | None]:
    path = mimic_root / "hosp/patients.csv.gz"
    out: dict[int, datetime | None] = {}
    with gzip.open(path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            subject_id = int(row["subject_id"])
            if subject_id in needed:
                out[subject_id] = parse_dt(row.get("dod") or None)
    return out


def load_admissions(mimic_root: Path, needed: set[int]) -> dict[int, dict[str, str]]:
    path = mimic_root / "hosp/admissions.csv.gz"
    out: dict[int, dict[str, str]] = {}
    with gzip.open(path, "rt", newline="") as f:
        for row in csv.DictReader(f):
            hadm_id = int(row["hadm_id"])
            if hadm_id in needed:
                out[hadm_id] = row
    return out


def compute_label(
    subject_id: int,
    hadm_id: int,
    patients: dict[int, datetime | None],
    admissions: dict[int, dict[str, str]],
) -> tuple[int, dict[str, Any]]:
    admission = admissions.get(hadm_id)
    if admission is None:
        return 0, {"status": "missing_admission_v2_2"}
    dod = patients.get(subject_id)
    dischtime = parse_dt(admission.get("dischtime") or None)
    deathtime = parse_dt(admission.get("deathtime") or None)
    discharge_location = admission.get("discharge_location") or ""
    hospital_expire_flag = str(admission.get("hospital_expire_flag", "")).strip()
    excluded_hospice = is_hospice(discharge_location)
    excluded_inhospital = (
        deathtime is not None
        or hospital_expire_flag == "1"
        or is_died_location(discharge_location)
    )
    if excluded_hospice:
        return 0, {
            "status": "excluded_hospice",
            "discharge_location": discharge_location,
            "dod": dod.strftime("%Y-%m-%d") if dod else None,
        }
    if excluded_inhospital:
        return 0, {
            "status": "excluded_inhospital_or_died_discharge",
            "discharge_location": discharge_location,
            "hospital_expire_flag": hospital_expire_flag,
            "deathtime": admission.get("deathtime") or None,
            "dod": dod.strftime("%Y-%m-%d") if dod else None,
        }
    days_after_discharge = None
    label = 0
    if dod is not None and dischtime is not None:
        days_after_discharge = (dod.date() - dischtime.date()).days
        label = int(0 <= days_after_discharge <= 30)
    return label, {
        "status": "eligible",
        "dod": dod.strftime("%Y-%m-%d") if dod else None,
        "dischtime": admission.get("dischtime") or None,
        "days_after_discharge": days_after_discharge,
        "discharge_location": discharge_location,
    }


def relabel_file(
    path: Path,
    task: str,
    patients: dict[int, datetime | None],
    admissions: dict[int, dict[str, str]],
    dry_run: bool,
) -> dict[str, Any]:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}")
    counts = Counter()
    status_counts = Counter()
    examples_changed: list[dict[str, Any]] = []
    with path.open() as src, tmp.open("w") as dst:
        for line in src:
            if not line.strip():
                continue
            row = json.loads(line)
            md = row.setdefault("metadata", {})
            labels = row.setdefault("labels", {})
            subject_id = int(md["patient_id"])
            hadm_id = int(md["encounter_id"])
            old_label = int(labels.get(task, 0))
            if "admissionv4_mortality_old_label_before_postdischarge" not in md:
                md["admissionv4_mortality_old_label_before_postdischarge"] = old_label
            new_label, detail = compute_label(subject_id, hadm_id, patients, admissions)
            labels[task] = new_label
            md["admissionv4_mortality_label_source"] = LABEL_SOURCE
            md["admissionv4_mortality_label_status"] = detail["status"]
            md["admissionv4_mortality_days_after_discharge"] = detail.get("days_after_discharge")
            md["admissionv4_mortality_dod_v2_2"] = detail.get("dod")
            md["admissionv4_mortality_discharge_location_v2_2"] = detail.get("discharge_location")

            counts["n"] += 1
            counts["old_pos"] += old_label
            counts["new_pos"] += new_label
            counts["changed"] += int(old_label != new_label)
            status_counts[detail["status"]] += 1
            if old_label != new_label and len(examples_changed) < 20:
                examples_changed.append(
                    {
                        "subject_id": subject_id,
                        "hadm_id": hadm_id,
                        "old_label": old_label,
                        "new_label": new_label,
                        **detail,
                    }
                )
            dst.write(json.dumps(row, separators=(",", ":")) + "\n")
    if dry_run:
        tmp.unlink()
    else:
        os.replace(tmp, path)
    n = max(counts["n"], 1)
    return {
        "path": str(path),
        "n": counts["n"],
        "old_pos": counts["old_pos"],
        "new_pos": counts["new_pos"],
        "old_prev": counts["old_pos"] / n,
        "new_prev": counts["new_pos"] / n,
        "changed": counts["changed"],
        "changed_rate": counts["changed"] / n,
        "status_counts": dict(status_counts),
        "changed_examples": examples_changed,
    }


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    subject_ids, hadm_ids = collect_needed_ids(args.data_root, args.task, args.batches)
    patients = load_patients(args.mimic_root, subject_ids)
    admissions = load_admissions(args.mimic_root, hadm_ids)
    if len(patients) != len(subject_ids):
        raise RuntimeError(f"Matched {len(patients)} of {len(subject_ids)} needed patients")
    if len(admissions) != len(hadm_ids):
        raise RuntimeError(f"Matched {len(admissions)} of {len(hadm_ids)} needed admissions")

    reports: list[dict[str, Any]] = []
    aggregate: dict[str, Counter] = defaultdict(Counter)
    for batch in args.batches:
        for split in args.splits:
            path = args.data_root / batch / args.task / f"dataset_{split}.jsonl"
            if not path.exists():
                raise FileNotFoundError(path)
            report = relabel_file(path, args.task, patients, admissions, args.dry_run)
            report["batch"] = batch
            report["split"] = split
            reports.append(report)
            key = split
            aggregate[key]["n"] += report["n"]
            aggregate[key]["old_pos"] += report["old_pos"]
            aggregate[key]["new_pos"] += report["new_pos"]
            aggregate[key]["changed"] += report["changed"]
            print(json.dumps({k: report[k] for k in ["batch", "split", "n", "old_pos", "new_pos", "changed"]}), flush=True)

    summary = {
        "task": args.task,
        "label_source": LABEL_SOURCE,
        "data_root": str(args.data_root),
        "mimic_root": str(args.mimic_root),
        "dry_run": args.dry_run,
        "matched_subjects": len(patients),
        "matched_admissions": len(admissions),
        "aggregate_by_split": {
            split: {
                "n": int(c["n"]),
                "old_pos": int(c["old_pos"]),
                "new_pos": int(c["new_pos"]),
                "changed": int(c["changed"]),
                "old_prev": float(c["old_pos"] / max(c["n"], 1)),
                "new_prev": float(c["new_pos"] / max(c["n"], 1)),
                "changed_rate": float(c["changed"] / max(c["n"], 1)),
            }
            for split, c in aggregate.items()
        },
        "files": reports,
    }
    suffix = "dryrun" if args.dry_run else "applied"
    out_path = args.out_root / f"relabel_admissionv4_mortality_postdischarge_v22_{suffix}.json"
    out_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(f"[done] wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
