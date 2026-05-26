#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import gzip
import json
import shutil
from collections import Counter, defaultdict
from datetime import datetime, timedelta
from pathlib import Path


ROOT = Path("/path/to/project")
SRC_ROOT = ROOT / "results_all/s1_ehrshot"
OUT_ROOT = ROOT / "results_all/s1_ehrshot_admissiov3"

ADMISSIONS = Path("/path/to/workspace/mimicIV/mimiciv/1.0/core/admissions.csv.gz")
ICUSTAYS = Path("/path/to/workspace/mimicIV/mimiciv/1.0/icu/icustays.csv.gz")
TRANSFERS = Path("/path/to/workspace/mimicIV/mimiciv/1.0/core/transfers.csv.gz")

BATCHES = [
    "batch_0_19",
    "batch_20_29",
    "batch_30_39",
    "batch_40_49",
    "batch_50_59",
]
DATASET_FILES = [
    "dataset_all.jsonl",
    "dataset_raw.jsonl",
    "dataset_train.jsonl",
    "dataset_val.jsonl",
    "dataset_test.jsonl",
]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--array-index", type=int)
    p.add_argument("--batch", choices=BATCHES)
    p.add_argument("--target", choices=["ICUTransfer", "InHospitalMortality"])
    p.add_argument("--src-root", type=Path, default=SRC_ROOT)
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    args = p.parse_args()
    if args.array_index is not None:
        pairs = [(b, "ICUTransfer") for b in BATCHES] + [
            (b, "InHospitalMortality") for b in BATCHES
        ]
        if args.array_index < 0 or args.array_index >= len(pairs):
            raise SystemExit(f"--array-index must be 0..{len(pairs) - 1}")
        args.batch, args.target = pairs[args.array_index]
    if not args.batch or not args.target:
        raise SystemExit("Provide --array-index or both --batch and --target")
    return args


def parse_dt(value) -> datetime | None:
    if value is None:
        return None
    if isinstance(value, datetime):
        return value
    text = str(value).strip()
    if not text or text == "NULL":
        return None
    return datetime.fromisoformat(text.replace("Z", "+00:00"))


def load_admissions() -> dict[int, dict]:
    by_hadm: dict[int, dict] = {}
    with gzip.open(ADMISSIONS, "rt") as f:
        for row in csv.DictReader(f):
            rec = {
                "subject_id": int(row["subject_id"]),
                "hadm_id": int(row["hadm_id"]),
                "admittime": parse_dt(row.get("admittime")),
                "dischtime": parse_dt(row.get("dischtime")),
                "hospital_expire_flag": int(row.get("hospital_expire_flag") or 0),
                "deathtime": parse_dt(row.get("deathtime")),
            }
            by_hadm[rec["hadm_id"]] = rec
    return by_hadm


def load_icu_times() -> dict[int, list[datetime]]:
    by_hadm: dict[int, list[datetime]] = defaultdict(list)
    with gzip.open(ICUSTAYS, "rt") as f:
        for row in csv.DictReader(f):
            hadm = row.get("hadm_id")
            intime = parse_dt(row.get("intime"))
            if hadm and intime is not None:
                by_hadm[int(hadm)].append(intime)
    with gzip.open(TRANSFERS, "rt") as f:
        for row in csv.DictReader(f):
            hadm = row.get("hadm_id")
            intime = parse_dt(row.get("intime"))
            careunit = (row.get("careunit") or "").upper()
            if hadm and intime is not None and "ICU" in careunit:
                by_hadm[int(hadm)].append(intime)
    return {hadm: sorted(set(times)) for hadm, times in by_hadm.items()}


def get_hadm(row: dict) -> int | None:
    try:
        return int((row.get("metadata") or {})["encounter_id"])
    except Exception:
        return None


def icu_label(row: dict, by_hadm: dict[int, dict], icu_times: dict[int, list[datetime]]):
    hadm = get_hadm(row)
    if hadm is None:
        return None, "missing_row_identifier"
    adm = by_hadm.get(hadm)
    if adm is None:
        return None, "missing_hadm"
    admit = adm["admittime"]
    discharge = adm["dischtime"]
    if admit is None or discharge is None:
        return None, "missing_time"
    if discharge < admit:
        return None, "malformed_discharge_before_admission"
    los_days = (discharge - admit).total_seconds() / 86400.0
    if admit.date() == discharge.date() or los_days < 1.0:
        return 0, "excluded_short_stay_retained_as_0"
    prediction_time = admit + timedelta(hours=24)
    hit = any(prediction_time <= t <= discharge for t in icu_times.get(hadm, []))
    return int(hit), "ok_structured_icu_after_prediction" if hit else "ok_no_structured_icu_after_prediction"


def inhospital_mortality_label(row: dict, by_hadm: dict[int, dict]):
    hadm = get_hadm(row)
    if hadm is None:
        return None, "missing_row_identifier"
    adm = by_hadm.get(hadm)
    if adm is None:
        return None, "missing_hadm"
    admit = adm["admittime"]
    discharge = adm["dischtime"]
    death = adm["deathtime"]
    if admit is None or discharge is None:
        return None, "missing_time"
    if discharge < admit:
        return None, "malformed_discharge_before_admission"
    prediction_time = admit + timedelta(hours=24)
    if prediction_time >= discharge:
        return 0, "excluded_short_stay_retained_as_0"
    if death is not None:
        if death <= prediction_time:
            return 0, "death_before_or_at_prediction_retained_as_0"
        return int(death <= discharge), "ok_deathtime_after_prediction"
    if int(adm.get("hospital_expire_flag") or 0) == 1:
        return 1, "ok_hospital_expire_flag_no_deathtime"
    return 0, "ok_survived_current_admission"


def rewrite_file(src: Path, dst: Path, target: str, by_hadm, icu_times) -> dict:
    stats = Counter()
    examples = []
    tmp = dst.with_suffix(dst.suffix + ".tmp")
    dst.parent.mkdir(parents=True, exist_ok=True)
    label_fn = icu_label if target == "ICUTransfer" else inhospital_mortality_label
    source_task = "ICUTransfer" if target == "ICUTransfer" else "LongLengthOfStay"
    with src.open() as fin, tmp.open("w") as fout:
        for line_no, line in enumerate(fin, start=1):
            row = json.loads(line)
            old_label = int((row.get("labels") or {}).get(source_task, 0))
            if target == "ICUTransfer":
                new_label, status = label_fn(row, by_hadm, icu_times)
            else:
                new_label, status = label_fn(row, by_hadm)
            stats["rows"] += 1
            stats[f"status:{status}"] += 1
            stats[f"old_source_label:{old_label}"] += 1
            if new_label is None:
                new_label = old_label
                stats["not_recomputed_kept_source_label"] += 1
            else:
                stats["recomputed"] += 1
            stats[f"new_label:{new_label}"] += 1
            if target == "ICUTransfer" and old_label != new_label:
                stats["label_changed"] += 1
                if len(examples) < 25:
                    md = row.get("metadata") or {}
                    examples.append(
                        {
                            "line": line_no,
                            "patient_id": md.get("patient_id"),
                            "encounter_id": md.get("encounter_id"),
                            "old_label": old_label,
                            "new_label": new_label,
                            "status": status,
                        }
                    )
            row["labels"] = {target: int(new_label)}
            md = row.setdefault("metadata", {})
            md["admissiov3_label_source"] = (
                "mimiciv_1_0_structured_icu_icustays_transfers_admission_plus_24h"
                if target == "ICUTransfer"
                else "mimiciv_1_0_current_admission_inhospital_mortality_after_24h"
            )
            md["admissiov3_label_status"] = status
            md["admissiov3_source_task"] = source_task
            md["admissiov3_source_label"] = old_label
            fout.write(json.dumps(row, separators=(",", ":")) + "\n")
    tmp.replace(dst)
    return {"file": src.name, "stats": dict(stats), "changed_examples": examples}


def write_manifest(src_dir: Path, out_dir: Path, batch: str, target: str, reports: list[dict]) -> None:
    source_manifest = src_dir / "dataset_manifest.json"
    manifest = json.loads(source_manifest.read_text()) if source_manifest.exists() else {}
    manifest.update(
        {
            "task": target,
            "source_dataset": str(src_dir),
            "admissiov3_output": str(out_dir),
            "admissiov3_batch": batch,
            "admissiov3_rule": (
                "ICUTransfer: structured MIMIC-IV ICU stay/transfer intime after admission+24h through discharge."
                if target == "ICUTransfer"
                else "InHospitalMortality: copy LongLengthOfStay cohort/features; label current-admission hospital death after admission+24h."
            ),
            "admissiov3_file_reports": reports,
        }
    )
    (out_dir / "dataset_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")


def main() -> None:
    args = parse_args()
    by_hadm = load_admissions()
    icu_times = load_icu_times() if args.target == "ICUTransfer" else {}
    source_task = "ICUTransfer" if args.target == "ICUTransfer" else "LongLengthOfStay"
    src_dir = args.src_root / args.batch / source_task
    out_dir = args.out_root / args.batch / args.target
    print(f"[admissiov3] batch={args.batch} target={args.target}")
    print(f"[admissiov3] source={src_dir}")
    print(f"[admissiov3] output={out_dir}")
    reports = []
    for name in DATASET_FILES:
        src = src_dir / name
        if src.exists():
            print(f"[admissiov3] rewriting {src} -> {out_dir / name}", flush=True)
            reports.append(rewrite_file(src, out_dir / name, args.target, by_hadm, icu_times))
    aux = src_dir / "lab_code_selected_bounds.parquet"
    if aux.exists():
        shutil.copy2(aux, out_dir / aux.name)
    write_manifest(src_dir, out_dir, args.batch, args.target, reports)
    print(json.dumps({"batch": args.batch, "target": args.target, "reports": reports}, indent=2))


if __name__ == "__main__":
    main()
