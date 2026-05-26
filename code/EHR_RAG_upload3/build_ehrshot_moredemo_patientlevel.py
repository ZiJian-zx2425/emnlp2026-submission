#!/usr/bin/env python3
from __future__ import annotations
import argparse
import hashlib
import importlib.util
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np
import polars as pl
import pandas as pd

OLD_BUILDER = Path(
    "/path/to/project/code/EHR_RAG_upload2/build_s1_drop_first_visit_moredemo.py"
)
MIMIC_DIR = Path("/path/to/workspace/mimicIV/mimiciv/1.0")
LAB_RANGES = Path(
    "/path/to/workspace/mimicIV/mimiciv22output/meds_lab_reference_ranges.parquet"
)
CODES_PATH = Path(
    "/path/to/workspace/mimicIV/mimiciv22output/metadata/code_all_forall.parquet"
)
TASKS = ["LongLengthOfStay", "Readmission30d", "ICUTransfer"]
ICU_KEYWORDS = ["MICU", "SICU", "CVICU", "CCU", "ICU"]


def load_old_builder():
    spec = importlib.util.spec_from_file_location("old_builder", str(OLD_BUILDER))
    mod = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = mod
    spec.loader.exec_module(mod)
    return mod


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--out-root", type=Path, required=True)
    p.add_argument("--shard-start", type=int, default=0)
    p.add_argument("--shard-end", type=int, default=19)
    p.add_argument("--device", type=str, default="cuda")
    p.add_argument("--lookahead-days", type=int, default=1)
    p.add_argument("--max-patients", type=int, default=None)
    p.add_argument("--tasks", type=str, default=None)
    return p.parse_args()


def assign_split(pid: int) -> str:
    h = int(hashlib.md5(str(pid).encode()).hexdigest(), 16) % 10000
    if h < 8000:
        return "train"
    if h < 9000:
        return "val"
    return "test"


def admission_day_prediction_time(admit):
    return admit.replace(hour=23, minute=59, second=0, microsecond=0)


def discharge_day_prediction_time(discharge):
    return discharge.replace(hour=23, minute=59, second=0, microsecond=0)


def task_prediction_time(task: str, admit, discharge):
    if task == "Readmission30d":
        return discharge_day_prediction_time(discharge)
    return admission_day_prediction_time(admit)


def parse_event_time(value):
    if value is None:
        return None
    if hasattr(value, "date"):
        return value
    text = str(value).strip()
    if not text:
        return None
    try:
        return datetime.fromisoformat(text.replace("Z", "+00:00"))
    except ValueError:
        return None


def build_task_labels(visit_order, visit_bounds, raw_visit_events, admissions_df):
    # admission-level metadata
    adm_map = {int(r["hadm_id"]): r for r in admissions_df.to_dicts()}
    rows = []
    for sid, vids in visit_order.items():
        vids = [int(v) for v in vids]
        for idx, vid in enumerate(vids):
            if vid not in adm_map:
                continue
            adm = adm_map[vid]
            inferred_start, inferred_end = visit_bounds[vid]
            admittime = (
                adm.get("admittime") if adm.get("admittime") is not None else inferred_start
            )
            dischtime = (
                adm["dischtime"] if adm.get("dischtime") is not None else inferred_end
            )
            if admittime is None or dischtime is None:
                continue
            los_days = (dischtime - admittime).total_seconds() / 86400.0
            same_day_discharge = admittime.date() == dischtime.date()
            # long LOS
            long_los = None if same_day_discharge else int(los_days >= 7)
            # readmission30d
            readm = None
            if idx + 1 < len(vids):
                next_vid = vids[idx + 1]
                next_adm = adm_map.get(next_vid)
                next_admittime = (
                    next_adm.get("admittime")
                    if next_adm and next_adm.get("admittime") is not None
                    else (visit_bounds[next_vid][0] if next_vid in visit_bounds else None)
                )
                if next_adm and next_admittime is not None:
                    delta = (next_admittime - dischtime).total_seconds() / 86400.0
                    same_day_readm = next_admittime.date() == dischtime.date()
                    if not same_day_readm:
                        readm = int(delta <= 30)
                else:
                    readm = 0
            else:
                readm = 0
            # icu transfer after admission day
            icu = None
            if not same_day_discharge:
                icu = 0
                for ev in raw_visit_events.get(vid, []):
                    code = str(ev.get("code") or "")
                    source_code = str(ev.get("source_code") or "")
                    t = parse_event_time(ev.get("time"))
                    if t is None:
                        continue
                    if (
                        any(k in f"{code} {source_code}" for k in ICU_KEYWORDS)
                        and t.date() != admittime.date()
                        and t <= dischtime
                    ):
                        icu = 1
                        break
            rows.append(
                {
                    "patient_id": sid,
                    "admission_id": vid,
                    "admission_time": admittime,
                    "discharge_time": dischtime,
                    "los_days": los_days,
                    "long_los": long_los,
                    "readmission_30d": readm,
                    "icu_transfer": icu,
                }
            )
    return rows


def _history_only_before_pred(events, pred_t):
    out = []
    for ev in events:
        t = ev.get("time")
        if t is not None and t <= pred_t:
            out.append(ev)
    return out


def _event_time(ev):
    t = ev.get("time")
    if isinstance(t, str):
        return pd.to_datetime(t)
    return t


def main():
    args = parse_args()
    old = load_old_builder()
    args.out_root.mkdir(parents=True, exist_ok=True)

    shard_paths = old._discover_shards(args.data_dir, args.shard_start, args.shard_end)
    dfs = [old._load_shard(p) for p in shard_paths]
    meds = pl.concat(dfs, how="vertical_relaxed")
    meds = meds.with_columns(
        pl.col("subject_id").cast(pl.Int64, strict=False),
        pl.col("visit_id").cast(pl.Int64, strict=False),
        pl.col("code").cast(pl.Utf8, strict=False),
    ).filter(
        pl.col("subject_id").is_not_null()
        & pl.col("visit_id").is_not_null()
        & pl.col("code").is_not_null()
    )
    raw_meds = meds.with_columns(pl.col("code").alias("source_code"))
    raw_visit_events = old._build_event_maps(raw_meds, {})

    codes_df = old._load_codes_metadata(CODES_PATH)
    code_desc_map = old._build_code_description_map(codes_df)
    parent_map = old._build_parent_code_mapping(codes_df)
    meds = (
        meds.join(parent_map, left_on="code", right_on="source_code", how="inner")
        .rename({"code": "source_code"})
        .with_columns(pl.col("mapped_code").alias("code"))
        .drop("mapped_code")
        .sort(["subject_id", "time"])
    )
    visit_events = old._build_event_maps(meds, code_desc_map)
    source_refs, mapped_refs = old._load_lab_reference_lookups(
        LAB_RANGES, allow_range_intersection=True
    )
    selected_bounds_df = old._build_selected_lab_bounds_table(
        visit_events, code_desc_map, source_refs, mapped_refs
    )
    selected_bounds_df.write_parquet(args.out_root / "lab_code_selected_bounds.parquet")
    visit_bounds = old._visit_bounds(meds)
    visit_order = old._subject_visit_order(meds)
    patient_ids = sorted(visit_order.keys())
    if args.max_patients is not None:
        patient_ids = patient_ids[: args.max_patients]
        visit_order = {sid: visit_order[sid] for sid in patient_ids}
    selected_visit_ids = {int(v) for sid in patient_ids for v in visit_order[sid]}
    mimic_patients_df = old._load_mimic_patients_subset(MIMIC_DIR, set(patient_ids))
    mimic_admissions_df = old._load_mimic_admissions_subset(
        MIMIC_DIR, selected_visit_ids
    )
    gender_map, age_map = old._mimic_patient_demo_maps(mimic_patients_df)
    label_rows = build_task_labels(
        visit_order, visit_bounds, raw_visit_events, mimic_admissions_df
    )
    label_by_visit = {r["admission_id"]: r for r in label_rows}

    model, tokenizer = old._load_embedding_model(
        str(old.DEFAULT_CLMBR_MODEL), args.device
    )
    task_to_field = {
        "LongLengthOfStay": "long_los",
        "Readmission30d": "readmission_30d",
        "ICUTransfer": "icu_transfer",
    }

    task_list = (
        TASKS
        if args.tasks is None
        else [t.strip() for t in args.tasks.split(",") if t.strip()]
    )

    for task in task_list:
        out_dir = args.out_root / task
        out_dir.mkdir(parents=True, exist_ok=True)
        all_f = (out_dir / "dataset_all.jsonl").open("w")
        train_f = (out_dir / "dataset_train.jsonl").open("w")
        val_f = (out_dir / "dataset_val.jsonl").open("w")
        test_f = (out_dir / "dataset_test.jsonl").open("w")
        raw_f = (out_dir / "dataset_raw.jsonl").open("w")
        counts = {"train": 0, "val": 0, "test": 0}
        field = task_to_field[task]
        for sid in patient_ids:
            vids = [int(v) for v in visit_order.get(int(sid), [])]
            if len(vids) < 2:
                continue
            age = gender = race = None
            all_demo_events = []
            for vid in vids:
                all_demo_events.extend(visit_events[vid])
            age, gender, race = old._extract_demographics(all_demo_events)
            if gender is None:
                gender = gender_map.get(int(sid))
            if age is None:
                age = age_map.get(int(sid))
            idx = len(vids) - 2
            vid = vids[idx]
            row = label_by_visit.get(vid)
            if row is None or row[field] is None:
                continue
            pred_t = task_prediction_time(task, row["admission_time"], row["discharge_time"])
            history_events = []
            for hvid in vids[:idx]:
                history_events.extend(visit_events[hvid])
            for ev in history_events:
                ev["time"] = _event_time(ev)
            current_events = [
                ev
                for ev in visit_events[vid]
                if _event_time(ev) is not None
                and _event_time(ev) <= pred_t
                and _event_time(ev) >= row["admission_time"]
            ]
            for ev in current_events:
                ev["time"] = _event_time(ev)
            current_events.sort(key=old._event_sort_key)
            hist_for_embed = list(history_events) + list(current_events)
            hist_for_embed.sort(key=old._event_sort_key)
            first_event_time = (
                hist_for_embed[0]["time"] if hist_for_embed else row["admission_time"]
            )
            demo_events = old._build_demographic_history_events(
                gender=gender, race=race, first_event_time=first_event_time
            )
            hist_for_embed = demo_events + hist_for_embed
            emb = old._compute_history_embedding(
                model, tokenizer, hist_for_embed, device=args.device, pooling="last"
            )
            history_doc = old._build_history_document(
                patient_id=sid,
                encounter_id=vid,
                age=age,
                gender=gender,
                race=race,
                prior_visit_ids=vids[:idx],
                current_events=current_events,
                history_events=hist_for_embed,
                source_refs=source_refs,
                mapped_refs=mapped_refs,
                stay_days=row["los_days"],
            )
            split = assign_split(int(sid))
            rec = {
                "history_clmbr_embedding": emb,
                "history_document": history_doc,
                "history_events": old._slim_events_for_storage(hist_for_embed),
                "labels": {task: int(row[field])},
                "metadata": {
                    "patient_id": int(sid),
                    "encounter_id": int(vid),
                    "split": split,
                    "age": age,
                    "gender": gender,
                    "race": race,
                    "prediction_time": str(pred_t),
                    "admission_time": str(row["admission_time"]),
                    "discharge_time": str(row["discharge_time"]),
                    "los_days": float(row["los_days"]),
                },
            }
            line = json.dumps(rec, default=str) + "\n"
            all_f.write(line)
            raw_f.write(
                json.dumps(
                    {k: v for k, v in rec.items() if k != "history_clmbr_embedding"},
                    default=str,
                )
                + "\n"
            )
            {"train": train_f, "val": val_f, "test": test_f}[split].write(line)
            counts[split] += 1
        for fh in [all_f, train_f, val_f, test_f, raw_f]:
            fh.close()
        (out_dir / "dataset_manifest.json").write_text(
            json.dumps(
                {
                    "task": task,
                    "counts": counts,
                    "shards": [args.shard_start, args.shard_end],
                },
                indent=2,
            )
            + "\n"
        )
        (out_dir / "lab_code_selected_bounds.parquet").write_bytes(
            (args.out_root / "lab_code_selected_bounds.parquet").read_bytes()
        )


if __name__ == "__main__":
    main()
