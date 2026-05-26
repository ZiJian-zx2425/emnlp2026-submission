"""
Simulate what LoS/ICU coverage would look like if we extended pred_t from
admission_day_23:59 to admission_time + 24h / 48h / 72h.

For each window:
  - Filter to admissions with los >= window (otherwise discharged early)
  - Count events per visit_id within [admission_time, admission_time + window]
  - Categorize by code prefix (lab/med/dx/proc)
  - Report n, p25/p50/p75 per category, % with no Lab+no Proc

Reads MEDS parquets directly (not the rendered history_document) so we can
look at events BEYOND the existing dataset's pred_t cutoff.
"""
import json
import re
from datetime import datetime
from pathlib import Path

import polars as pl
import numpy as np

EMB = re.compile(r'"history_clmbr_embedding"\s*:\s*\[[^\]]*\]\s*,?\s*')

MEDS_DIR = Path("/path/to/workspace/mimicIV/mimiciv22output/data")
MIMIC_DIR = Path("/path/to/workspace/mimicIV/mimiciv/1.0")
TASK_PATHS = {
    "LongLengthOfStay": "/path/to/project/results_all/s1_ehrshot/batch_0_19/LongLengthOfStay/dataset_all.jsonl",
    # ICU shares the same row set as LoS (same pred_t + same row filter), so we
    # only need to stat once. We'll print under both names in the output.
    "Readmission30d":   "/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d/dataset_all.jsonl",
}


def categorize(code: str) -> str:
    # Lab biochemistry / microbiology
    if code.startswith("LOINC/") or code.startswith("MIMIC_IV_LABITEM/") \
            or code.startswith("MIMIC_IV_MicrobiologyTest/"):
        return "lab"
    # ICU charts / vitals (huge bucket: heart rate, BP, SpO2, ventilator, IO, etc.)
    if code.startswith("MIMIC_IV_ITEM/"):
        return "vital"
    # Outpatient measurement record (height/weight/BP outside ICU, prior admissions)
    if code.startswith("MIMIC_IV_OMR/"):
        return "vital"
    # Medications
    if code.startswith("RxNorm/") or code.startswith("NDC/") \
            or code.startswith("MIMIC_IV_DRUG/") or code.startswith("MIMIC_IV_Drug/"):
        return "med"
    # Diagnoses
    if code.startswith("MIMIC_IV_DX_ICD/") or code.startswith("ICD9CM/") \
            or code.startswith("ICD10CM/") or code.startswith("SNOMED/"):
        return "dx"
    # Procedures
    if code.startswith("MIMIC_IV_PROC_ICD/") or code.startswith("ICD9Proc/") \
            or code.startswith("ICD9PCS/") or code.startswith("ICD10PCS/") \
            or code.startswith("HCPCS/") or code.startswith("HCFA/") \
            or code.startswith("APR/"):
        return "proc"
    return "other"


print("[stat] loading MEDS shards 0-19", flush=True)
shards = sorted(MEDS_DIR.glob("data_*.parquet"))
shards = [s for s in shards if int(s.stem.split("_")[1]) < 20]
print(f"  {len(shards)} shards", flush=True)
meds = pl.concat([pl.read_parquet(p) for p in shards], how="vertical_relaxed")
print(f"  loaded {meds.height} events total", flush=True)

meds = meds.with_columns(
    pl.col("subject_id").cast(pl.Int64, strict=False),
    pl.col("visit_id").cast(pl.Int64, strict=False),
    pl.col("code").cast(pl.Utf8, strict=False),
).filter(
    pl.col("subject_id").is_not_null()
    & pl.col("visit_id").is_not_null()
    & pl.col("code").is_not_null()
)
print(f"  after non-null filter: {meds.height}", flush=True)

# Categorize by code prefix (Python apply since polars regex over many alts is awkward).
codes = meds["code"].to_list()
cats = [categorize(c) for c in codes]
meds = meds.with_columns(pl.Series("category", cats))
print(f"  category distribution:", flush=True)
print(meds.group_by("category").len().sort("len", descending=True), flush=True)

# Time column → datetime
print("[stat] parsing event time", flush=True)
meds = meds.with_columns(
    pl.col("time").cast(pl.Datetime, strict=False).alias("event_dt")
)

# Load admission times
print("[stat] loading admissions.csv.gz", flush=True)
adm_path = MIMIC_DIR / "core" / "admissions.csv.gz"
adm = pl.read_csv(adm_path, infer_schema_length=10000, schema_overrides={"hadm_id": pl.Int64})
adm = adm.select(
    pl.col("hadm_id").alias("visit_id"),
    pl.col("admittime").str.to_datetime("%Y-%m-%d %H:%M:%S", strict=False).alias("admission_time"),
)
print(f"  {adm.height} admissions", flush=True)

# Join + compute hours_from_admit
print("[stat] joining + computing hours_from_admit", flush=True)
meds = meds.join(adm, on="visit_id", how="inner")
meds = meds.with_columns(
    ((pl.col("event_dt") - pl.col("admission_time")).dt.total_seconds() / 3600.0)
    .alias("hours_from_admit")
)
print(f"  {meds.height} events after admission-time join", flush=True)

# Restrict to events within [0, 72h] window upfront — saves a lot of memory
# since most ICU chart events extend through whole stay.
meds = meds.filter((pl.col("hours_from_admit") >= 0) & (pl.col("hours_from_admit") < 72))
print(f"  {meds.height} after 0 <= hours_from_admit < 72", flush=True)
# Drop unneeded columns now that we've computed the window
keep_cols = ["visit_id", "category", "hours_from_admit"]
meds = meds.select(keep_cols)
print(f"  kept columns: {keep_cols}", flush=True)


def load_dataset_eids(path):
    """Return {eid: los_days} for dataset_all.jsonl rows."""
    out = {}
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            line = EMB.sub("", line, 1)
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            m = r.get("metadata") or {}
            eid = m.get("encounter_id")
            los = m.get("los_days")
            if eid is not None:
                out[int(eid)] = float(los) if los is not None else 0.0
    return out


def report_window(meds_filtered, eids_eligible, window_h, label):
    """For the given filtered events + eligible eids, compute event-count
    stats per visit_id grouped by category."""
    if not eids_eligible:
        print(f"  [{label}] no eligible eids")
        return
    df = meds_filtered.filter(pl.col("visit_id").is_in(list(eids_eligible)))
    counts = df.group_by(["visit_id", "category"]).len().rename({"len": "n"})
    pv = counts.pivot(index="visit_id", on="category", values="n", aggregate_function="first")
    pv = pv.fill_null(0)
    seen = set(pv["visit_id"].to_list())
    missing = list(eids_eligible - seen)
    # Add zero rows for eligible visits with no events in window
    if missing:
        # Build zero rows with matching schema: visit_id is Int64, count cols are UInt32 (polars group_by len() default)
        zero_dict = {"visit_id": pl.Series(missing, dtype=pl.Int64)}
        for c in ["lab", "vital", "med", "dx", "proc", "other"]:
            zero_dict[c] = pl.Series([0] * len(missing), dtype=pl.UInt32)
        zero_df = pl.DataFrame(zero_dict)
        # Align columns: pv may be missing some categories
        for c in zero_df.columns:
            if c not in pv.columns:
                pv = pv.with_columns(pl.lit(0).cast(pl.UInt32).alias(c))
        for c in pv.columns:
            if c not in zero_df.columns:
                zero_df = zero_df.with_columns(pl.lit(0).cast(pl.UInt32).alias(c))
        pv = pl.concat([pv, zero_df.select(pv.columns)], how="vertical")
    # Stats
    n = pv.height
    print(f"\n  --- {label}  (n eligible = {n}) ---")
    for cat in ["lab", "vital", "proc", "med", "dx"]:
        if cat not in pv.columns:
            print(f"    {cat:5s}: (no events in any visit)")
            continue
        a = pv[cat].to_numpy()
        n_zero = int((a == 0).sum())
        print(
            f"    {cat:5s}: zero={n_zero:6d} ({100*n_zero/n:5.1f}%)  "
            f"p25/p50/p75={int(np.percentile(a,25))}/{int(np.percentile(a,50))}/{int(np.percentile(a,75))}  "
            f"max={int(a.max())}"
        )
    # no Lab AND no Proc
    lab_arr = pv["lab"].to_numpy() if "lab" in pv.columns else np.zeros(n)
    proc_arr = pv["proc"].to_numpy() if "proc" in pv.columns else np.zeros(n)
    no_lp = int(((lab_arr == 0) & (proc_arr == 0)).sum())
    print(f"    no Lab + no Proc                  = {no_lp} ({100*no_lp/n:.1f}%)")


for task, path in TASK_PATHS.items():
    print(f"\n{'=' * 78}\n=== {task}\n{'=' * 78}", flush=True)
    eid_los = load_dataset_eids(path)
    print(f"  dataset has {len(eid_los)} unique encounter_ids", flush=True)
    eid_set = set(eid_los.keys())
    # Restrict events to this task's eids (all windows)
    meds_task = meds.filter(pl.col("visit_id").is_in(list(eid_set)))
    print(f"  events for these eids: {meds_task.height}", flush=True)

    for window_h in [24, 48, 72]:
        # Filter events within window
        df_win = meds_task.filter(pl.col("hours_from_admit") < window_h)
        # Eligible eids: those whose los >= window (otherwise discharged before window end)
        eligible = {eid for eid, los in eid_los.items() if los * 24 >= window_h}
        report_window(df_win, eligible, window_h,
                      f"window 0-{window_h}h, los >= {window_h}h, n_excluded={len(eid_set)-len(eligible)}")

print("\n[stat] done", flush=True)
