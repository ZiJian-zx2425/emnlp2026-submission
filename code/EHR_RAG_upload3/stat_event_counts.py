"""
Per-task event-count statistics with multiple exclusion criteria.

For each row in dataset_all.jsonl, parse history_document and count lines under:
  - Lab measurements (Abnormal + No reference + Normal subsections)
  - Procedures
  - Medications
  - Diagnoses

Aggregate by 4 cohorts:
  (A) ALL records
  (B) Excluding same-calendar-day discharge (admit_date == discharge_date)
  (C) Excluding LoS < 12 hours (los_days < 0.5)
  (D) Excluding LoS < 24 hours (los_days < 1.0)

For each cohort report:
  - n records, %% with zero of each event type
  - p25 / p50 / p75 / max event count per type
  - % truly empty (no lab+proc+med+dx)
"""
import json
import re
from datetime import datetime
from collections import Counter
import numpy as np

EMB = re.compile(r'"history_clmbr_embedding"\s*:\s*\[[^\]]*\]\s*,?\s*')

PATHS = {
    "LongLengthOfStay": "/path/to/project/results_all/s1_ehrshot/batch_0_19/LongLengthOfStay/dataset_all.jsonl",
    "Readmission30d":   "/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d/dataset_all.jsonl",
    "ICUTransfer":      "/path/to/project/results_all/s1_ehrshot/batch_0_19/ICUTransfer/dataset_all.jsonl",
}


# Match each "  - <item>" line under a section header; counted within a sliding
# state machine over the history_document.
SECTION_HEADERS = {
    "lab": ["  Abnormal lab measurements:",
            "  No reference lab measurements:",
            "  Normal lab measurements:"],
    "proc": ["  Procedures:"],
    "med":  ["  Medications:"],
    "dx":   ["  Diagnoses:"],
    "other": ["  Other observations:"],
}


def count_events(doc):
    """Walk history_document line by line; track which section we're in;
    count `  - <bullet>` lines per section."""
    counts = {"lab": 0, "proc": 0, "med": 0, "dx": 0, "other": 0}
    cur = None
    for line in doc.split("\n"):
        # Section headers always end with ":" and are 2-space indented.
        # Detect by exact match against known headers.
        matched = False
        for cat, hs in SECTION_HEADERS.items():
            if line.rstrip() in hs:
                cur = cat
                matched = True
                break
        if matched:
            continue
        if line.startswith("  - "):
            if cur is not None:
                counts[cur] += 1
        else:
            # Lines that don't match item or header reset section
            # (e.g., next section header or end of admission block).
            if line.strip() and not line.startswith("    "):
                # fall through; the next iteration may match a new header
                pass
    return counts


def parse_dt(s):
    if s is None:
        return None
    s = str(s).replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f",
                "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            continue
    return None


def aggregate_for(rows, label):
    print(f"\n  --- cohort: {label}  (n = {len(rows)}) ---")
    if not rows:
        print("    (empty)")
        return
    arr = {k: np.asarray([r[k] for r in rows]) for k in ("lab", "proc", "med", "dx", "other")}
    n = len(rows)
    print(f"    n_total = {n}")
    for k in ("lab", "proc", "med", "dx", "other"):
        a = arr[k]
        n_zero = int((a == 0).sum())
        print(
            f"    {k:5s}: zero={n_zero:6d} ({100*n_zero/n:5.1f}%)  "
            f"p25/p50/p75={int(np.percentile(a,25))}/{int(np.percentile(a,50))}/{int(np.percentile(a,75))}  "
            f"max={int(a.max())}"
        )
    truly_empty = sum(
        1 for r in rows
        if r["lab"] == 0 and r["proc"] == 0 and r["med"] == 0 and r["dx"] == 0
    )
    no_lab_no_proc = sum(1 for r in rows if r["lab"] == 0 and r["proc"] == 0)
    print(f"    no Lab + no Proc                  = {no_lab_no_proc} ({100*no_lab_no_proc/n:.1f}%)")
    print(f"    truly empty (no lab/proc/med/dx)  = {truly_empty} ({100*truly_empty/n:.1f}%)")


for task, path in PATHS.items():
    print("\n" + "=" * 78)
    print(f"=== {task}")
    print("=" * 78)
    rows = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            line = EMB.sub("", line, 1)
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            doc = r.get("history_document", "")
            counts = count_events(doc)
            m = r.get("metadata") or {}
            adm = parse_dt(m.get("admission_time"))
            dis = parse_dt(m.get("discharge_time"))
            los = m.get("los_days")
            same_day = (adm is not None and dis is not None
                        and adm.date() == dis.date())
            rows.append({
                **counts,
                "los_days": los if los is not None else 0.0,
                "same_day_discharge": same_day,
            })
    print(f"loaded n_records = {len(rows)}")
    # Cohort A: ALL
    aggregate_for(rows, "(A) ALL records")
    # Cohort B: exclude same-calendar-day discharge
    rows_b = [r for r in rows if not r["same_day_discharge"]]
    aggregate_for(rows_b, "(B) excl. same-calendar-day discharge (admit_date != discharge_date)")
    # Cohort C: los >= 0.5 (12h)
    rows_c = [r for r in rows if r["los_days"] >= 0.5]
    aggregate_for(rows_c, "(C) los_days >= 0.5  (excl. <12h stays)")
    # Cohort D: los >= 1.0 (24h)
    rows_d = [r for r in rows if r["los_days"] >= 1.0]
    aggregate_for(rows_d, "(D) los_days >= 1.0  (excl. <24h stays)")
