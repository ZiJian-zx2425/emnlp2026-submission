"""
For each task's dataset_all.jsonl, count per row:
  - Has a Lab measurements section (Abnormal/No reference/Normal lab)?
  - Has a Procedures section?
  - Has a Medications section?
And cross-reference with metadata.los_days to see whether "info-poor"
admissions are mostly very short stays (outpatient-like, < 1 day, < 2 days).
"""
import json
import re
from collections import Counter

EMB = re.compile(r'"history_clmbr_embedding"\s*:\s*\[[^\]]*\]\s*,?\s*')

PATHS = {
    "LongLengthOfStay": "/path/to/project/results_all/s1_ehrshot/batch_0_19/LongLengthOfStay/dataset_all.jsonl",
    "Readmission30d":   "/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d/dataset_all.jsonl",
    "ICUTransfer":      "/path/to/project/results_all/s1_ehrshot/batch_0_19/ICUTransfer/dataset_all.jsonl",
}


def has_section(doc, header):
    """Return True if `header:` line is followed by at least one bullet line."""
    pat = re.escape(header) + r":\n((?:    - |  - ).+\n?)"
    return re.search(pat, doc) is not None


def has_any_lab(doc):
    """Lab section can be Abnormal / No reference / Normal lab measurements."""
    for h in ("Abnormal lab measurements",
              "No reference lab measurements",
              "Normal lab measurements"):
        if has_section(doc, "  " + h):
            return True
    return False


def has_proc(doc):
    return has_section(doc, "  Procedures")


def has_med(doc):
    return has_section(doc, "  Medications")


def has_dx(doc):
    return has_section(doc, "  Diagnoses")


def los_bucket(d):
    if d is None:
        return "unknown"
    if d < 1:
        return "<1 day"
    if d < 2:
        return "1-2 days"
    if d < 7:
        return "2-7 days"
    if d < 14:
        return "7-14 days"
    if d < 30:
        return "14-30 days"
    return "30+ days"


for task, path in PATHS.items():
    print(f"\n{'=' * 70}")
    print(f"=== {task}  ({path}) ===")
    print('=' * 70)
    n = 0
    n_no_lab = 0
    n_no_proc = 0
    n_no_lab_no_proc = 0
    n_only_dx = 0
    n_only_med = 0
    n_truly_empty = 0  # no lab AND no proc AND no med AND no dx
    n_label_pos = 0
    n_label_neg = 0
    bucket_no_info = Counter()  # buckets for no_lab + no_proc rows
    bucket_all = Counter()
    los_no_info = []
    los_all = []
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            line = EMB.sub("", line, 1)
            try:
                r = json.loads(line)
            except json.JSONDecodeError:
                continue
            n += 1
            doc = r.get("history_document", "")
            m = r.get("metadata") or {}
            los = m.get("los_days")
            label = list((r.get("labels") or {}).values())[0] if r.get("labels") else None
            if label == 1:
                n_label_pos += 1
            elif label == 0:
                n_label_neg += 1
            lab = has_any_lab(doc)
            proc = has_proc(doc)
            med = has_med(doc)
            dx = has_dx(doc)
            if not lab:
                n_no_lab += 1
            if not proc:
                n_no_proc += 1
            if not lab and not proc:
                n_no_lab_no_proc += 1
                bucket_no_info[los_bucket(los)] += 1
                if los is not None:
                    los_no_info.append(los)
            bucket_all[los_bucket(los)] += 1
            if los is not None:
                los_all.append(los)
            if (not lab) and (not proc) and (not med) and (not dx):
                n_truly_empty += 1
            if dx and not (lab or proc or med):
                n_only_dx += 1
            if med and not (lab or proc or dx):
                n_only_med += 1

    pct = lambda x: f"{100*x/max(n,1):.1f}%"
    print(f"n_records          = {n:6d}  (positives={n_label_pos}, negatives={n_label_neg})")
    print(f"no Lab section     = {n_no_lab:6d}  ({pct(n_no_lab)})")
    print(f"no Procedures      = {n_no_proc:6d}  ({pct(n_no_proc)})")
    print(f"no Lab AND no Proc = {n_no_lab_no_proc:6d}  ({pct(n_no_lab_no_proc)})  ← potentially info-poor")
    print(f"truly empty (no lab/proc/med/dx) = {n_truly_empty:6d}  ({pct(n_truly_empty)})")
    print(f"only Dx (no lab/proc/med)        = {n_only_dx:6d}  ({pct(n_only_dx)})")
    print(f"only Med (no lab/proc/dx)        = {n_only_med:6d}  ({pct(n_only_med)})")

    print(f"\nlos_days bucket break-down:")
    print(f"  {'bucket':<14s}  {'all':>10s}  {'no-lab+no-proc':>15s}  {'%':>6s}")
    for b in ["<1 day", "1-2 days", "2-7 days", "7-14 days", "14-30 days", "30+ days", "unknown"]:
        a = bucket_all.get(b, 0)
        ni = bucket_no_info.get(b, 0)
        if a == 0 and ni == 0:
            continue
        share = (100 * ni / a) if a else 0.0
        print(f"  {b:<14s}  {a:>10d}  {ni:>15d}  {share:>5.1f}%")

    if los_no_info:
        import numpy as np
        a = np.asarray(los_no_info)
        print(f"\nlos_days for no-lab+no-proc rows: median={np.median(a):.2f}, p25={np.percentile(a,25):.2f}, p75={np.percentile(a,75):.2f}, max={a.max():.2f}")
    if los_all:
        import numpy as np
        a = np.asarray(los_all)
        print(f"los_days for all rows           : median={np.median(a):.2f}, p25={np.percentile(a,25):.2f}, p75={np.percentile(a,75):.2f}, max={a.max():.2f}")
