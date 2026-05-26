#!/usr/bin/env python3
"""
Fast version: strip out the huge `history_clmbr_embedding` field BEFORE
JSON-parsing each line, so 768-dim floats don't eat all our time.
"""
import json
import re
from datetime import datetime, timedelta
from pathlib import Path
import numpy as np

PATHS = {
    "s1_drop_first (old admission-level)":
        "/path/to/project/results_all/s1_drop_first/batch_0_19/dataset_all.jsonl",
    "s1_ehrshot (admission-level)":
        "/path/to/project/results_all/s1_ehrshot/batch_0_19/LongLengthOfStay/dataset_all.jsonl",
    "s1_ehrshot_patientlevel (current)":
        "/path/to/project/results_all/s1_ehrshot_patientlevel/batch_0_19/LongLengthOfStay/dataset_all.jsonl",
}

# Regex that removes the embedding key + value from the raw JSON.
EMBED_RE = re.compile(r'"history_clmbr_embedding"\s*:\s*\[[^\]]*\]\s*,?\s*')


def parse_ts(s):
    if s is None:
        return None
    s = s.replace("T", " ")
    for fmt in ("%Y-%m-%d %H:%M:%S", "%Y-%m-%d %H:%M:%S.%f",
                "%Y-%m-%d %H:%M", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt)
        except Exception:
            pass
    return None


def iter_rows_fast(path):
    with open(path) as f:
        for line in f:
            if not line.strip():
                continue
            line = EMBED_RE.sub("", line, count=1)
            try:
                yield json.loads(line)
            except json.JSONDecodeError:
                continue


def stat_one(label, path):
    print(f"\n==================== {label} ====================", flush=True)
    print(f"path: {path}", flush=True)

    n_pre, n_admday, n_total_ev = [], [], []
    pre_span_h, full_span_h = [], []
    gap_last_to_pred_h = []
    n_zero_pre = 0
    n_zero_admday = 0
    n_no_events = 0
    has_adm = None

    for r in iter_rows_fast(path):
        if has_adm is None:
            has_adm = "admission_time" in (r.get("metadata") or {})
            print(f"has admission_time in metadata = {has_adm}", flush=True)
        meta = r.get("metadata") or {}
        ev = r.get("history_events") or []
        if has_adm:
            adm = parse_ts(meta.get("admission_time"))
            pt = parse_ts(meta.get("prediction_time"))
        else:
            times0 = [parse_ts(e.get("time")) for e in ev]
            times0 = [t for t in times0 if t is not None]
            if not times0:
                n_no_events += 1
                continue
            pt = max(times0)
            adm = pt - timedelta(hours=24)

        if adm is None or pt is None:
            continue

        pre, admday = [], []
        for e in ev:
            t = parse_ts(e.get("time"))
            if t is None or t > pt:
                continue
            if t < adm:
                pre.append(t)
            else:
                admday.append(t)
        n_pre.append(len(pre))
        n_admday.append(len(admday))
        n_total_ev.append(len(pre) + len(admday))
        if len(pre) == 0:
            n_zero_pre += 1
        if len(admday) == 0:
            n_zero_admday += 1
        if pre:
            pre_span_h.append((adm - min(pre)).total_seconds() / 3600.0)
        else:
            pre_span_h.append(0.0)
        all_times = pre + admday
        if all_times:
            full_span_h.append((pt - min(all_times)).total_seconds() / 3600.0)
            gap_last_to_pred_h.append((pt - max(all_times)).total_seconds() / 3600.0)

    def q(a, p):
        return float(np.percentile(np.asarray(a, dtype=float), p))

    N = len(n_total_ev)
    print(f"rows used = {N} (dropped {n_no_events} with no events)", flush=True)

    print(f"\n[event counts]", flush=True)
    print(f"  pre-admission events (BEFORE admission_time)  p25 / p50 / p75 = "
          f"{q(n_pre,25):.0f} / {q(n_pre,50):.0f} / {q(n_pre,75):.0f}", flush=True)
    print(f"  admission-day events (adm <= t <= pred_time)  p25 / p50 / p75 = "
          f"{q(n_admday,25):.0f} / {q(n_admday,50):.0f} / {q(n_admday,75):.0f}", flush=True)
    print(f"  total events seen by CLMBR (pre + adm-day)    p25 / p50 / p75 = "
          f"{q(n_total_ev,25):.0f} / {q(n_total_ev,50):.0f} / {q(n_total_ev,75):.0f}", flush=True)

    print(f"\n[coverage flags]", flush=True)
    print(f"  rows with ZERO pre-admission events:   "
          f"{n_zero_pre}/{N} = {100.*n_zero_pre/N:5.1f}%   "
          f"(CLMBR sees only admission-day data)", flush=True)
    print(f"  rows with ZERO admission-day events:   "
          f"{n_zero_admday}/{N} = {100.*n_zero_admday/N:5.1f}%   "
          f"(CLMBR sees only pre-history)", flush=True)

    pre_h = np.asarray(pre_span_h)
    print(f"\n[pre-admission span  first_pre_event -> admission_time]", flush=True)
    print(f"  hours  p25 / p50 / p75 = {q(pre_h,25):8.1f} / {q(pre_h,50):8.1f} / {q(pre_h,75):8.1f}", flush=True)
    print(f"  days   p25 / p50 / p75 = {q(pre_h,25)/24:6.1f} / {q(pre_h,50)/24:6.1f} / {q(pre_h,75)/24:6.1f}", flush=True)
    print(f"  % pre-span  < 24h : {100.*np.mean(pre_h<24):5.1f}%", flush=True)
    print(f"  % pre-span  < 30d : {100.*np.mean(pre_h<24*30):5.1f}%", flush=True)
    print(f"  % pre-span >= 1yr : {100.*np.mean(pre_h>=24*365):5.1f}%", flush=True)

    full_h = np.asarray(full_span_h)
    print(f"\n[total CLMBR-input span  first_event -> prediction_time]", flush=True)
    print(f"  hours  p25 / p50 / p75 = {q(full_h,25):8.1f} / {q(full_h,50):8.1f} / {q(full_h,75):8.1f}", flush=True)
    print(f"  days   p25 / p50 / p75 = {q(full_h,25)/24:6.1f} / {q(full_h,50)/24:6.1f} / {q(full_h,75)/24:6.1f}", flush=True)
    print(f"  % total-span < 24h : {100.*np.mean(full_h<24):5.1f}%", flush=True)
    print(f"  % total-span < 30d : {100.*np.mean(full_h<24*30):5.1f}%", flush=True)
    print(f"  % total-span >=1yr : {100.*np.mean(full_h>=24*365):5.1f}%", flush=True)

    if gap_last_to_pred_h:
        gap = np.asarray(gap_last_to_pred_h)
        print(f"\n[gap last_event -> prediction_time]", flush=True)
        print(f"  hours  p25 / p50 / p75 = {q(gap,25):8.3f} / {q(gap,50):8.3f} / {q(gap,75):8.3f}", flush=True)


for label, p in PATHS.items():
    stat_one(label, p)
