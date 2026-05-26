#!/usr/bin/env python3
from __future__ import annotations
import argparse
from pathlib import Path
from labeler_utils import (
    load_events,
    load_admissions_core,
    build_inpatient_visits,
    labels_new_diagnosis,
    load_code_metadata,
)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--mimic-dir", type=Path, required=True)
    p.add_argument("--code-metadata-path", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--max-shards", type=int, default=None)
    return p.parse_args()


def main():
    args = parse_args()
    events = load_events(args.data_dir, args.max_shards)
    admissions = load_admissions_core(args.mimic_dir, set(events["visit_id"].unique()))
    visits = build_inpatient_visits(events, admissions)
    code_meta = load_code_metadata(args.code_metadata_path)
    out = labels_new_diagnosis(events, visits, code_meta)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    out.to_parquet(args.output, index=False)


if __name__ == "__main__":
    main()
