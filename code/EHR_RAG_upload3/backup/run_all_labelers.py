#!/usr/bin/env python3
from __future__ import annotations
import argparse, subprocess, json, sys
from pathlib import Path
import pandas as pd


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--data-dir", type=Path, required=True)
    p.add_argument("--mimic-dir", type=Path, required=True)
    p.add_argument("--code-metadata-path", type=Path, default=None)
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--max-shards", type=int, default=None)
    return p.parse_args()


def run(cmd):
    subprocess.run(cmd, check=True)


def main():
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    code_root = Path(__file__).resolve().parent
    if args.code_metadata_path is None:
        args.code_metadata_path = (
            args.data_dir.parent / "metadata" / "code_all_forall.parquet"
        )
    mort = args.output_dir / "mortality_labels.parquet"
    los = args.output_dir / "long_los_labels.parquet"
    readm = args.output_dir / "readmission_30d_labels.parquet"
    phen = args.output_dir / "phenotype_labels.parquet"
    common = [
        "--data-dir",
        str(args.data_dir),
        "--mimic-dir",
        str(args.mimic_dir),
        "--max-shards",
        str(args.max_shards or 999999),
    ]
    py = sys.executable
    run([py, str(code_root / "mortality_labeler.py"), *common, "--output", str(mort)])
    run([py, str(code_root / "long_los_labeler.py"), *common, "--output", str(los)])
    run(
        [
            py,
            str(code_root / "readmission_30d_labeler.py"),
            *common,
            "--output",
            str(readm),
        ]
    )
    run(
        [
            py,
            str(code_root / "phenotype_labelers.py"),
            *common,
            "--code-metadata-path",
            str(args.code_metadata_path),
            "--output",
            str(phen),
        ]
    )
    dfs = [
        pd.read_parquet(mort),
        pd.read_parquet(los),
        pd.read_parquet(readm),
        pd.read_parquet(phen),
    ]
    full = pd.concat(dfs, ignore_index=True)
    full.to_parquet(args.output_dir / "labels.parquet", index=False)
    run(
        [
            py,
            str(code_root / "patient_level_filter.py"),
            "--input",
            str(args.output_dir / "labels.parquet"),
            "--output",
            str(args.output_dir / "labels_last_admission.parquet"),
        ]
    )
    summary = {}
    for task, g in full.groupby("task_name"):
        summary[task] = {
            "unique_patients": int(g["patient_id"].nunique()),
            "total_labels": int(len(g)),
            "positive_prevalence": float(g["label"].mean()),
            "mean_labels_per_patient": float(g.groupby("patient_id").size().mean()),
            "median_labels_per_patient": float(g.groupby("patient_id").size().median()),
        }
    (args.output_dir / "analysis.md").write_text(
        "# Labeling summary\n\n```json\n" + json.dumps(summary, indent=2) + "\n```\n"
    )
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
