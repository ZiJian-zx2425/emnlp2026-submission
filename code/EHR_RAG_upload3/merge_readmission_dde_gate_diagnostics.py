#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=Path("/path/to/project/paper/research/analyses/readmission_dde_500"))
    p.add_argument("--num-shards", type=int, required=True)
    args = p.parse_args()

    out_dir = args.root / "results"
    rows = []
    fieldnames = None
    missing = []
    for i in range(args.num_shards):
        path = out_dir / f"readmission_dde_gate_error_group_bootstrap.shard_{i}of{args.num_shards}.csv"
        if not path.exists():
            missing.append(str(path))
            continue
        with path.open() as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            rows.extend(reader)
    if missing:
        raise FileNotFoundError("; ".join(missing))
    if not fieldnames:
        raise RuntimeError("no rows to merge")
    out = out_dir / "readmission_dde_gate_error_group_bootstrap.split2000.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[merged] {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
