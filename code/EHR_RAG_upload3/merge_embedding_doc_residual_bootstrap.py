#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
from pathlib import Path


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--out-dir", type=Path, required=True)
    p.add_argument("--num-shards", type=int, required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    rows = []
    fieldnames = None
    missing = []
    for i in range(args.num_shards):
        path = args.out_dir / f"paired_bootstrap_vs_lr.shard_{i}of{args.num_shards}.csv"
        if not path.exists():
            missing.append(str(path))
            continue
        with path.open() as f:
            reader = csv.DictReader(f)
            fieldnames = reader.fieldnames
            rows.extend(reader)
    if missing:
        raise FileNotFoundError("missing shard files: " + "; ".join(missing))
    if not fieldnames:
        raise RuntimeError("no rows to merge")
    out = args.out_dir / "paired_bootstrap_vs_lr.csv"
    with out.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    print(f"[merged] {len(rows)} rows -> {out}")


if __name__ == "__main__":
    main()
