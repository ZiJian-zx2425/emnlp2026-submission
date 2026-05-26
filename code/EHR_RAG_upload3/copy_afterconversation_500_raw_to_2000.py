#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path


ROOT = Path("/path/to/project")
SRC = ROOT / "final_result_afterconversation/readmission_step1"
DST = ROOT / "final_result_afterconversation/readmission_step1_test2000"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--src", type=Path, default=SRC)
    p.add_argument("--dst", type=Path, default=DST)
    p.add_argument("--src-shards", type=int, default=50)
    p.add_argument("--dst-shards", type=int, default=200)
    p.add_argument("--batch-size", type=int, default=10)
    return p.parse_args()


def copy_variant(src: Path, dst: Path, variant: str, src_shards: int, dst_shards: int) -> dict[str, int]:
    src_dir = src / f"raw_variant_{variant.lower()}"
    dst_dir = dst / f"raw_variant_{variant.lower()}"
    dst_dir.mkdir(parents=True, exist_ok=True)
    copied = 0
    rows = 0
    for shard in range(src_shards):
        src_path = src_dir / f"raw.shard_{shard}of{src_shards}.jsonl"
        dst_path = dst_dir / f"raw.shard_{shard}of{dst_shards}.jsonl"
        if not src_path.exists():
            raise FileNotFoundError(src_path)
        text = src_path.read_text(encoding="utf-8")
        dst_path.write_text(text, encoding="utf-8")
        copied += 1
        rows += sum(1 for line in text.splitlines() if line.strip())
    return {"copied_shards": copied, "copied_rows": rows}


def main() -> None:
    args = parse_args()
    args.dst.mkdir(parents=True, exist_ok=True)
    report = {
        "src": str(args.src),
        "dst": str(args.dst),
        "src_shards": args.src_shards,
        "dst_shards": args.dst_shards,
        "batch_size": args.batch_size,
        "variant_a": copy_variant(args.src, args.dst, "A", args.src_shards, args.dst_shards),
        "variant_b": copy_variant(args.src, args.dst, "B", args.src_shards, args.dst_shards),
    }
    out = args.dst / "copied_first500_raw_manifest.json"
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2), flush=True)


if __name__ == "__main__":
    main()
