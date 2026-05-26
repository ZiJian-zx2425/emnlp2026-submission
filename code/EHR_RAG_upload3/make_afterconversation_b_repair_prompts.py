#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/project")
SRC_ROOT = ROOT / "final_result_afterconversation/readmission_step1_test2000"
OUT_ROOT = ROOT / "final_result_afterconversation/readmission_step1_test2000_repair_b_account1"


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as f:
        for line in f:
            if line.strip():
                rows.append(json.loads(line))
    return rows


def write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for row in rows:
            f.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--src-root", type=Path, default=SRC_ROOT)
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    bad_cases: set[int] = set()
    for path in sorted((args.src_root / "raw_variant_b").glob("raw.shard_*of200.jsonl")):
        for row in read_jsonl(path):
            if not row.get("parse_ok"):
                bad_cases.add(int(row["case_number"]))

    prompts_by_case = {
        int(row["case_number"]): row for row in read_jsonl(args.src_root / "prompts_variant_b.jsonl")
    }
    missing = sorted(bad_cases - set(prompts_by_case))
    if missing:
        raise RuntimeError(f"Missing prompts for bad cases: {missing[:20]}")

    repair_rows = [prompts_by_case[i] for i in sorted(bad_cases)]
    args.out_root.mkdir(parents=True, exist_ok=True)
    write_jsonl(args.out_root / "prompts_variant_b.jsonl", repair_rows)
    write_jsonl(args.out_root / "bad_case_numbers.jsonl", [{"case_number": i} for i in sorted(bad_cases)])
    manifest = {
        "src_root": str(args.src_root),
        "out_root": str(args.out_root),
        "n_bad_cases": len(repair_rows),
        "bad_case_numbers": sorted(bad_cases),
        "prompts_variant_b": str(args.out_root / "prompts_variant_b.jsonl"),
    }
    (args.out_root / "repair_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2), flush=True)


if __name__ == "__main__":
    main()
