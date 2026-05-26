#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any


ROOT = Path("/path/to/project")


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "paper/research/analyses/readmission_cgd_twostep_500")
    args = p.parse_args()

    prompts_path = args.root / "prompts/step2_prompts_test500.jsonl"
    prompts = {int(r["index"]): r for r in read_jsonl(prompts_path)}
    raw_by_idx: dict[int, dict[str, Any]] = {}
    for pattern in [
        "step2.raw.shard_*of*.jsonl",
        "step2.repair.raw.shard_*of*.jsonl",
        "step2.repair2.raw.shard_*of*.jsonl",
        "step2.repair3.raw.shard_*of*.jsonl",
    ]:
        for path in sorted((args.root / "raw").glob(pattern)):
            for r in read_jsonl(path):
                raw_by_idx[int(r["index"])] = r

    repair_indices = []
    for idx in sorted(prompts):
        raw = raw_by_idx.get(idx)
        if raw is None or raw.get("parsed") is None:
            repair_indices.append(idx)

    out_path = args.root / "prompts/step2_repair_prompts.jsonl"
    with out_path.open("w") as f:
        for idx in repair_indices:
            f.write(json.dumps(prompts[idx], ensure_ascii=False) + "\n")
    summary = {
        "n_prompts": len(prompts),
        "n_current_raw": len(raw_by_idx),
        "n_repair": len(repair_indices),
        "repair_indices": repair_indices,
        "repair_prompts": str(out_path),
    }
    summary_path = args.root / "prompts/step2_repair_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
