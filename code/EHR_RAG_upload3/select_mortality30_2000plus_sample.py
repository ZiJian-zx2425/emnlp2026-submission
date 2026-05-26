#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

import build_final_result_readmission_docs as docs


ROOT = Path("/path/to/project")
DATA_ROOT = ROOT / "results_all/s1_ehrshot_admissionv4"
PREFIX_MANIFEST = ROOT / "final_result/admissionv4_mortality30_test500_docs/manifest.json"
OUT_ROOT = ROOT / "final_result/admissionv4_mortality30_2000plus_docs"
TASK = "MortalityNextAdmission"


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--data-root", type=Path, default=DATA_ROOT)
    p.add_argument("--task", default=TASK)
    p.add_argument("--prefix-manifest", type=Path, default=PREFIX_MANIFEST)
    p.add_argument("--out-root", type=Path, default=OUT_ROOT)
    p.add_argument("--sample-size", type=int, default=2000)
    p.add_argument("--n-resamples", type=int, default=20)
    p.add_argument("--base-seed", type=int, default=2026052100)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)

    _, y_test, _ = docs.load_split_minimal(args.data_root, args.task, "test")
    n_test = int(len(y_test))
    prefix_manifest = json.loads(args.prefix_manifest.read_text())
    prefix = [int(x) for x in prefix_manifest["sample_indices"]]
    if len(prefix) != len(set(prefix)):
        raise SystemExit("prefix manifest has duplicate sample_indices")
    if len(prefix) > args.sample_size:
        raise SystemExit("prefix is larger than requested sample-size")

    prefix_set = set(prefix)
    candidates = np.asarray([i for i in range(n_test) if i not in prefix_set], dtype=np.int64)
    need = args.sample_size - len(prefix)
    if need > len(candidates):
        raise SystemExit(f"need {need} extra rows but only {len(candidates)} candidates")

    attempts = []
    best = None
    prefix_pos = int(y_test[np.asarray(prefix, dtype=np.int64)].sum())
    for j in range(args.n_resamples):
        seed = int(args.base_seed + j)
        rng = np.random.default_rng(seed)
        extra = np.sort(rng.choice(candidates, size=need, replace=False)).astype(np.int64)
        sample = np.concatenate([np.asarray(prefix, dtype=np.int64), extra])
        extra_pos = int(y_test[extra].sum())
        total_pos = int(y_test[sample].sum())
        rec = {
            "attempt": j + 1,
            "seed": seed,
            "prefix_n": len(prefix),
            "prefix_positive": prefix_pos,
            "extra_n": int(len(extra)),
            "extra_positive": extra_pos,
            "sample_size": int(len(sample)),
            "positive_count": total_pos,
            "positive_rate": total_pos / float(len(sample)),
        }
        attempts.append(rec)
        if best is None or (rec["positive_count"], rec["positive_rate"], -rec["seed"]) > (
            best["positive_count"],
            best["positive_rate"],
            -best["seed"],
        ):
            best = rec

    assert best is not None
    chosen_idx = docs.build_sample_indices(
        n_test=n_test,
        sample_size=args.sample_size,
        seed=int(best["seed"]),
        prefix_manifest=args.prefix_manifest,
    )
    if int(y_test[chosen_idx].sum()) != int(best["positive_count"]):
        raise RuntimeError("chosen seed does not reproduce selected positive count")

    manifest = {
        "task": args.task,
        "endpoint": "30-day post-discharge mortality",
        "sample_name": "mortality30_2000plus",
        "sample_construction": (
            "Keep prior mortality30 test500 sample as fixed prefix, then draw "
            "20 random non-overlapping 1500-row extensions and select the one "
            "with the highest positive prevalence."
        ),
        "evaluation_caveat": (
            "This is a prevalence-selected random stress/development sample, "
            "not an unbiased test-set estimate."
        ),
        "data_root": str(args.data_root),
        "prefix_manifest": str(args.prefix_manifest),
        "prefix_sample_size": len(prefix),
        "sample_size": int(args.sample_size),
        "n_test_rows": n_test,
        "n_resamples": int(args.n_resamples),
        "base_seed": int(args.base_seed),
        "selected_seed": int(best["seed"]),
        "selected_attempt": int(best["attempt"]),
        "positive_count": int(best["positive_count"]),
        "positive_rate": float(best["positive_rate"]),
        "prefix_positive_count": prefix_pos,
        "prefix_positive_rate": prefix_pos / float(len(prefix)),
        "extra_positive_count": int(best["extra_positive"]),
        "extra_positive_rate": best["extra_positive"] / float(best["extra_n"]),
        "resample_attempts": attempts,
        "sample_indices": [int(x) for x in chosen_idx.tolist()],
    }
    out = args.out_root / "sample_selection_manifest.json"
    out.write_text(json.dumps(manifest, indent=2) + "\n")
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
