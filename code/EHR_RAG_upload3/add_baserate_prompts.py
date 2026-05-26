#!/usr/bin/env python3
"""
Apply base-rate calibration anchor to existing claude_sonnet prompts.

Reads an existing prompts JSONL (already prepared by run_outcome_codex_proba_short
prepare), inserts a base-rate hint into each row's user_prompt, and writes a new
prompts JSONL — typically a 200-row slice for the calibration-anchor experiment.

Usage:
    python add_baserate_prompts.py \
        --in  prompts_val0_0_test0_500.jsonl \
        --out prompts_val0_0_test0_200.jsonl \
        --task Readmission30d \
        --slice 200
"""

import argparse
import json
from pathlib import Path

ANCHORS = {
    "Readmission30d":   (18, "30-day readmission",
                         "imminent re-decompensation"),
    "LongLengthOfStay": (19, "long length of stay (≥7 days)",
                         "an expected prolonged inpatient course"),
    "ICUTransfer":      ( 8, "ICU transfer",
                         "physiological instability requiring ICU-level care"),
}


def build_anchor(pct, outcome_name, high_prob_signal):
    return (
        f"Note on base rate: {outcome_name} occurs in approximately {pct}% of "
        f"patients in this cohort. Most patients — including those with substantial "
        f"comorbidity burden — do not have this outcome. Use a probability above "
        f"0.50 only when you can identify a specific, reliable indicator of "
        f"{high_prob_signal}; the presence of multiple chronic comorbidities by "
        f"itself is not such an indicator."
    )


def rewrite_prompt(user_prompt: str, anchor: str) -> str:
    marker = "After your reasoning, output ONLY valid JSON"
    if marker not in user_prompt:
        return user_prompt
    parts = user_prompt.split(marker, 1)
    return parts[0].rstrip() + "\n\n" + anchor + "\n\n" + marker + parts[1]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in",  dest="input",  required=True, type=Path)
    p.add_argument("--out", dest="output", required=True, type=Path)
    p.add_argument("--task", required=True, choices=list(ANCHORS.keys()))
    p.add_argument("--slice", type=int, default=None,
                   help="If set, take only the first N rows of input (e.g. 200).")
    args = p.parse_args()

    pct, outcome_name, high_prob_signal = ANCHORS[args.task]
    anchor = build_anchor(pct, outcome_name, high_prob_signal)

    args.output.parent.mkdir(parents=True, exist_ok=True)

    n_in, n_out = 0, 0
    with args.input.open() as fin, args.output.open("w") as fout:
        for i, line in enumerate(fin):
            n_in += 1
            if args.slice is not None and i >= args.slice:
                break
            row = json.loads(line)
            row["user_prompt"] = rewrite_prompt(row["user_prompt"], anchor)
            fout.write(json.dumps(row) + "\n")
            n_out += 1

    print(f"[add_baserate_prompts] task={args.task} pct={pct}%")
    print(f"[add_baserate_prompts] read {n_in} → wrote {n_out} rows")
    print(f"[add_baserate_prompts] anchor inserted ({len(anchor)} chars)")
    print(f"[add_baserate_prompts] out: {args.output}")


if __name__ == "__main__":
    main()
