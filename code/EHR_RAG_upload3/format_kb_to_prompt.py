#!/usr/bin/env python3
"""
Inject training-data-derived KB block (+ base-rate anchor) into existing
Claude prompts.

Reads the marginal_features JSON (v1, parsed-text features) and selects:
  - 12 STRONG POSITIVE features (LR+ > 1.65), balanced across 4 types
  - 6 MODERATE POSITIVE features (LR+ 1.22–1.65), balanced
  - 6 STRONG NEGATIVE features (LR+ < 0.61)

These feature stats are computed on the training cohort only (no test/val
leakage). The KB is rendered as a markdown block placed inside `# YOUR TASK`,
following the base-rate anchor and preceding the JSON-output instruction.

Usage:
    python format_kb_to_prompt.py \
        --in-prompts  prompts_val0_0_test0_500.jsonl \
        --out-prompts prompts_val0_0_test0_200.jsonl \
        --features    feature_importance/v1_doctext/marginal_features_train.json \
        --task        Readmission30d \
        --slice       200

The output JSONL preserves the patient identifiers exactly so head-to-head
comparison with the baserate-only and original arms is row-aligned.
"""

import argparse
import json
from pathlib import Path

# ─── Task → display strings (matches base-rate anchor language) ──────────────

TASK_META = {
    "Readmission30d": {
        "outcome_phrase": "30-day readmission",
        "high_signal":    "imminent re-decompensation",
        "weak_examples":  "hypertension, hyperlipidemia, GERD",
    },
    "LongLengthOfStay": {
        "outcome_phrase": "long length of stay (≥7 days)",
        "high_signal":    "an expected prolonged inpatient course",
        "weak_examples":  "hypertension, hyperlipidemia, common comorbidities",
    },
    "ICUTransfer": {
        "outcome_phrase": "ICU transfer",
        "high_signal":    "physiological instability requiring ICU-level care",
        "weak_examples":  "hypertension, hyperlipidemia, common comorbidities",
    },
}


def select_balanced(features, n_keep):
    """Round-robin pick across the 4 feature types to avoid one type dominating."""
    by_type = {"diagnosis": [], "procedure": [], "medication": [], "abn_lab": []}
    for f in features:
        if f["feature_type"] in by_type:
            by_type[f["feature_type"]].append(f)
    out = []
    while len(out) < n_keep:
        added = False
        for t in by_type:
            if by_type[t]:
                out.append(by_type[t].pop(0))
                added = True
                if len(out) >= n_keep:
                    break
        if not added:
            break
    return out


def build_kb_block(features_json: dict, task: str,
                   n_strong_pos=12, n_mod_pos=6, n_neg=6,
                   mode: str = "balanced") -> str:
    """Build the KB markdown block from marginal_features_train.json.

    mode="balanced" (default):
        Pick top-N strong-pos / mod-pos / neg with 4-type round-robin balancing.
        n_strong_pos / n_mod_pos / n_neg control sizes.

    mode="all-strong":
        Take ALL strong-pos (log LR+ > 0.5) and ALL strong-neg (log LR+ < -0.5).
        Drop moderate buckets entirely. No 4-type balancing.
        n_* arguments are ignored.
    """
    feats = features_json["features"]
    base_rate = features_json["base_rate"]
    n_train = features_json["n_train"]
    meta = TASK_META[task]

    strong_pos = sorted([f for f in feats if f["log_lr_plus"] > 0.5],
                        key=lambda x: -x["log_lr_plus"])
    strong_neg_only = sorted([f for f in feats if f["log_lr_plus"] < -0.5],
                             key=lambda x: x["log_lr_plus"])
    mod_pos    = sorted([f for f in feats if 0.2 < f["log_lr_plus"] <= 0.5],
                        key=lambda x: -x["log_lr_plus"])
    neg_combined = sorted([f for f in feats if f["log_lr_plus"] < -0.2],
                          key=lambda x: x["log_lr_plus"])

    if mode == "all-strong":
        top_pos    = strong_pos                          # ALL strong-pos, sorted
        top_modpos = []                                  # drop mod-pos
        top_neg    = strong_neg_only                     # ALL strong-neg, sorted
    else:  # balanced (legacy)
        top_pos    = select_balanced(strong_pos, n_strong_pos)
        top_modpos = select_balanced(mod_pos, n_mod_pos)
        top_neg    = select_balanced(neg_combined, n_neg)

    lines = []
    lines.append(f"## Empirical predictive evidence from training cohort "
                 f"(n={n_train:,}, base rate {base_rate:.0%})")
    lines.append("")
    lines.append(f"The features below were derived by analyzing "
                 f"{meta['outcome_phrase']} outcomes in our training data. "
                 f"Use these as your primary evidence weights when scoring the current patient.")
    lines.append("")
    lines.append(f"**STRONG POSITIVE indicators (LR+ > 1.65 — each substantially "
                 f"raises probability above the {base_rate:.0%} base, {len(top_pos)} features):**")
    for f in top_pos:
        nm = f["feature_name"][:55]
        lines.append(f"  - [{f['feature_type']}] {nm}  "
                     f"(LR+={f['lr_plus']:.1f}, "
                     f"observed rate when present = {f['rate_with_X']:.0%})")
    if top_modpos:
        lines.append("")
        lines.append(f"**MODERATE POSITIVE indicators (LR+ 1.22–1.65 — supportive but not definitive, {len(top_modpos)} features):**")
        for f in top_modpos:
            nm = f["feature_name"][:55]
            lines.append(f"  - [{f['feature_type']}] {nm}  (LR+={f['lr_plus']:.1f})")
    lines.append("")
    lines.append(f"**STRONG NEGATIVE indicators (LR+ < 0.61 — predict NO {meta['outcome_phrase']}, {len(top_neg)} features):**")
    for f in top_neg:
        nm = f["feature_name"][:55]
        lines.append(f"  - [{f['feature_type']}] {nm}  "
                     f"(LR+={f['lr_plus']:.2f}, "
                     f"observed rate when present = {f['rate_with_X']:.0%})")
    lines.append("")
    lines.append(f"**Reasoning instruction**: Match the current patient's diagnoses, "
                 f"procedures, medications, and abnormal labs against the lists above. "
                 f"Generic comorbidities ({meta['weak_examples']}) without one of the "
                 f"strong indicators are weak signals — do NOT raise probability above "
                 f"0.50 based on comorbidity count alone.")
    return "\n".join(lines)


def build_baserate_anchor(features_json: dict, task: str) -> str:
    """The same anchor used in earlier experiments (ensures KB run includes it)."""
    base_rate_pct = int(round(features_json["base_rate"] * 100))
    meta = TASK_META[task]
    return (
        f"Note on base rate: {meta['outcome_phrase']} occurs in approximately "
        f"{base_rate_pct}% of patients in this cohort. Most patients — including "
        f"those with substantial comorbidity burden — do not have this outcome. "
        f"Use a probability above 0.50 only when you can identify a specific, "
        f"reliable indicator of {meta['high_signal']}; the presence of multiple "
        f"chronic comorbidities by itself is not such an indicator."
    )


def rewrite_prompt(user_prompt: str, anchor: str, kb_block: str) -> str:
    """Insert anchor + KB block right before 'After your reasoning, output ONLY...'"""
    marker = "After your reasoning, output ONLY valid JSON"
    if marker not in user_prompt:
        return user_prompt
    head, tail = user_prompt.split(marker, 1)
    insert = anchor + "\n\n" + kb_block + "\n"
    return head.rstrip() + "\n\n" + insert + "\n" + marker + tail


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--in-prompts",  required=True, type=Path)
    p.add_argument("--out-prompts", required=True, type=Path)
    p.add_argument("--features",    required=True, type=Path,
                   help="marginal_features_train.json")
    p.add_argument("--task",        required=True, choices=list(TASK_META.keys()))
    p.add_argument("--slice",       type=int, default=None)
    p.add_argument("--n-strong-pos", type=int, default=12)
    p.add_argument("--n-mod-pos",    type=int, default=6)
    p.add_argument("--n-neg",        type=int, default=6)
    p.add_argument("--mode", choices=["balanced","all-strong"], default="balanced",
                   help="balanced = top-N round-robin (legacy); "
                        "all-strong = ALL strong-pos + ALL strong-neg, no mod-, no balance")
    args = p.parse_args()

    feats_json = json.loads(args.features.read_text())
    anchor   = build_baserate_anchor(feats_json, args.task)
    kb_block = build_kb_block(feats_json, args.task,
                              args.n_strong_pos, args.n_mod_pos, args.n_neg,
                              mode=args.mode)
    print(f"[format_kb] task={args.task}  base_rate={feats_json['base_rate']:.4f}")
    print(f"[format_kb] mode={args.mode}")
    print(f"[format_kb] anchor: {len(anchor)} chars")
    print(f"[format_kb] KB block: {len(kb_block)} chars (~{len(kb_block)//4} tokens)")
    print()
    print("--- KB BLOCK PREVIEW ---")
    print(kb_block[:1500])
    print("...(truncated)" if len(kb_block) > 1500 else "")
    print("---")

    args.out_prompts.parent.mkdir(parents=True, exist_ok=True)
    n_in, n_out, n_sample_show = 0, 0, 0
    with args.in_prompts.open() as fin, args.out_prompts.open("w") as fout:
        for i, line in enumerate(fin):
            n_in += 1
            if args.slice is not None and i >= args.slice:
                break
            row = json.loads(line)
            new_prompt = rewrite_prompt(row["user_prompt"], anchor, kb_block)
            row["user_prompt"] = new_prompt
            if n_sample_show == 0:
                print(f"[format_kb] row 0 prompt length: "
                      f"{len(line)} → after = {len(json.dumps(row))} chars")
                n_sample_show += 1
            fout.write(json.dumps(row) + "\n")
            n_out += 1
    print(f"[format_kb] wrote {n_out}/{n_in} rows to {args.out_prompts}")


if __name__ == "__main__":
    main()
