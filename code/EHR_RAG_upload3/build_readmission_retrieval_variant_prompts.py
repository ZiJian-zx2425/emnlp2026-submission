#!/usr/bin/env python3
from __future__ import annotations

import argparse
import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path("/path/to/project")
VARIANTS = [
    "logit_calibrated",
    "contrastive_pair",
    "llm_select_top20",
    "similar_plus_anti",
]


def meta(row: dict[str, Any]) -> dict[str, Any]:
    return row.get("metadata") or {}


def label(row: dict[str, Any], task: str) -> int:
    return int((row.get("labels") or {}).get(task, 0) or 0)


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def norm_rows(x: np.ndarray) -> np.ndarray:
    return x / (np.linalg.norm(x, axis=1, keepdims=True) + 1e-12)


def clean_doc(doc: str) -> str:
    text = str(doc or "")
    text = re.sub(r"Admission ID:\s*\S+\n?", "", text)
    text = re.sub(r"Patient ID:\s*\S+\n?", "", text)
    text = re.sub(r"Encounter ID:\s*\S+\n?", "", text)
    return text.strip()


def clip_doc(doc: str, max_chars: int) -> str:
    text = clean_doc(doc)
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "\n[truncated]"


def rank01(values: np.ndarray, higher_is_better: bool = True) -> np.ndarray:
    order = np.argsort(values if not higher_is_better else -values)
    ranks = np.empty_like(order, dtype=np.float32)
    ranks[order] = np.arange(len(values), dtype=np.float32)
    if len(values) <= 1:
        return np.ones_like(values, dtype=np.float32)
    return 1.0 - ranks / float(len(values) - 1)


def ref_block(title: str, refs: list[dict[str, Any]], doc_chars: int, include_rank: bool = True) -> str:
    parts: list[str] = [title]
    for i, ref in enumerate(refs, start=1):
        rank_text = f"Original retrieval rank: {ref.get('rank')}\n" if include_rank and ref.get("rank") is not None else ""
        parts += [
            "",
            f"## Reference {i}",
            f"Reference ID: {ref['ref_id']}",
            rank_text.rstrip(),
            f"Known outcome: {ref['outcome']} ({'readmitted' if ref['outcome'] == 1 else 'not readmitted'})",
            f"Relation to target: {ref['relation']}",
            "Structured EHR document:",
            clip_doc(ref["row"].get("history_document", ""), doc_chars),
        ]
    return "\n".join(p for p in parts if p != "")


def evidence_prompt(variant: str, row: dict[str, Any], refs: list[dict[str, Any]], current_doc_chars: int, ref_doc_chars: int) -> str:
    target_doc = clip_doc(row.get("history_document", ""), current_doc_chars)
    common = [
        "# Task",
        "You are preparing grounded reference-patient evidence for 30-day unplanned readmission prediction.",
        "This is NOT the final prediction step. Do not output a probability and do not decide the final risk.",
        "",
        "# Target Patient Structured EHR Document",
        target_doc,
        "",
    ]
    if variant == "logit_calibrated":
        body = [
            "# Reference Patients",
            "These reference patients were selected to be close to the target in both clinical trajectory and hidden CLMBR-LR baseline risk level.",
            ref_block("", refs, ref_doc_chars, include_rank=False),
            "",
            "# Evidence Extraction Rules",
            "List only target-patient evidence that can be grounded in one or more reference patients.",
            "For each item, cite reference IDs and their known outcomes.",
            "Do not add general medical knowledge unless it is directly visible in the target and grounded in a reference trajectory.",
            "",
            "Return strict JSON only:",
            json.dumps(
                {
                    "retrieval_context_for_final_judge": "References are clinically similar and baseline-risk similar to the target.",
                    "reference_set_summary": {"readmitted_references": "<int>", "non_readmitted_references": "<int>"},
                    "evidence_toward_readmission": [
                        {
                            "point": "<target feature>",
                            "grounded_in_reference_patients": [
                                {"reference_id": "<id>", "outcome": 1, "relation_to_target": "clinically similar and baseline-risk similar"}
                            ],
                            "trajectory_link": "<how target matches readmitted references>",
                            "strength": "<0-1>",
                        }
                    ],
                    "evidence_against_readmission": [
                        {
                            "point": "<target feature>",
                            "grounded_in_reference_patients": [
                                {"reference_id": "<id>", "outcome": 0, "relation_to_target": "clinically similar and baseline-risk similar"}
                            ],
                            "trajectory_link": "<how target matches non-readmitted references>",
                            "strength": "<0-1>",
                        }
                    ],
                },
                indent=2,
            ),
        ]
    elif variant == "contrastive_pair":
        pos = [r for r in refs if r["group"] == "positive"]
        neg = [r for r in refs if r["group"] == "negative"]
        body = [
            "# Reference Patients",
            "The reference set is deliberately contrastive: one group contains baseline-risk-matched patients who were readmitted, and the other contains baseline-risk-matched patients who were not readmitted.",
            ref_block("# Readmitted Reference Group", pos, ref_doc_chars, include_rank=False),
            "",
            ref_block("# Non-Readmitted Reference Group", neg, ref_doc_chars, include_rank=False),
            "",
            "# Evidence Extraction Rules",
            "Compare the target against both groups. Identify where the target resembles the readmitted side, where it resembles the non-readmitted side, and which differences are decisive.",
            "Do not output a final probability.",
            "",
            "Return strict JSON only:",
            json.dumps(
                {
                    "retrieval_context_for_final_judge": "References form risk-matched readmitted and non-readmitted contrastive groups.",
                    "matches_to_readmitted_references": [
                        {"point": "<target feature>", "grounded_in_positive_references": ["<id>"], "trajectory_link": "<match>", "strength": "<0-1>"}
                    ],
                    "matches_to_non_readmitted_references": [
                        {"point": "<target feature>", "grounded_in_negative_references": ["<id>"], "trajectory_link": "<match>", "strength": "<0-1>"}
                    ],
                    "decisive_contrasts": [
                        {"point": "<contrast>", "leans": "readmission|no_readmission|uncertain", "reason": "<why>"}
                    ],
                },
                indent=2,
            ),
        ]
    elif variant == "llm_select_top20":
        body = [
            "# Candidate Reference Patients",
            "These 20 candidates were generated algorithmically as potentially relevant reference patients. Your first job is to select up to 5 clinically useful references, then ground evidence only in those selected references.",
            ref_block("", refs, ref_doc_chars, include_rank=True),
            "",
            "# Selection and Evidence Rules",
            "Select references because their clinical trajectory is useful, not merely because they are highly ranked.",
            "Prefer a balanced set of readmitted and non-readmitted references when clinically defensible, but do not force balance if one side has no meaningful match.",
            "After selecting references, extract two-sided grounded evidence. Do not output a final probability.",
            "",
            "Return strict JSON only:",
            json.dumps(
                {
                    "retrieval_context_for_final_judge": "A GPT evidence step selected clinically informative references from a larger algorithmic candidate pool.",
                    "selected_references": [
                        {"reference_id": "<id>", "outcome": "<0-or-1>", "role": "supports_higher|supports_lower|contrastive", "selection_reason": "<why useful>"}
                    ],
                    "grounded_evidence_after_selection": {
                        "evidence_toward_readmission": [
                            {"point": "<target feature>", "grounded_in_selected_refs": ["<id>"], "their_outcome": 1, "trajectory_link": "<match>", "strength": "<0-1>"}
                        ],
                        "evidence_against_readmission": [
                            {"point": "<target feature>", "grounded_in_selected_refs": ["<id>"], "their_outcome": 0, "trajectory_link": "<match>", "strength": "<0-1>"}
                        ],
                    },
                },
                indent=2,
            ),
        ]
    elif variant == "similar_plus_anti":
        sim = [r for r in refs if r["group"] == "similar"]
        anti = [r for r in refs if r["group"] == "contrastive"]
        body = [
            "# Reference Patients",
            "Two kinds of references are provided. The similar pool contains patients close to the target's clinical trajectory. The contrastive pool contains patients with comparable hidden baseline risk but different clinical trajectories.",
            ref_block("# Similar Pool", sim, ref_doc_chars, include_rank=False),
            "",
            ref_block("# Contrastive Pool", anti, ref_doc_chars, include_rank=False),
            "",
            "# Evidence Extraction Rules",
            "Use the similar pool to identify direct evidence. Use the contrastive pool to identify features that distinguish the target from different trajectories at comparable baseline risk.",
            "Do not output a final probability.",
            "",
            "Return strict JSON only:",
            json.dumps(
                {
                    "retrieval_context_for_final_judge": "References include clinically similar patients and baseline-risk-comparable contrastive patients with different trajectories.",
                    "similar_pool_evidence": {
                        "toward_readmission": [
                            {"point": "<target feature>", "grounded_in_similar_references": ["<id>"], "their_outcome": 1, "trajectory_link": "<match>", "strength": "<0-1>"}
                        ],
                        "against_readmission": [
                            {"point": "<target feature>", "grounded_in_similar_references": ["<id>"], "their_outcome": 0, "trajectory_link": "<match>", "strength": "<0-1>"}
                        ],
                    },
                    "contrastive_pool_evidence": {
                        "features_that_make_target_less_like_high_risk_contrastive_cases": [
                            {"point": "<feature absent or weaker in target>", "contrastive_references": ["<id>"], "their_outcome": 1, "meaning": "<why lowers concern>"}
                        ],
                        "features_that_make_target_more_concerning_than_low_risk_contrastive_cases": [
                            {"point": "<feature present or stronger in target>", "contrastive_references": ["<id>"], "their_outcome": 0, "meaning": "<why raises concern>"}
                        ],
                    },
                    "trajectory_positioning": {
                        "target_appears_closer_to": "similar_readmitted|similar_non_readmitted|contrastive_readmitted|contrastive_non_readmitted|uncertain",
                        "reason": "<brief reason>",
                    },
                },
                indent=2,
            ),
        ]
    else:
        raise ValueError(variant)
    return "\n".join(common + body + ["", "Do not include prose outside JSON."])


def final_prompt(variant: str, row: dict[str, Any], evidence: dict[str, Any], current_doc_chars: int) -> str:
    return "\n".join(
        [
            "# Clinical Prediction Task",
            "Estimate 30-day unplanned readmission risk at hospital discharge.",
            "",
            "# Strong Hidden Baseline",
            "A strong CLMBR-LR clinical baseline exists, but its numeric probability is hidden from you.",
            "You must output p_gpt, your own probability for outcome 1, and w, the weight assigned to CLMBR-LR in p_final = w * p_lr + (1 - w) * p_gpt.",
            "Use w close to 1 when the grounded evidence is weak, mixed, or likely already captured by CLMBR-LR.",
            "Use w close to 0 only when the grounded evidence is strong, specific, and gives a clear reason to move away from the baseline.",
            "",
            "# Target Patient Structured EHR Document",
            clip_doc(row.get("history_document", ""), current_doc_chars),
            "",
            "# Retrieval Strategy",
            {
                "logit_calibrated": "The evidence comes from references selected to be close in clinical trajectory and hidden baseline risk level.",
                "contrastive_pair": "The evidence comes from risk-matched readmitted and non-readmitted contrastive reference groups.",
                "llm_select_top20": "The evidence comes from references selected by a prior GPT evidence step from a larger candidate pool.",
                "similar_plus_anti": "The evidence comes from clinically similar references plus baseline-risk-comparable contrastive references with different trajectories.",
            }[variant],
            "",
            "# Grounded Evidence JSON",
            json.dumps(evidence, ensure_ascii=False, indent=2),
            "",
            "# Output",
            'Return strict JSON only: {"p_gpt": <0-1>, "w": <0-1>, "reason": "one concise sentence"}',
            "Do not include any other text.",
        ]
    )


def make_refs(
    *,
    variant: str,
    train: list[dict[str, Any]],
    sims: np.ndarray,
    train_logits: np.ndarray,
    train_labels: np.ndarray,
    q_logit: float,
    top_k: int,
) -> list[dict[str, Any]]:
    ids = np.arange(len(train))
    logit_gap = np.abs(train_logits - q_logit)
    if variant == "logit_calibrated":
        score = 0.5 * rank01(sims, True) + 0.5 * rank01(-logit_gap, True)
        chosen = ids[np.argsort(-score)[:top_k]]
        return [
            {
                "ref_id": f"R{i+1}",
                "row": train[int(j)],
                "train_index": int(j),
                "outcome": int(train_labels[int(j)]),
                "relation": "clinically similar and baseline-risk similar",
                "group": "mixed",
                "rank": None,
            }
            for i, j in enumerate(chosen)
        ]
    if variant == "contrastive_pair":
        risk_pool = ids[np.argsort(logit_gap)[:200]]
        refs: list[dict[str, Any]] = []
        for group_name, outcome, prefix in [("positive", 1, "P"), ("negative", 0, "N")]:
            pool = risk_pool[train_labels[risk_pool] == outcome]
            pool = pool[np.argsort(-sims[pool])[:3]]
            for k, j in enumerate(pool, start=1):
                refs.append(
                    {
                        "ref_id": f"{prefix}{k}",
                        "row": train[int(j)],
                        "train_index": int(j),
                        "outcome": int(outcome),
                        "relation": "baseline-risk matched; selected from outcome-specific contrastive group",
                        "group": group_name,
                        "rank": None,
                    }
                )
        return refs
    if variant == "llm_select_top20":
        chosen = ids[np.argsort(-sims)[:20]]
        return [
            {
                "ref_id": f"C{i+1}",
                "row": train[int(j)],
                "train_index": int(j),
                "outcome": int(train_labels[int(j)]),
                "relation": "algorithmic candidate; GPT should decide whether it is clinically useful",
                "group": "candidate",
                "rank": i + 1,
            }
            for i, j in enumerate(chosen)
        ]
    if variant == "similar_plus_anti":
        sim_ids = ids[np.argsort(-sims)[:5]]
        risk_pool = ids[np.argsort(logit_gap)[:200]]
        anti_candidates = [int(j) for j in risk_pool[np.argsort(sims[risk_pool])] if int(j) not in set(map(int, sim_ids))]
        anti_ids = anti_candidates[:5]
        refs = [
            {
                "ref_id": f"S{i+1}",
                "row": train[int(j)],
                "train_index": int(j),
                "outcome": int(train_labels[int(j)]),
                "relation": "clinically similar to the target",
                "group": "similar",
                "rank": None,
            }
            for i, j in enumerate(sim_ids)
        ]
        refs += [
            {
                "ref_id": f"X{i+1}",
                "row": train[int(j)],
                "train_index": int(j),
                "outcome": int(train_labels[int(j)]),
                "relation": "comparable hidden baseline risk but clinically different trajectory",
                "group": "contrastive",
                "rank": None,
            }
            for i, j in enumerate(anti_ids)
        ]
        return refs
    raise ValueError(variant)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser()
    p.add_argument("--task", default="Readmission30d")
    p.add_argument("--dataset", type=Path, default=ROOT / "results_all/s1_ehrshot/batch_0_19/Readmission30d/dataset_all.jsonl")
    p.add_argument("--lr-cache", type=Path, default=ROOT / "paper/research/analyses/trace/readmission_clmbr_lr_cache/readmission_clmbr_lr_train_cache.npz")
    p.add_argument("--out-root", type=Path, default=ROOT / "paper/research/analyses/readmission_retrieval_variant_evidence_500")
    p.add_argument("--mode", choices=["evidence", "final"], required=True)
    p.add_argument("--variant", choices=VARIANTS, default=None)
    p.add_argument("--evidence-raw", type=Path, default=None)
    p.add_argument("--n-test", type=int, default=500)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--current-doc-chars", type=int, default=5000)
    p.add_argument("--reference-doc-chars", type=int, default=1800)
    return p.parse_args()


def load_base(args: argparse.Namespace):
    rows = [json.loads(line) for line in args.dataset.open() if line.strip()]
    train = [r for r in rows if meta(r).get("split") == "train"]
    test = [r for r in rows if meta(r).get("split") == "test"][: args.n_test]
    cache = np.load(args.lr_cache, allow_pickle=True)
    coef = np.asarray(cache["coef"], dtype=np.float32)
    intercept = float(np.asarray(cache["intercept"]).reshape(-1)[0])
    train_emb = np.asarray([r["history_clmbr_embedding"] for r in train], dtype=np.float32)
    train_emb_norm = norm_rows(train_emb)
    train_logits = train_emb @ coef + intercept
    train_labels = np.asarray([label(r, args.task) for r in train], dtype=int)
    return train, test, coef, intercept, train_emb_norm, train_logits, train_labels


def build_evidence(args: argparse.Namespace) -> None:
    train, test, coef, intercept, train_emb_norm, train_logits, train_labels = load_base(args)
    variants = [args.variant] if args.variant else VARIANTS
    prompt_dir = args.out_root / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    manifest = {
        "experiment": "readmission_retrieval_variant_evidence_500",
        "task": args.task,
        "n_test": len(test),
        "variants": variants,
        "formula": "p_final = w*p_lr + (1-w)*p_gpt",
        "target_p_lr_hidden_from_gpt": True,
    }
    (args.out_root / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    handles = {v: (prompt_dir / f"{v}.evidence_prompts_test500.jsonl").open("w") for v in variants}
    try:
        for qi, row in enumerate(test):
            qemb = np.asarray(row["history_clmbr_embedding"], dtype=np.float32)
            qnorm = qemb / (np.linalg.norm(qemb) + 1e-12)
            sims = train_emb_norm @ qnorm
            q_logit = float(np.dot(coef, qemb) + intercept)
            q_prob = float(sigmoid(q_logit))
            md = meta(row)
            for variant in variants:
                refs = make_refs(
                    variant=variant,
                    train=train,
                    sims=sims,
                    train_logits=train_logits,
                    train_labels=train_labels,
                    q_logit=q_logit,
                    top_k=args.top_k,
                )
                rec = {
                    "experiment": "readmission_retrieval_variant_evidence_500",
                    "stage": "evidence",
                    "variant": variant,
                    "arm": variant,
                    "task": args.task,
                    "split": "test",
                    "index": qi,
                    "patient_id": md.get("patient_id"),
                    "encounter_id": md.get("encounter_id"),
                    "gold": label(row, args.task),
                    "p_lr": q_prob,
                    "logit_lr": q_logit,
                    "reference_ids": [r["ref_id"] for r in refs],
                    "reference_train_idx": [r["train_index"] for r in refs],
                    "reference_outcome": [r["outcome"] for r in refs],
                    "reference_group": [r["group"] for r in refs],
                    "user_prompt": evidence_prompt(
                        variant,
                        row,
                        refs,
                        current_doc_chars=args.current_doc_chars,
                        ref_doc_chars=args.reference_doc_chars,
                    ),
                }
                handles[variant].write(json.dumps(rec, ensure_ascii=False) + "\n")
    finally:
        for h in handles.values():
            h.close()
    print(f"[wrote evidence prompts] {prompt_dir}")


def json_objects(text: str) -> list[dict[str, Any]]:
    objs: list[dict[str, Any]] = []
    stack = 0
    start = None
    in_str = False
    escape = False
    for i, ch in enumerate(text):
        if in_str:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_str = False
            continue
        if ch == '"':
            in_str = True
        elif ch == "{":
            if stack == 0:
                start = i
            stack += 1
        elif ch == "}":
            stack -= 1
            if stack == 0 and start is not None:
                try:
                    obj = json.loads(text[start : i + 1])
                    if isinstance(obj, dict):
                        objs.append(obj)
                except Exception:
                    pass
                start = None
    return objs


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.open() if line.strip()]


def build_final(args: argparse.Namespace) -> None:
    if args.evidence_raw is None:
        raise SystemExit("--evidence-raw required for --mode final")
    _train, test, _coef, _intercept, _train_emb_norm, _train_logits, _train_labels = load_base(args)
    prompt_dir = args.out_root / "prompts"
    prompt_dir.mkdir(parents=True, exist_ok=True)
    variants = [args.variant] if args.variant else VARIANTS
    for variant in variants:
        prompt_meta = {
            int(r["index"]): r
            for r in read_jsonl(prompt_dir / f"{variant}.evidence_prompts_test500.jsonl")
        }
        evidence_by_idx: dict[int, dict[str, Any]] = {}
        for path in sorted((args.evidence_raw / variant).glob("*.jsonl")):
            for rec in read_jsonl(path):
                idx = int(rec["index"])
                parsed = rec.get("parsed")
                if isinstance(parsed, dict):
                    evidence_by_idx[idx] = parsed
        out_path = prompt_dir / f"{variant}.final_prompts_test500.jsonl"
        with out_path.open("w") as out:
            for qi, row in enumerate(test):
                base = prompt_meta[qi]
                evidence = evidence_by_idx.get(qi) or {
                    "retrieval_context_for_final_judge": "Evidence extraction failed; defer to CLMBR-LR unless target document gives clear reason.",
                    "evidence_toward_readmission": [],
                    "evidence_against_readmission": [],
                    "parse_failed": True,
                }
                rec = {
                    **{k: base[k] for k in ["experiment", "task", "split", "index", "patient_id", "encounter_id", "gold", "p_lr", "logit_lr"]},
                    "stage": "final",
                    "variant": variant,
                    "arm": variant,
                    "evidence_parse_ok": qi in evidence_by_idx,
                    "user_prompt": final_prompt(variant, row, evidence, args.current_doc_chars),
                }
                out.write(json.dumps(rec, ensure_ascii=False) + "\n")
        print(f"[wrote final prompts] {out_path} parsed_evidence={len(evidence_by_idx)}/500")


def main() -> None:
    args = parse_args()
    args.out_root.mkdir(parents=True, exist_ok=True)
    if args.mode == "evidence":
        build_evidence(args)
    else:
        build_final(args)


if __name__ == "__main__":
    main()
