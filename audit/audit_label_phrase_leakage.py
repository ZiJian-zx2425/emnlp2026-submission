#!/usr/bin/env python3
from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import numpy as np


ROOT = Path("/path/to/project")
SUBMISSION = Path("<LOCAL_HOME>/EMNLP2026_handoff_admissionv4_final/final paper submission")
OUT_DIR = SUBMISSION / "final reults"


TASKS = {
    "readmission30": {
        "prompt_path": ROOT
        / "final_result_afterconversation/readmission_step1_test5000_yesterday_route/prompts_variant_b.jsonl",
        "rows_path": ROOT
        / "final_result_afterconversation/readmission_step1_test5000_yesterday_route/results/variant_b_yesterday_route_5000_merged_eval_rows.jsonl",
        "score_key": "p_gpt",
        "method": "VariantB GPT yesterday-route",
        "patterns": {
            "readmission/readmit": r"\b(?:readmi(?:t|ts|tted|tting|ssion|ssions)|re[- ]admi(?:t|ts|tted|tting|ssion|ssions))\b",
            "bounceback": r"\bbounce\s*back\b",
        },
    },
    "mortality30": {
        "prompt_path": ROOT
        / "final_result_afterconversation/mortality30_2000plus_test5000_refined_hidden128_step1/prompts_variant_b.jsonl",
        "rows_path": SUBMISSION / "mortality30_2000plus_test5000_variantb_top5_refined_hidden128_merged5000_rows.jsonl",
        "score_key": "p_gpt",
        "method": "VariantB top5 GPT refined hidden128",
        "patterns": {
            "direct death phrase": r"\b(?:died|deceased|expired)\b|\bdeath within 30 days\b|\b30[- ]day (?:mortality|death)\b",
            "hospice": r"\bhospice\b",
            "comfort measures/care": r"\bcomfort (?:measures|care)\b|\bCMO\b",
        },
    },
}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open(encoding="utf-8") as f:
        return [json.loads(line) for line in f if line.strip()]


def extract_current_discharge_summary(prompt: str) -> str:
    start_marker = "[DISCHARGE SUMMARY]"
    end_marker = "[CLMBR-LR PREDICTION]"
    start = prompt.find(start_marker)
    if start < 0:
        return ""
    start += len(start_marker)
    end = prompt.find(end_marker, start)
    if end < 0:
        end = prompt.find("[SIMILAR PATIENTS]", start)
    if end < 0:
        end = len(prompt)
    return prompt[start:end].strip()


def auc_rank(y: np.ndarray, score: np.ndarray) -> float:
    n_pos = int(y.sum())
    n_neg = int(len(y) - n_pos)
    if n_pos == 0 or n_neg == 0:
        return float("nan")
    order = np.argsort(score)
    ranks = np.empty(len(score), dtype=np.float64)
    i = 0
    while i < len(score):
        j = i + 1
        while j < len(score) and score[order[j]] == score[order[i]]:
            j += 1
        ranks[order[i:j]] = (i + 1 + j) / 2.0
        i = j
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def average_precision(y: np.ndarray, score: np.ndarray) -> float:
    n_pos = int(y.sum())
    if n_pos == 0:
        return float("nan")
    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    ys = y[order]
    tp = np.cumsum(ys)
    group_ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    precision = tp[group_ends] / (group_ends + 1)
    recall = tp[group_ends] / n_pos
    recall_prev = np.r_[0.0, recall[:-1]]
    return float(np.sum((recall - recall_prev) * precision))


def best_f1(y: np.ndarray, score: np.ndarray) -> tuple[float, float, float]:
    n_pos = int(y.sum())
    if n_pos == 0:
        return 0.0, float("nan"), 0.0
    order = np.argsort(-score, kind="mergesort")
    s = score[order]
    ys = y[order]
    tp = np.cumsum(ys)
    group_ends = np.r_[np.flatnonzero(s[:-1] != s[1:]), len(s) - 1]
    pred_pos = group_ends + 1
    tp_at = tp[group_ends]
    fp_at = pred_pos - tp_at
    fn_at = n_pos - tp_at
    denom = 2 * tp_at + fp_at + fn_at
    f1 = np.divide(2 * tp_at, denom, out=np.zeros_like(tp_at, dtype=np.float64), where=denom > 0)
    idx = int(np.argmax(f1))
    return float(f1[idx]), float(s[group_ends[idx]]), float(tp_at[idx] / n_pos)


def metrics(rows: list[dict[str, Any]], score_key: str) -> dict[str, Any]:
    y = np.asarray([int(r["gold"]) for r in rows], dtype=np.int8)
    p = np.asarray([float(r[score_key]) for r in rows], dtype=np.float64)
    f1, thr, recall = best_f1(y, p)
    return {
        "N": int(len(rows)),
        "Pos": int(y.sum()),
        "AUROC": auc_rank(y, p),
        "AUPRC": average_precision(y, p),
        "Brier": float(np.mean((np.clip(p, 0.0, 1.0) - y) ** 2)),
        "BestF1": f1,
        "BestThr": thr,
        "RecallAtBestF1": recall,
    }


def fmt(x: Any) -> str:
    if isinstance(x, float):
        if math.isnan(x):
            return "nan"
        return f"{x:.4f}"
    return str(x)


def main() -> None:
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    payload: dict[str, Any] = {"audit_scope": "target current discharge summary only"}
    md = [
        "# Label Phrase Leakage Audit",
        "",
        "Audit scope: target patient's current discharge summary only, extracted from the main 5000-case prompts before retrieved training-patient evidence. Flagged cases contain one or more pre-specified outcome-related phrases.",
        "",
        "| Task | Method | Original N/Pos | Flagged N/Pos | Filtered N/Pos | AUROC original | AUROC filtered | AUPRC original | AUPRC filtered | Brier original | Brier filtered | BestF1 original | BestF1 filtered |",
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|",
    ]

    for task, cfg in TASKS.items():
        prompts = {int(r["case_number"]): r for r in read_jsonl(cfg["prompt_path"])}
        rows = read_jsonl(cfg["rows_path"])
        compiled = {name: re.compile(pattern, re.IGNORECASE) for name, pattern in cfg["patterns"].items()}
        flagged: dict[int, list[str]] = {}
        note_missing = []
        for case, prompt_row in prompts.items():
            note = extract_current_discharge_summary(prompt_row["user_prompt"])
            if not note:
                note_missing.append(case)
                continue
            hits = [name for name, rgx in compiled.items() if rgx.search(note)]
            if hits:
                flagged[case] = hits
        flag_set = set(flagged)
        filtered_rows = [r for r in rows if int(r["case_number"]) not in flag_set]
        flagged_rows = [r for r in rows if int(r["case_number"]) in flag_set]
        original_m = metrics(rows, cfg["score_key"])
        filtered_m = metrics(filtered_rows, cfg["score_key"])
        hit_counts = {name: sum(name in hits for hits in flagged.values()) for name in compiled}
        task_payload = {
            "method": cfg["method"],
            "prompt_path": str(cfg["prompt_path"]),
            "rows_path": str(cfg["rows_path"]),
            "note_missing_cases": note_missing,
            "patterns": cfg["patterns"],
            "hit_counts": hit_counts,
            "flagged_cases": [{"case_number": k, "hits": v} for k, v in sorted(flagged.items())],
            "flagged_n": len(flagged_rows),
            "flagged_pos": sum(int(r["gold"]) for r in flagged_rows),
            "original_metrics": original_m,
            "filtered_metrics": filtered_m,
        }
        payload[task] = task_payload
        md.append(
            "| {task} | {method} | {on}/{op} | {fn}/{fp} | {n}/{p} | {oa} | {fa} | {opr} | {fpr} | {ob} | {fb} | {of1} | {ff1} |".format(
                task=task,
                method=cfg["method"],
                on=original_m["N"],
                op=original_m["Pos"],
                fn=task_payload["flagged_n"],
                fp=task_payload["flagged_pos"],
                n=filtered_m["N"],
                p=filtered_m["Pos"],
                oa=fmt(original_m["AUROC"]),
                fa=fmt(filtered_m["AUROC"]),
                opr=fmt(original_m["AUPRC"]),
                fpr=fmt(filtered_m["AUPRC"]),
                ob=fmt(original_m["Brier"]),
                fb=fmt(filtered_m["Brier"]),
                of1=fmt(original_m["BestF1"]),
                ff1=fmt(filtered_m["BestF1"]),
            )
        )

    json_path = OUT_DIR / "label_phrase_leakage_audit.json"
    md_path = OUT_DIR / "label_phrase_leakage_audit.md"
    json_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    md_path.write_text("\n".join(md) + "\n", encoding="utf-8")
    print(json.dumps({"json": str(json_path), "md": str(md_path)}, indent=2))


if __name__ == "__main__":
    main()
