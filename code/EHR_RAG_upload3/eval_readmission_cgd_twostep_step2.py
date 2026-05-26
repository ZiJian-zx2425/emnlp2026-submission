#!/usr/bin/env python3
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, f1_score, log_loss, roc_auc_score
from sklearn.model_selection import StratifiedKFold
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler


ROOT = Path("/path/to/project")
BASE_PROB = {"very_low": 0.10, "low": 0.30, "moderate": 0.50, "high": 0.70, "very_high": 0.90}
VOTE_AUROC = 0.619631820119352
VOTE_AUPRC = 0.25603651828529606
EMEAN_AUROC = 0.6299286018755329
EMEAN_AUPRC = 0.24856615431794488


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open() if line.strip()]


def logit(p: float) -> float:
    p = min(max(float(p), 1e-7), 1 - 1e-7)
    return math.log(p / (1.0 - p))


def sigmoid(x: np.ndarray | float) -> np.ndarray | float:
    return 1.0 / (1.0 + np.exp(-x))


def ci(vals: list[float]) -> tuple[float, float]:
    arr = np.asarray(vals, dtype=float)
    arr = arr[np.isfinite(arr)]
    if len(arr) == 0:
        return float("nan"), float("nan")
    lo, hi = np.percentile(arr, [2.5, 97.5])
    return float(lo), float(hi)


def pearson(x: np.ndarray, y: np.ndarray) -> float:
    if len(x) < 2 or float(np.std(x)) == 0.0 or float(np.std(y)) == 0.0:
        return float("nan")
    return float(np.corrcoef(x, y)[0, 1])


def metrics(y: np.ndarray, s: np.ndarray) -> dict[str, float]:
    p = np.clip(np.asarray(s, dtype=float), 0, 1)
    pred = (p >= 0.5).astype(int)
    return {
        "auroc": float(roc_auc_score(y, p)),
        "auprc": float(average_precision_score(y, p)),
        "brier": float(brier_score_loss(y, p)),
        "f1": float(f1_score(y, pred, zero_division=0)),
    }


def fit_oof_logistic(
    x: np.ndarray,
    y: np.ndarray,
    *,
    seed: int,
    tune_c: bool,
) -> tuple[np.ndarray, list[dict[str, Any]]]:
    outer = StratifiedKFold(n_splits=5, shuffle=True, random_state=seed)
    c_grid = [0.01, 0.03, 0.1, 0.3, 1.0, 3.0, 10.0]
    oof = np.zeros(len(y), dtype=float)
    fold_info: list[dict[str, Any]] = []
    for fold, (tr, te) in enumerate(outer.split(x, y)):
        best_c = 1.0
        if tune_c:
            inner = StratifiedKFold(n_splits=3, shuffle=True, random_state=seed + fold + 100)
            scores = []
            for c in c_grid:
                vals = []
                for itr, iva in inner.split(x[tr], y[tr]):
                    model = make_pipeline(
                        StandardScaler(),
                        LogisticRegression(C=c, penalty="l2", solver="lbfgs", max_iter=2000),
                    )
                    model.fit(x[tr][itr], y[tr][itr])
                    prob = model.predict_proba(x[tr][iva])[:, 1]
                    vals.append(float(log_loss(y[tr][iva], prob, labels=[0, 1])))
                scores.append((float(np.mean(vals)), c))
            best_c = min(scores, key=lambda z: z[0])[1]
        model = make_pipeline(
            StandardScaler(),
            LogisticRegression(C=best_c, penalty="l2", solver="lbfgs", max_iter=2000),
        )
        model.fit(x[tr], y[tr])
        oof[te] = model.predict_proba(x[te])[:, 1]
        fold_info.append({"fold": fold, "train_n": int(len(tr)), "test_n": int(len(te)), "C": best_c})
    return oof, fold_info


def bootstrap_delta_metrics(
    y: np.ndarray,
    score: np.ndarray,
    ref: np.ndarray,
    n_boot: int,
    rng: np.random.Generator,
) -> dict[str, list[float]]:
    vals: dict[str, list[float]] = {"auroc": [], "auprc": [], "brier": [], "f1": []}
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(set(y[idx].tolist())) < 2:
            continue
        m = metrics(y[idx], score[idx])
        r = metrics(y[idx], ref[idx])
        for k in vals:
            vals[k].append(float(m[k] - r[k]))
    return {k: list(ci(v)) for k, v in vals.items()}


def mass(items: list[dict[str, Any]]) -> float:
    total = 0.0
    for item in items:
        try:
            total += float(item.get("trajectory_similarity_strength", 0.0))
        except Exception:
            pass
    return total


def mean_strength(items: list[dict[str, Any]]) -> float:
    vals = []
    for item in items:
        try:
            vals.append(float(item.get("trajectory_similarity_strength", 0.0)))
        except Exception:
            pass
    return float(np.mean(vals)) if vals else 0.0


def direction_correct(direction: str, gold: int) -> bool | None:
    if direction == "higher":
        return bool(gold == 1)
    if direction == "lower":
        return bool(gold == 0)
    return None


def bootstrap_metric(y: np.ndarray, score: np.ndarray, fn, n_boot: int, rng: np.random.Generator) -> tuple[float, list[float]]:
    point = float(fn(y, score))
    vals = []
    n = len(y)
    for _ in range(n_boot):
        idx = rng.integers(0, n, size=n)
        if len(set(y[idx].tolist())) < 2:
            continue
        vals.append(float(fn(y[idx], score[idx])))
    return point, list(ci(vals))


def main() -> None:
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT / "paper/research/analyses/readmission_cgd_twostep_500")
    p.add_argument("--n-bootstrap", type=int, default=5000)
    p.add_argument("--seed", type=int, default=20260519)
    args = p.parse_args()

    prompts = {int(r["index"]): r for r in read_jsonl(args.root / "prompts/step2_prompts_test500.jsonl")}
    step1 = {int(r["index"]): r for r in read_jsonl(args.root / "results/step1_readmission_500.jsonl")}
    raw_by_idx: dict[int, dict[str, Any]] = {}
    for pattern in [
        "step2.raw.shard_*of*.jsonl",
        "step2.repair.raw.shard_*of*.jsonl",
        "step2.repair2.raw.shard_*of*.jsonl",
        "step2.repair3.raw.shard_*of*.jsonl",
        "step2.merged.final.jsonl",
    ]:
        for path in sorted((args.root / "raw").glob(pattern)):
            for r in read_jsonl(path):
                raw_by_idx[int(r["index"])] = r

    rows = []
    parse_counts = {"parsed": 0, "missing": 0, "parse_failed": 0}
    for idx in sorted(prompts):
        p_row = prompts[idx]
        s1 = step1[idx]["step1_json"]
        toward = s1.get("evidence_toward_readmission") or []
        against = s1.get("evidence_against_readmission") or []
        pos_mass = mass(toward)
        neg_mass = mass(against)
        e_sumdiff = pos_mass - neg_mass
        e_norm_diff = e_sumdiff / (pos_mass + neg_mass + 1e-12)
        e_mean_diff = mean_strength(toward) - mean_strength(against)
        raw = raw_by_idx.get(idx)
        parsed = (raw or {}).get("parsed") if raw else None
        if parsed is None:
            parse_counts["missing" if raw is None else "parse_failed"] += 1
            regime = "parse_failed"
            direction = "parse_failed"
            likelihood = "moderate"
            confidence = 0.0
            uncertainty_score = 1.0
            reason = ""
        else:
            parse_counts["parsed"] += 1
            ua = parsed["uncertainty_assessment"]
            rj = parsed["risk_judgment"]
            regime = str(ua["regime"])
            direction = str(rj["direction"])
            likelihood = str(rj["readmission_likelihood"])
            confidence = float(rj["confidence"])
            uncertainty_score = float(rj["uncertainty_score"])
            reason = str(ua.get("reason", ""))
        base_prob = BASE_PROB.get(likelihood, 0.50)
        judgment_score = logit(base_prob)
        dc = direction_correct(direction, int(p_row["gold"]))
        neighbor_outcome = [int(x) for x in p_row["neighbor_outcome"]]
        rows.append(
            {
                "index": idx,
                "patient_id": p_row.get("patient_id"),
                "encounter_id": p_row.get("encounter_id"),
                "gold": int(p_row["gold"]),
                "p_lr": float(p_row["p_lr"]),
                "logit_lr": float(p_row["logit_lr"]),
                "similar_vote": float(np.mean(neighbor_outcome)),
                "pos_mass": pos_mass,
                "neg_mass": neg_mass,
                "e_sumdiff": e_sumdiff,
                "e_norm_diff": e_norm_diff,
                "e_mean_diff": e_mean_diff,
                "n_toward": len(toward),
                "n_against": len(against),
                "regime": regime,
                "readmission_likelihood": likelihood,
                "direction": direction,
                "judgment_score": judgment_score,
                "judgment_prob_fixed": base_prob,
                "confidence": confidence,
                "uncertainty_score": uncertainty_score,
                "direction_correct": "" if dc is None else int(dc),
                "reason": reason,
                "parse_status": "parsed" if parsed is not None else ("missing" if raw is None else "parse_failed"),
            }
        )

    parsed_rows = [r for r in rows if r["parse_status"] == "parsed"]
    y = np.asarray([r["gold"] for r in parsed_rows], dtype=int)
    judgment_score = np.asarray([r["judgment_score"] for r in parsed_rows], dtype=float)
    judgment_prob = np.asarray([r["judgment_prob_fixed"] for r in parsed_rows], dtype=float)
    e_mean = np.asarray([r["e_mean_diff"] for r in parsed_rows], dtype=float)
    vote = np.asarray([r["similar_vote"] for r in parsed_rows], dtype=float)
    p_lr = np.asarray([r["p_lr"] for r in parsed_rows], dtype=float)
    uncertainty = np.asarray([r["uncertainty_score"] for r in parsed_rows], dtype=float)
    confidence = np.asarray([r["confidence"] for r in parsed_rows], dtype=float)
    non_uncertain_mask = np.asarray([r["regime"] != "genuinely_uncertain" for r in parsed_rows], dtype=bool)
    rng = np.random.default_rng(args.seed)
    n = len(parsed_rows)

    def auroc_fn(a, b): return roc_auc_score(a, b)
    def auprc_fn(a, b): return average_precision_score(a, b)

    judgment_auroc, judgment_auroc_ci = bootstrap_metric(y, judgment_score, auroc_fn, args.n_bootstrap, rng)
    judgment_auprc, judgment_auprc_ci = bootstrap_metric(y, judgment_score, auprc_fn, args.n_bootstrap, rng)
    e_auroc, e_auroc_ci = bootstrap_metric(y, e_mean, auroc_fn, args.n_bootstrap, rng)
    e_auprc, e_auprc_ci = bootstrap_metric(y, e_mean, auprc_fn, args.n_bootstrap, rng)
    vote_auroc, vote_auroc_ci = bootstrap_metric(y, vote, auroc_fn, args.n_bootstrap, rng)
    vote_auprc, vote_auprc_ci = bootstrap_metric(y, vote, auprc_fn, args.n_bootstrap, rng)

    nonunc_summary: dict[str, Any]
    if int(non_uncertain_mask.sum()) > 1 and len(set(y[non_uncertain_mask].tolist())) > 1:
        y_nu = y[non_uncertain_mask]
        js_nu = judgment_score[non_uncertain_mask]
        nonunc_summary = {
            "n": int(non_uncertain_mask.sum()),
            "pos": int(y_nu.sum()),
            "auroc": float(roc_auc_score(y_nu, js_nu)),
            "auprc": float(average_precision_score(y_nu, js_nu)),
        }
        vals_au, vals_ap = [], []
        for _ in range(args.n_bootstrap):
            idx = rng.integers(0, len(y_nu), size=len(y_nu))
            if len(set(y_nu[idx].tolist())) < 2:
                continue
            vals_au.append(float(roc_auc_score(y_nu[idx], js_nu[idx])))
            vals_ap.append(float(average_precision_score(y_nu[idx], js_nu[idx])))
        nonunc_summary["auroc_ci95"] = list(ci(vals_au))
        nonunc_summary["auprc_ci95"] = list(ci(vals_ap))
    else:
        nonunc_summary = {"n": int(non_uncertain_mask.sum()), "pos": 0, "auroc": float("nan"), "auprc": float("nan"), "auroc_ci95": [float("nan"), float("nan")], "auprc_ci95": [float("nan"), float("nan")]}

    corr_vote_vals, corr_unc_vals = [], []
    for _ in range(args.n_bootstrap):
        idx = rng.integers(0, n, size=n)
        corr_vote_vals.append(pearson(judgment_score[idx], vote[idx]))
        corr_unc_vals.append(pearson(uncertainty[idx], np.abs(p_lr[idx] - 0.5)))
    corr_vote = pearson(judgment_score, vote)
    corr_unc = pearson(uncertainty, np.abs(p_lr - 0.5))

    order = np.argsort(uncertainty)
    keep = order[: n // 2]
    selective = {
        "kept_n": int(len(keep)),
        "kept_pos": int(y[keep].sum()),
        "judgment_auroc_most_certain_50pct": float(roc_auc_score(y[keep], judgment_score[keep])),
        "e_mean_auroc_most_certain_50pct": float(roc_auc_score(y[keep], e_mean[keep])),
        "judgment_auroc_full": judgment_auroc,
        "e_mean_auroc_full": e_auroc,
    }
    sel_j_vals, sel_e_vals = [], []
    for _ in range(args.n_bootstrap):
        idx = rng.choice(keep, size=len(keep), replace=True)
        if len(set(y[idx].tolist())) < 2:
            continue
        sel_j_vals.append(float(roc_auc_score(y[idx], judgment_score[idx])))
        sel_e_vals.append(float(roc_auc_score(y[idx], e_mean[idx])))
    selective["judgment_auroc_most_certain_50pct_ci95"] = list(ci(sel_j_vals))
    selective["e_mean_auroc_most_certain_50pct_ci95"] = list(ci(sel_e_vals))

    dir_eval = [r for r in parsed_rows if r["direction"] in {"higher", "lower"}]
    correct = [r for r in dir_eval if int(r["direction_correct"]) == 1]
    wrong = [r for r in dir_eval if int(r["direction_correct"]) == 0]
    regime_counts = Counter(r["regime"] for r in parsed_rows)
    direction_counts = Counter(r["direction"] for r in parsed_rows)
    likelihood_counts = Counter(r["readmission_likelihood"] for r in parsed_rows)
    max_prop = max(
        max(regime_counts.values()) / n,
        max(direction_counts.values()) / n,
        max(likelihood_counts.values()) / n,
    )
    majority_likelihood = likelihood_counts.most_common(1)[0][0]
    const_score = np.full_like(judgment_score, logit(BASE_PROB[majority_likelihood]), dtype=float)
    constant_control = {
        "needed": bool(max_prop > 0.70),
        "majority_likelihood": majority_likelihood,
        "majority_likelihood_prop": float(likelihood_counts[majority_likelihood] / n),
        "constant_auroc": float("nan") if len(set(const_score.tolist())) == 1 else float(roc_auc_score(y, const_score)),
        "constant_auprc": float(average_precision_score(y, const_score)),
    }

    def mean(xs: list[float]) -> float:
        return float(np.mean(xs)) if xs else float("nan")

    gate_diag = {
        "direction_evaluable_n": len(dir_eval),
        "direction_correct_n": len(correct),
        "direction_wrong_n": len(wrong),
        "confidence_mean_correct": mean([float(r["confidence"]) for r in correct]),
        "confidence_mean_wrong": mean([float(r["confidence"]) for r in wrong]),
        "confidence_correct_minus_wrong": mean([float(r["confidence"]) for r in correct]) - mean([float(r["confidence"]) for r in wrong]),
        "genuinely_uncertain_rate_correct": mean([1.0 if r["regime"] == "genuinely_uncertain" else 0.0 for r in correct]),
        "genuinely_uncertain_rate_wrong": mean([1.0 if r["regime"] == "genuinely_uncertain" else 0.0 for r in wrong]),
        "uncertainty_score_mean_correct": mean([float(r["uncertainty_score"]) for r in correct]),
        "uncertainty_score_mean_wrong": mean([float(r["uncertainty_score"]) for r in wrong]),
    }

    uncertainty_decoupled = bool(ci(corr_unc_vals)[1] < 0.60)
    selective_pass = bool(selective["judgment_auroc_most_certain_50pct_ci95"][0] > judgment_auroc_ci[1])
    uncertainty_allowed_in_fusion = bool(uncertainty_decoupled and selective_pass)
    branch_a = bool(judgment_auroc_ci[0] > VOTE_AUROC or (judgment_auroc > vote_auroc and judgment_auroc_ci[0] > vote_auroc_ci[1]))

    fusion_summary: dict[str, Any] = {
        "status": "skipped",
        "reason": "B branch: judgment AUROC CI overlaps top5 vote, so protocol stops before fusion.",
    }
    if branch_a:
        regimes = ["clearly_positive", "clearly_negative", "genuinely_uncertain"]
        regime_x = np.asarray([[1.0 if r["regime"] == name else 0.0 for name in regimes] for r in parsed_rows], dtype=float)
        x_m0 = np.asarray([[r["logit_lr"]] for r in parsed_rows], dtype=float)
        x_m1a = np.asarray([[r["logit_lr"], r["e_sumdiff"]] for r in parsed_rows], dtype=float)
        x_m1b = np.asarray(
            [
                [
                    r["logit_lr"],
                    r["pos_mass"],
                    r["neg_mass"],
                    r["e_norm_diff"],
                    r["e_mean_diff"],
                    r["n_toward"],
                    r["n_against"],
                ]
                for r in parsed_rows
            ],
            dtype=float,
        )
        m2_blocks = [
            x_m1b,
            np.asarray([[r["judgment_score"]] for r in parsed_rows], dtype=float),
            regime_x,
            np.asarray([[r["confidence"]] for r in parsed_rows], dtype=float),
        ]
        if uncertainty_allowed_in_fusion:
            m2_blocks.append(np.asarray([[r["uncertainty_score"]] for r in parsed_rows], dtype=float))
        x_m2 = np.hstack(m2_blocks)
        models = {
            "M0_logit_lr": (x_m0, False),
            "M1a_logit_lr_e_sumdiff": (x_m1a, False),
            "M1b_step1_multifeature_l2_nested": (x_m1b, True),
            "M2_step1_plus_step2_l2_nested": (x_m2, True),
        }
        fusion_rows: dict[str, Any] = {}
        p_lr_ref = np.asarray([r["p_lr"] for r in parsed_rows], dtype=float)
        fusion_rng = np.random.default_rng(args.seed + 999)
        for name, (x, tune_c) in models.items():
            prob, fold_info = fit_oof_logistic(x, y, seed=args.seed + 17, tune_c=tune_c)
            fusion_rows[name] = {
                "features_n": int(x.shape[1]),
                "uses_nested_l2_cv": bool(tune_c),
                "folds": fold_info,
                "metrics": metrics(y, prob),
                "delta_vs_clmbr_lr_ci95": bootstrap_delta_metrics(y, prob, p_lr_ref, args.n_bootstrap, fusion_rng),
            }
            for i, r in enumerate(parsed_rows):
                r[f"p_final_{name}"] = float(prob[i])
        fusion_rows["M2_step1_plus_step2_l2_nested"]["delta_vs_M1b_ci95"] = bootstrap_delta_metrics(
            y,
            np.asarray([r["p_final_M2_step1_plus_step2_l2_nested"] for r in parsed_rows], dtype=float),
            np.asarray([r["p_final_M1b_step1_multifeature_l2_nested"] for r in parsed_rows], dtype=float),
            args.n_bootstrap,
            fusion_rng,
        )
        m1b_auprc_ci = fusion_rows["M1b_step1_multifeature_l2_nested"]["delta_vs_clmbr_lr_ci95"]["auprc"]
        m2_vs_m1b_auprc_ci = fusion_rows["M2_step1_plus_step2_l2_nested"]["delta_vs_M1b_ci95"]["auprc"]
        fusion_summary = {
            "status": "completed",
            "split": "5-fold out-of-fold; coefficients fit only on fold training data",
            "nested_cv": "M1b and M2 choose L2 C by inner 3-fold CV within each outer training fold",
            "uncertainty_score_included_in_M2": bool(uncertainty_allowed_in_fusion),
            "models": fusion_rows,
            "overfit_flag_for_M2": bool(m2_vs_m1b_auprc_ci[0] <= 0.0 <= m2_vs_m1b_auprc_ci[1]),
            "interpretation_note": "If M2 point estimate is higher than M1b but delta_vs_M1b CI overlaps 0, treat M2 as unstable/possible overfit per protocol.",
            "m1b_delta_vs_clmbr_lr_auprc_ci95": m1b_auprc_ci,
            "m2_delta_vs_m1b_auprc_ci95": m2_vs_m1b_auprc_ci,
        }

    out_dir = args.root / "results"
    out_dir.mkdir(parents=True, exist_ok=True)
    detail_path = out_dir / "step2_readmission_500_detail.csv"
    fieldnames: list[str] = []
    for r in rows:
        for key in r:
            if key not in fieldnames:
                fieldnames.append(key)
    with detail_path.open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)
    jsonl_path = out_dir / "step2_readmission_500.jsonl"
    with jsonl_path.open("w") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")

    summary = {
        "experiment": "Confidence-Gate deference Two-Step Similar-Patient-Grounded Evidence + Judgment",
        "step": "STEP 2 final fixed-likelihood judgment",
        "n_total": len(rows),
        "n_parsed": n,
        "pos": int(y.sum()),
        "parse_counts": parse_counts,
        "likelihood_mapping": BASE_PROB,
        "core_judgment_full500": {
            "judgment_auroc": judgment_auroc,
            "judgment_auroc_ci95": judgment_auroc_ci,
            "judgment_auprc": judgment_auprc,
            "judgment_auprc_ci95": judgment_auprc_ci,
            "e_mean_diff_auroc": e_auroc,
            "e_mean_diff_auroc_ci95": e_auroc_ci,
            "e_mean_diff_auprc": e_auprc,
            "e_mean_diff_auprc_ci95": e_auprc_ci,
            "top5_vote_auroc": vote_auroc,
            "top5_vote_auroc_ci95": vote_auroc_ci,
            "top5_vote_auprc": vote_auprc,
            "top5_vote_auprc_ci95": vote_auprc_ci,
        },
        "core_judgment_non_uncertain": nonunc_summary,
        "vote_repetition_isolation": {
            "corr_judgment_score_similar_vote": corr_vote,
            "ci95": list(ci(corr_vote_vals)),
        },
        "distribution_bias": {
            "regime_counts": dict(regime_counts),
            "direction_counts": dict(direction_counts),
            "readmission_likelihood_counts": dict(likelihood_counts),
            "max_any_class_prop": float(max_prop),
            "constant_control": constant_control,
        },
        "uncertainty_score_falsification": {
            "corr_uncertainty_abs_plr_minus_0_5": corr_unc,
            "ci95": list(ci(corr_unc_vals)),
            "decoupling_pass_ci_upper_lt_0_60": uncertainty_decoupled,
            "selective": selective,
            "selective_pass_ci_nonoverlap": selective_pass,
            "uncertainty_allowed_in_fusion": uncertainty_allowed_in_fusion,
        },
        "gate_diagnostics": gate_diag,
        "decision_tree": {
            "branch": "A_method_paper_run_fusion" if branch_a else "B_measurement_stop_no_fusion",
            "branch_A_condition_met": branch_a,
            "reason": "A if judgment AUROC CI lower > 0.6196, or judgment/vote AUROC CIs are non-overlapping with judgment higher.",
        },
        "scores_for_possible_fusion": {
            "uncertainty_score_allowed": uncertainty_allowed_in_fusion,
            "remove_uncertainty_score_from_M2_if_false": not uncertainty_allowed_in_fusion,
        },
        "fusion": fusion_summary,
    }
    (out_dir / "summary.step2_readmission_500.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
