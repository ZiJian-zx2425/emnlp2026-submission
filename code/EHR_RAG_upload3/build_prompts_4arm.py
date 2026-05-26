#!/usr/bin/env python3
"""
4-arm ablation prompt builder for CLMBR-RAG → LLM (Opus 4.7).

Arms:
  baseline    : raw CLMBR cosine top-5, full patient content (current best)
  A_taskcond  : LR-weight scaled CLMBR cosine top-5  (task-conditional embedding)
  B_outbal    : raw CLMBR cosine top-20, then 3 with y=1 + 3 with y=0  (outcome-balanced)
  C_kbfilter  : raw CLMBR cosine top-5, but filter patient/neighbor sections by KB
                |log LR+| ≥ 0.3 (keep only signal-rich features)

All arms use the SAME 100 patients from the manifest at:
  results_all/s1_ehrshot/batch_0_19/_examples/opus_4arm_test100_manifests/

Output: one JSONL per (arm, task) at <task>/outcome_claude_opus_<arm>_test100/prompts/...
"""

import argparse
import json
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

import numpy as np
from sklearn.linear_model import LogisticRegression

# Reuse existing prompt construction helpers
sys.path.insert(0, str(Path(__file__).parent))
from run_outcome_codex_proba_short import (
    build_user_long,
    _build_neighbour_block_long,
    _clean_history_doc,
    extract_summary,
    meta,
    TASK_LABELS,
    infer_task,
)


# ─── Helper: normalize embedding ─────────────────────────────────────────────
def normalize_rows(mat):
    mat = np.asarray(mat, dtype=np.float32)
    n = np.linalg.norm(mat, axis=1, keepdims=True)
    return mat / np.maximum(n, 1e-8)


def normalize_vec(v):
    v = np.asarray(v, dtype=np.float32)
    return v / max(float(np.linalg.norm(v)), 1e-8)


# ─── Arm-specific retrieval ──────────────────────────────────────────────────
def retrieve_baseline(q_emb, train_emb_norm, train_y, k=5):
    """raw CLMBR cosine top-k."""
    q = normalize_vec(q_emb)
    sims = train_emb_norm @ q
    top_idx = np.argpartition(-sims, k)[:k]
    top_idx = top_idx[np.argsort(-sims[top_idx])]
    return top_idx.tolist(), sims[top_idx].tolist()


def retrieve_taskcond(q_emb, train_emb_norm, train_y, lr_weight, k=5):
    """Scale each dim by |LR weight|, then cosine. The intuition: dims that
    matter for the task get higher importance in similarity."""
    w = np.abs(lr_weight).astype(np.float32)   # (768,)
    # Apply weighting (multiplicative reweighting before re-normalizing)
    train_w = train_emb_norm * w[None, :]        # apply to already-normalized
    train_w = normalize_rows(train_w)
    q_w = q_emb * w
    q_w = normalize_vec(q_w)
    sims = train_w @ q_w
    top_idx = np.argpartition(-sims, k)[:k]
    top_idx = top_idx[np.argsort(-sims[top_idx])]
    return top_idx.tolist(), sims[top_idx].tolist()


def compress_patient_doc(doc, max_chars=400):
    """Compress a patient's history_document to ~max_chars for use in
    rerank prompt. Keep: abnormal labs (top 5), diagnoses, procedures,
    medications (top 5, normalized). Drop normal/no-reference labs."""
    out_parts = []
    # Demographics
    demo = re.search(r"(?:Race: \S+).*?(?:Gender: \S)", doc, re.DOTALL)
    if demo:
        out_parts.append(demo.group(0).replace("\n", " ").strip())
    # Diagnoses
    m = re.search(r"Diagnoses:\n((?:  - .+\n?){1,8})", doc)
    if m:
        items = [l.strip() for l in m.group(1).splitlines() if l.strip()][:5]
        if items:
            out_parts.append("Dx: " + "; ".join(s.lstrip("- ").strip() for s in items))
    # Procedures
    m = re.search(r"Procedures:\n((?:  - .+\n?){1,5})", doc)
    if m:
        items = [l.strip() for l in m.group(1).splitlines() if l.strip()][:3]
        if items:
            out_parts.append("Proc: " + "; ".join(s.lstrip("- ").strip() for s in items))
    # Medications (compressed)
    m = re.search(r"Medications:\n((?:  - .+\n?){1,10})", doc)
    if m:
        meds = []
        for line in m.group(1).splitlines()[:5]:
            mm = re.match(r"  - (.+)", line.rstrip())
            if mm:
                med = re.sub(r"^\d+\s*M?L?\s+", "", mm.group(1), flags=re.IGNORECASE)
                base = re.split(r"\s+\d", med, maxsplit=1)[0].strip().lower()
                if base:
                    meds.append(base)
        if meds:
            out_parts.append("Med: " + "; ".join(meds))
    # Abnormal labs (just names)
    m = re.search(r"Abnormal lab measurements:\n((?:  - .+\n?){1,8})", doc)
    if m:
        labs = []
        for line in m.group(1).splitlines()[:5]:
            mm = re.match(r"  - ([^:]+):", line.rstrip())
            if mm:
                labs.append(mm.group(1).strip())
        if labs:
            out_parts.append("Abn lab: " + "; ".join(labs))
    text = " | ".join(out_parts)
    return text[:max_chars]


def call_opus_for_rerank(rerank_prompt, claude_bin="<LOCAL_HOME>/.bun/bin/claude",
                          max_retries=2, timeout=120):
    """Call Opus 4.7 to pick top-5 from rerank candidates. Returns list of 5 ints."""
    cmd = [
        claude_bin, "--print",
        "--model", "claude-opus-4-7",
        "--permission-mode", "bypassPermissions",
        "--output-format", "text",
    ]
    for attempt in range(max_retries + 1):
        try:
            r = subprocess.run(cmd, input=rerank_prompt, capture_output=True,
                               text=True, timeout=timeout)
            if r.returncode != 0:
                if attempt < max_retries:
                    time.sleep(3)
                    continue
                return None
            text = r.stdout.strip()
            # Try to find JSON {"selected_indices": [...]}
            m = re.search(r'\{\s*"?selected_indices"?\s*:\s*\[([0-9,\s]+)\]\s*\}', text)
            if m:
                idxs = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
                if len(idxs) >= 1:
                    return idxs
            # Fallback: any list of integers
            m = re.search(r"\[([0-9,\s]+)\]", text)
            if m:
                idxs = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
                if len(idxs) >= 1:
                    return idxs
        except subprocess.TimeoutExpired:
            if attempt < max_retries:
                time.sleep(3)
                continue
        except Exception:
            if attempt < max_retries:
                time.sleep(3)
                continue
    return None


def find_codex_bin() -> str:
    candidates = sorted(
        Path("<LOCAL_HOME>/.vscode-server/extensions").glob(
            "openai.chatgpt-*/bin/linux-x86_64/codex"
        ),
        key=lambda p: str(p),
    )
    if candidates:
        return str(candidates[-1])
    conda_codex = "/path/to/workspace/aki_data_processing/codex_cli/bin/codex"
    if Path(conda_codex).exists():
        return conda_codex
    found = shutil.which("codex")
    if found:
        return found
    raise RuntimeError("codex CLI not found")


def _extract_codex_response(stdout: str) -> str:
    m = re.search(r"\ncodex\n(.+?)\ntokens used\n", stdout, re.DOTALL)
    if m:
        return m.group(1).strip()
    parts = stdout.split("--------")
    if len(parts) > 1:
        return parts[-1].strip()
    return stdout.strip()


def call_codex_for_rerank(rerank_prompt, codex_bin=None, model="gpt-5.5",
                          max_retries=2, timeout=240):
    """Call Codex/GPT to pick top-5 from rerank candidates. Returns list of ints."""
    codex_bin = codex_bin or find_codex_bin()
    cmd = [
        codex_bin, "exec",
        "--full-auto",
        "--skip-git-repo-check",
        "-C", "/path/to/project",
        "-m", model,
        "-",
    ]
    for attempt in range(max_retries + 1):
        try:
            r = subprocess.run(cmd, input=rerank_prompt, capture_output=True,
                               text=True, timeout=timeout)
            if r.returncode != 0:
                if attempt < max_retries:
                    time.sleep(3)
                    continue
                return None
            text = _extract_codex_response(r.stdout)
            m = re.search(r'\{\s*"?selected_indices"?\s*:\s*\[([0-9,\s]+)\]\s*\}', text)
            if m:
                idxs = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
                if idxs:
                    return idxs
            m = re.search(r"\[([0-9,\s]+)\]", text)
            if m:
                idxs = [int(x.strip()) for x in m.group(1).split(",") if x.strip()]
                if idxs:
                    return idxs
        except subprocess.TimeoutExpired:
            if attempt < max_retries:
                time.sleep(3)
                continue
        except Exception:
            if attempt < max_retries:
                time.sleep(3)
                continue
    return None


def call_llm_for_rerank(rerank_prompt, backend="claude", claude_bin=None,
                        codex_bin=None, codex_model="gpt-5.5"):
    if backend == "claude":
        return call_opus_for_rerank(rerank_prompt, claude_bin=claude_bin)
    if backend == "codex":
        return call_codex_for_rerank(rerank_prompt, codex_bin=codex_bin,
                                     model=codex_model)
    raise ValueError(f"unknown rerank backend: {backend}")


def retrieve_llm_rerank(q_emb, q_doc, train_emb_norm, train_y, train,
                         task, claude_bin, k=5, candidate_pool=30,
                         rerank_backend="claude", codex_bin=None,
                         codex_model="gpt-5.5",
                         rerank_dump_handle=None, query_meta=None):
    """Stage 1: cosine top-K candidates. Stage 2: Opus picks top-k by task relevance.
    No outcome balancing — pure LLM judgement."""
    q = normalize_vec(q_emb)
    sims = train_emb_norm @ q
    pool_idx = np.argpartition(-sims, candidate_pool)[:candidate_pool]
    pool_idx = pool_idx[np.argsort(-sims[pool_idx])]
    pool_list = [int(i) for i in pool_idx]

    # Build rerank prompt
    query_summary = compress_patient_doc(q_doc)
    candidate_blocks = []
    for rank, idx in enumerate(pool_list, start=1):
        cand_doc = train[idx]["history_document"]
        cand_label = int(train_y[idx])
        cand_summary = compress_patient_doc(cand_doc)
        candidate_blocks.append(
            f"[#{rank}] (outcome={cand_label}, sim={sims[idx]:.3f}) {cand_summary}"
        )
    rerank_prompt = (
        f"You are helping select reference patients for a clinical prediction task: {task}.\n\n"
        f"QUERY PATIENT:\n{query_summary}\n\n"
        f"30 NEAREST-NEIGHBOR CANDIDATES (by CLMBR cosine similarity, "
        f"already shown with their known outcome and similarity):\n\n"
        + "\n".join(candidate_blocks)
        + f"\n\nTask: Select the {k} candidates that are MOST informative for "
          f"predicting whether the QUERY PATIENT will have outcome=1 for {task}. "
          f"Prefer clinically-relevant matches and diverse profiles. Do NOT force "
          f"any specific outcome balance — pick purely by relevance to the prediction task.\n\n"
          f"Output ONLY a JSON object with key `selected_indices` listing the "
          f"{k} indices (1-30) of your selected candidates, e.g.:\n"
          f'{{"selected_indices": [3, 7, 12, 18, 25]}}'
    )
    rerank_response_idxs = call_llm_for_rerank(
        rerank_prompt,
        backend=rerank_backend,
        claude_bin=claude_bin,
        codex_bin=codex_bin,
        codex_model=codex_model,
    )

    if rerank_response_idxs is None or len(rerank_response_idxs) < k:
        # Fallback to top-k cosine if rerank fails
        selected_pool_idx = pool_list[:k]
        rerank_status = "fallback_cosine"
    else:
        # Indices are 1-based from prompt; convert to 0-based pool positions
        valid = [i - 1 for i in rerank_response_idxs if 1 <= i <= candidate_pool]
        if len(valid) < k:
            # Pad with cosine top until k
            for j in pool_list:
                if (pool_list.index(j)) not in valid:
                    valid.append(pool_list.index(j))
                if len(valid) >= k:
                    break
        selected_pool_idx = [pool_list[v] for v in valid[:k]]
        rerank_status = "llm_picked"

    # Dump intermediate decision for inspection
    if rerank_dump_handle is not None:
        rerank_dump_handle.write(json.dumps({
            "query_meta": query_meta,
            "task": task,
            "cosine_top30": pool_list,
            "cosine_top30_sims": [float(sims[i]) for i in pool_list],
            "cosine_top30_outcomes": [int(train_y[i]) for i in pool_list],
            "llm_selected_indices_1based": rerank_response_idxs,
            "selected_train_idx": selected_pool_idx,
            "rerank_status": rerank_status,
        }) + "\n")
        rerank_dump_handle.flush()

    return selected_pool_idx, [float(sims[i]) for i in selected_pool_idx]


def retrieve_logitbucket_then_llmrerank(
    q_emb, q_doc, train_emb_norm, train_y, train, train_lr_probs, lr_clf,
    task, claude_bin, k=5, candidate_pool=30,
    rerank_backend="claude", codex_bin=None, codex_model="gpt-5.5",
    rerank_dump_handle=None, query_meta=None,
):
    """Stage 1: top-`candidate_pool` train patients by |LR_prob_train - LR_prob_test|.
    Stage 2: LLM picks top-k by task relevance (with LR_prob shown per candidate).

    Annotates each neighbour with the supervised CLMBR+LR predicted probability
    so Opus can use the supervised model's risk estimate alongside outcome labels.
    """
    # Stage 1: LR-prob bucket
    q_lr_prob = float(lr_clf.predict_proba(q_emb.reshape(1, -1))[0, 1])
    delta = np.abs(train_lr_probs - q_lr_prob)
    pool_idx = np.argpartition(delta, candidate_pool)[:candidate_pool]
    pool_idx = pool_idx[np.argsort(delta[pool_idx])]   # ascending |Δp|
    pool_list = [int(i) for i in pool_idx]

    # Stage 2: LLM rerank — same shape as B_llmrerank, with LR_prob in candidate
    # block instead of cosine similarity
    query_summary = compress_patient_doc(q_doc)
    candidate_blocks = []
    for rank, idx in enumerate(pool_list, start=1):
        cand_doc = train[idx]["history_document"]
        cand_label = int(train_y[idx])
        cand_lr_prob = float(train_lr_probs[idx])
        cand_summary = compress_patient_doc(cand_doc)
        risk_diff = abs(cand_lr_prob - q_lr_prob)
        candidate_blocks.append(
            f"[#{rank}] (known outcome={cand_label}, candidate CLMBR+LR risk={cand_lr_prob:.3f}, "
            f"query CLMBR+LR risk={q_lr_prob:.3f}, absolute risk difference from query={risk_diff:.3f}) "
            f"{cand_summary}"
        )
    rerank_prompt = (
        f"You are helping select reference patients for a clinical prediction task: {task}.\n\n"
        f"QUERY PATIENT (supervised CLMBR+LR risk estimate = {q_lr_prob:.3f}):\n"
        f"{query_summary}\n\n"
        f"30 CANDIDATES (patients with the closest LR-predicted risk to the query, "
        f"shown with their known outcome and LR-predicted probability):\n\n"
        + "\n".join(candidate_blocks)
        + f"\n\nTask: Select the {k} candidates that are MOST informative for "
          f"predicting whether the QUERY PATIENT will have outcome=1 for {task}. "
          f"Prefer clinically-relevant matches and diverse profiles. Do NOT force "
          f"any specific outcome balance — pick purely by relevance to the prediction task.\n\n"
          f"Output ONLY a JSON object with key `selected_indices` listing the "
          f"{k} indices (1-30) of your selected candidates, e.g.:\n"
          f'{{"selected_indices": [3, 7, 12, 18, 25]}}'
    )
    rerank_response_idxs = call_llm_for_rerank(
        rerank_prompt,
        backend=rerank_backend,
        claude_bin=claude_bin,
        codex_bin=codex_bin,
        codex_model=codex_model,
    )

    if rerank_response_idxs is None or len(rerank_response_idxs) < k:
        selected_pool_idx = pool_list[:k]
        rerank_status = "fallback_logitbucket_top"
    else:
        valid = [i - 1 for i in rerank_response_idxs if 1 <= i <= candidate_pool]
        if len(valid) < k:
            for j_pos in range(len(pool_list)):
                if j_pos not in valid:
                    valid.append(j_pos)
                if len(valid) >= k:
                    break
        selected_pool_idx = [pool_list[v] for v in valid[:k]]
        rerank_status = "llm_picked"

    # Cosine similarity is still computed for backward-compat header in final prompt
    q_norm = normalize_vec(q_emb)
    sims_all = train_emb_norm @ q_norm
    selected_sims = [float(sims_all[i]) for i in selected_pool_idx]
    selected_lr_probs = [float(train_lr_probs[i]) for i in selected_pool_idx]

    if rerank_dump_handle is not None:
        rerank_dump_handle.write(json.dumps({
            "query_meta": query_meta,
            "task": task,
            "q_lr_prob": q_lr_prob,
            "logitbucket_top30": pool_list,
            "logitbucket_top30_lr_probs": [float(train_lr_probs[i]) for i in pool_list],
            "logitbucket_top30_outcomes": [int(train_y[i]) for i in pool_list],
            "llm_selected_indices_1based": rerank_response_idxs,
            "selected_train_idx": selected_pool_idx,
            "selected_lr_probs": selected_lr_probs,
            "rerank_status": rerank_status,
        }) + "\n")
        rerank_dump_handle.flush()

    return selected_pool_idx, selected_sims, selected_lr_probs, q_lr_prob


def _unique_pool(parts, n_total):
    seen, out = set(), []
    for part in parts:
        for x in part:
            ix = int(x)
            if ix < 0 or ix >= n_total or ix in seen:
                continue
            seen.add(ix)
            out.append(ix)
    return out


def retrieve_informative_llmrerank(
    q_emb, q_doc, train_emb_norm, train_y, train, train_lr_probs, lr_clf,
    task, claude_bin, mode, k=8, candidate_pool=80,
    rerank_backend="codex", codex_bin=None, codex_model="gpt-5.5",
    rerank_dump_handle=None, query_meta=None,
):
    """Experimental D variants that try to make retrieval add signal beyond LR.

    Modes:
      - contrastive: risk-near candidates, rerank for clinically informative
        support/counterexamples.
      - residual_pool: mix risk-near with LR false-positive/false-negative-like
        cases before reranking.
      - structured: larger risk-near pool using compact structured summaries.
    """
    q_lr_prob = float(lr_clf.predict_proba(q_emb.reshape(1, -1))[0, 1])
    q_norm = normalize_vec(q_emb)
    sims_all = train_emb_norm @ q_norm
    delta = np.abs(train_lr_probs - q_lr_prob)
    n_train = len(train)

    risk_near = list(np.argsort(delta)[:candidate_pool])
    pool_origin = {}

    if mode == "residual_pool":
        n_risk = max(20, candidate_pool // 2)
        risk_part = list(np.argsort(delta)[:n_risk])
        y = np.asarray(train_y)
        p = np.asarray(train_lr_probs)
        # Query-conditioned hard cases: true positives that LR scores low
        # and true negatives that LR scores high, with mild preference for
        # cases near the query risk so they remain relevant.
        fn_like = np.where(y == 1)[0]
        fp_like = np.where(y == 0)[0]
        fn_score = np.abs(p[fn_like] - q_lr_prob) + 0.75 * p[fn_like]
        fp_score = np.abs(p[fp_like] - q_lr_prob) + 0.75 * (1.0 - p[fp_like])
        n_each = max(10, (candidate_pool - n_risk) // 2)
        fn_part = list(fn_like[np.argsort(fn_score)[:n_each]])
        fp_part = list(fp_like[np.argsort(fp_score)[:n_each]])
        fill = list(np.argsort(delta)[:candidate_pool * 2])
        pool_list = _unique_pool([risk_part, fn_part, fp_part, fill], n_train)[:candidate_pool]
        for ix in risk_part:
            pool_origin[int(ix)] = "risk_near"
        for ix in fn_part:
            pool_origin[int(ix)] = "fn_like_true1_lowLR"
        for ix in fp_part:
            pool_origin[int(ix)] = "fp_like_true0_highLR"
    else:
        pool_list = [int(i) for i in risk_near]
        for ix in pool_list:
            pool_origin[int(ix)] = "risk_near"

    query_summary = compress_patient_doc(q_doc)
    candidate_blocks = []
    for rank, idx in enumerate(pool_list, start=1):
        cand_doc = train[idx]["history_document"]
        cand_label = int(train_y[idx])
        cand_lr_prob = float(train_lr_probs[idx])
        cand_summary = compress_patient_doc(cand_doc)
        origin = pool_origin.get(int(idx), "risk_near")
        risk_diff = abs(cand_lr_prob - q_lr_prob)
        candidate_blocks.append(
            f"[#{rank}] (known outcome={cand_label}, candidate CLMBR+LR risk={cand_lr_prob:.3f}, "
            f"query CLMBR+LR risk={q_lr_prob:.3f}, absolute risk difference from query={risk_diff:.3f}, "
            f"cosine={sims_all[idx]:.3f}, source={origin}) {cand_summary}"
        )

    if mode == "contrastive":
        task_instruction = (
            f"Select the {k} candidates that are MOST informative contrastive "
            f"reference cases for predicting this query. Prefer clinically similar "
            f"patients in the same LR-risk neighborhood, but include both supporting "
            f"and counterexample cases when available. The selected set should help "
            f"distinguish why clinically similar patients did or did not have outcome=1."
        )
    elif mode == "slot_contrastive":
        task_instruction = (
            "Select exactly 5 candidates, one for each evidence role: "
            "(1) the best risk anchor with LR_prob closest to the query, "
            "(2) the strongest positive analogue: outcome=1 and clinically similar, "
            "(3) the strongest negative analogue: outcome=0 and clinically similar, "
            "(4) the most useful positive counterexample: similar LR risk but clinical "
            "features explaining outcome=1, and "
            "(5) the most useful negative counterexample: similar LR risk but clinical "
            "features explaining outcome=0. "
            "If a role has limited candidates, choose the closest available case. "
            "Return the selected indices in the role order above."
        )
    elif mode == "lr_error":
        task_instruction = (
            f"Select the {k} candidates that best reveal whether the supervised "
            "CLMBR+LR risk estimate is likely overestimating or underestimating "
            "the query patient's risk. Prefer same-risk candidates whose known "
            "outcomes conflict with what LR_prob alone would suggest, especially "
            "when their clinical features explain that mismatch. The goal is to "
            "choose cases that can correct the LR estimate upward or downward."
        )
    elif mode == "queryfactor_contrastive":
        task_instruction = (
            "First identify the query patient's most task-relevant clinical risk "
            "factors from diagnoses, abnormal labs, procedures, medications, and "
            "acuity. Then select exactly "
            f"{k} candidates that collectively cover these factors with both "
            "supporting and opposing outcomes. Prefer candidates that match a "
            "specific query factor, not merely the closest LR_prob."
        )
    elif mode == "residual_pool":
        task_instruction = (
            f"Select the {k} candidates that best reveal information beyond the "
            f"CLMBR+LR risk score. Prefer clinically relevant cases, especially "
            f"LR failure-mode examples (true outcome conflicts with LR_prob) and "
            f"borderline cases that could adjust the query risk upward or downward."
        )
    elif mode == "structured":
        task_instruction = (
            f"Select the {k} clinically most relevant and evidence-rich candidates "
            f"using the structured summaries. Favor cases whose diagnoses, acuity, "
            f"abnormal labs, procedures, or medications make them useful analogues "
            f"for predicting the query outcome."
        )
    else:
        raise ValueError(mode)

    rerank_prompt = (
        f"You are helping select similar reference patients for a clinical prediction task: {task}.\n\n"
        f"QUERY PATIENT (supervised CLMBR+LR risk estimate = {q_lr_prob:.3f}):\n"
        f"{query_summary}\n\n"
        f"{len(pool_list)} CANDIDATES are shown below. Each candidate includes known outcome, "
        f"the candidate's CLMBR+LR predicted risk, the query patient's CLMBR+LR predicted risk, "
        f"the absolute risk difference from the query, CLMBR cosine similarity, and a compact "
        f"clinical summary.\n\n"
        + "\n".join(candidate_blocks)
        + f"\n\nTask: {task_instruction}\n\n"
          f"Output ONLY a JSON object with key `selected_indices` listing exactly "
          f"{k} indices (1-{len(pool_list)}) of your selected candidates, e.g.:\n"
          f'{{"selected_indices": [3, 7, 12, 18, 25, 31, 44, 52]}}'
    )

    rerank_response_idxs = call_llm_for_rerank(
        rerank_prompt,
        backend=rerank_backend,
        claude_bin=claude_bin,
        codex_bin=codex_bin,
        codex_model=codex_model,
    )

    if rerank_response_idxs is None or len(rerank_response_idxs) < k:
        selected_pool_idx = pool_list[:k]
        rerank_status = f"fallback_{mode}_top"
    else:
        valid = [i - 1 for i in rerank_response_idxs if 1 <= i <= len(pool_list)]
        if len(valid) < k:
            for j_pos in range(len(pool_list)):
                if j_pos not in valid:
                    valid.append(j_pos)
                if len(valid) >= k:
                    break
        selected_pool_idx = [pool_list[v] for v in valid[:k]]
        rerank_status = "llm_picked"

    selected_sims = [float(sims_all[i]) for i in selected_pool_idx]
    selected_lr_probs = [float(train_lr_probs[i]) for i in selected_pool_idx]

    if rerank_dump_handle is not None:
        rerank_dump_handle.write(json.dumps({
            "query_meta": query_meta,
            "task": task,
            "mode": mode,
            "q_lr_prob": q_lr_prob,
            "candidate_pool": pool_list,
            "candidate_lr_probs": [float(train_lr_probs[i]) for i in pool_list],
            "candidate_outcomes": [int(train_y[i]) for i in pool_list],
            "candidate_sources": [pool_origin.get(int(i), "risk_near") for i in pool_list],
            "llm_selected_indices_1based": rerank_response_idxs,
            "selected_train_idx": selected_pool_idx,
            "selected_lr_probs": selected_lr_probs,
            "rerank_status": rerank_status,
        }) + "\n")
        rerank_dump_handle.flush()

    return selected_pool_idx, selected_sims, selected_lr_probs, q_lr_prob


def _build_neighbour_block_with_lr(nb_rows, nb_sims, nb_lr_probs, neg, pos,
                                   q_lr_prob=None):
    """Like _build_neighbour_block_long but each neighbour header also shows
    the supervised CLMBR+LR predicted probability."""
    parts = []
    for j, (n, s, lp) in enumerate(zip(nb_rows, nb_sims, nb_lr_probs)):
        n_label = list(n.get("labels", {}).values())[0]
        n_outcome = pos if n_label == 1 else neg
        n_pred_time = (n.get("metadata") or {}).get("prediction_time")
        clean_doc = _clean_history_doc(n.get("history_document", ""), n_pred_time)
        attrs = [f"clinical similarity by CLMBR cosine={s:.3f}"]
        if q_lr_prob is None:
            attrs.append(f"candidate CLMBR+LR predicted risk={lp:.3f}")
        else:
            attrs.append(f"candidate CLMBR+LR predicted risk={lp:.3f}")
            attrs.append(f"query CLMBR+LR predicted risk={float(q_lr_prob):.3f}")
            attrs.append(
                f"absolute risk difference from query={abs(float(lp) - float(q_lr_prob)):.3f}"
            )
        attrs.append(f"known outcome={n_label}: {n_outcome}")
        parts.append(f"--- NEIGHBOR {j+1}  ({'; '.join(attrs)}) ---\n{clean_doc}")
    return "\n\n".join(parts)


def _build_neighbour_block_ablation(nb_rows, nb_sims, nb_lr_probs, neg, pos,
                                    show_lr=True, show_label=True, q_lr_prob=None):
    """D-style neighbour block with optional LR probability / outcome hiding."""
    parts = []
    for j, (n, s) in enumerate(zip(nb_rows, nb_sims)):
        n_label = int(list(n.get("labels", {}).values())[0])
        n_outcome = pos if n_label == 1 else neg
        n_pred_time = (n.get("metadata") or {}).get("prediction_time")
        clean_doc = _clean_history_doc(n.get("history_document", ""), n_pred_time)
        attrs = [f"clinical similarity by CLMBR cosine={s:.3f}"]
        if show_lr and nb_lr_probs is not None:
            lp = float(nb_lr_probs[j])
            attrs.append(f"candidate CLMBR+LR predicted risk={lp:.3f}")
            if q_lr_prob is not None:
                qlp = float(q_lr_prob)
                attrs.append(f"query CLMBR+LR predicted risk={qlp:.3f}")
                attrs.append(f"absolute risk difference from query={abs(lp - qlp):.3f}")
        if show_label:
            attrs.append(f"known outcome={n_label}: {n_outcome}")
        else:
            attrs.append("outcome hidden")
        parts.append(f"--- NEIGHBOR {j+1}  ({'; '.join(attrs)}) ---\n{clean_doc}")
    return "\n\n".join(parts)


def retrieve_outcome_balanced(q_emb, train_emb_norm, train_y, k=5, candidate_pool=30):
    """Take top-`candidate_pool` by raw cosine, then balance by outcome.
    For k=5 we aim for ~3 pos + ~2 neg (or vice versa, depending on prevalence).
    """
    q = normalize_vec(q_emb)
    sims = train_emb_norm @ q
    pool_idx = np.argpartition(-sims, candidate_pool)[:candidate_pool]
    pool_idx = pool_idx[np.argsort(-sims[pool_idx])]
    # Split pool by label
    pos_pool = [i for i in pool_idx if train_y[i] == 1]
    neg_pool = [i for i in pool_idx if train_y[i] == 0]
    # Target: roughly half-half (or take what's available)
    n_pos = min(len(pos_pool), max(1, k // 2 + (k % 2)))   # ceil(k/2)
    n_neg = min(len(neg_pool), k - n_pos)
    # If still short, fill from the other label
    if n_pos + n_neg < k:
        if len(pos_pool) > n_pos:
            n_pos = min(len(pos_pool), k - n_neg)
        elif len(neg_pool) > n_neg:
            n_neg = min(len(neg_pool), k - n_pos)
    selected_idx = pos_pool[:n_pos] + neg_pool[:n_neg]
    # Sort by similarity (descending)
    selected_idx = sorted(selected_idx, key=lambda i: -sims[i])
    return [int(i) for i in selected_idx], [float(sims[i]) for i in selected_idx]


def retrieve_risk5(q_emb, train_emb_norm, train_lr_probs, lr_clf, k=5):
    """Top-k train patients with closest CLMBR+LR risk probability."""
    q = normalize_vec(q_emb)
    sims = train_emb_norm @ q
    q_lr_prob = float(lr_clf.predict_proba(q_emb.reshape(1, -1))[:, 1][0])
    order = np.argsort(np.abs(train_lr_probs - q_lr_prob))[:k]
    return [int(i) for i in order], [float(sims[i]) for i in order], [
        float(train_lr_probs[i]) for i in order
    ], q_lr_prob


def retrieve_risk30_cosine5(q_emb, train_emb_norm, train_lr_probs, lr_clf,
                            k=5, candidate_pool=30):
    """Top-30 by closest LR risk, then top-k by CLMBR cosine within the bucket."""
    q = normalize_vec(q_emb)
    sims = train_emb_norm @ q
    q_lr_prob = float(lr_clf.predict_proba(q_emb.reshape(1, -1))[:, 1][0])
    pool = np.argsort(np.abs(train_lr_probs - q_lr_prob))[:candidate_pool]
    selected = pool[np.argsort(-sims[pool])[:k]]
    return [int(i) for i in selected], [float(sims[i]) for i in selected], [
        float(train_lr_probs[i]) for i in selected
    ], q_lr_prob


def retrieve_risk30_random5(q_emb, train_emb_norm, train_lr_probs, lr_clf,
                            query_seed, k=5, candidate_pool=30):
    """Top-30 by closest LR risk, then deterministic random top-k within bucket."""
    q = normalize_vec(q_emb)
    sims = train_emb_norm @ q
    q_lr_prob = float(lr_clf.predict_proba(q_emb.reshape(1, -1))[:, 1][0])
    pool = np.argsort(np.abs(train_lr_probs - q_lr_prob))[:candidate_pool]
    rng = np.random.default_rng(1000003 + int(query_seed))
    selected = rng.choice(pool, size=min(k, len(pool)), replace=False)
    selected = np.asarray(selected, dtype=np.int64)
    return [int(i) for i in selected], [float(sims[i]) for i in selected], [
        float(train_lr_probs[i]) for i in selected
    ], q_lr_prob


def load_reused_rerank(path: Path) -> dict:
    """Map (patient_id, encounter_id) to a previously dumped D_logitbucket decision."""
    out = {}
    if path is None or not path.exists():
        return out
    for line in path.open():
        if not line.strip():
            continue
        d = json.loads(line)
        qm = d.get("query_meta") or {}
        key = (int(qm["patient_id"]), int(qm["encounter_id"]))
        out[key] = d
    return out


# ─── KB-filter content for arm C ─────────────────────────────────────────────
SECTION_PATTERNS = {
    "diagnosis":  r"Diagnoses:\n((?:  - .+\n?)+)",
    "procedure":  r"Procedures:\n((?:  - .+\n?)+)",
    "medication": r"Medications:\n((?:  - .+\n?)+)",
    "abn_lab":    r"Abnormal lab measurements:\n((?:  - .+\n?)+)",
}


def load_kb_feature_set(kb_json_path: Path, min_log_lr=0.3) -> dict:
    """Return dict: feature_type → set of feature_names with |log LR+| >= threshold."""
    d = json.loads(kb_json_path.read_text())
    keep = {"diagnosis": set(), "procedure": set(), "medication": set(), "abn_lab": set()}
    for f in d["features"]:
        if abs(f["log_lr_plus"]) >= min_log_lr:
            keep.setdefault(f["feature_type"], set()).add(f["feature_name"])
    return keep


def normalize_med_name(med_line):
    """'diphenhydramine hydrochloride 25 MG Oral Capsule' → 'diphenhydramine hydrochloride'."""
    med = med_line.strip()
    med = re.sub(r"^\d+\s*M?L?\s+", "", med, flags=re.IGNORECASE)   # drop volume prefix
    base = re.split(r"\s+\d", med, maxsplit=1)[0].strip().lower()
    return base


def filter_doc_by_kb(doc, kb_keep_sets):
    """Filter the patient document text:
        - keep only diag/proc/med/abn_lab entries whose name is in KB.
        - Other sections (demographics, vitals, normal labs) kept as-is.
    """
    out = doc

    def filter_section(section_key, m, line_to_name):
        kept_names = kb_keep_sets.get(section_key, set())
        section_text = m.group(1)
        new_lines = []
        for line in section_text.splitlines():
            mm = re.match(r"  - (.+)", line.rstrip())
            if not mm:
                continue
            name = line_to_name(mm.group(1))
            if name in kept_names:
                new_lines.append(line)
        return new_lines

    for section_key, pat in SECTION_PATTERNS.items():
        m = re.search(pat, out)
        if not m:
            continue
        # Mapping from raw line to feature_name (must mirror v1 KB extraction)
        if section_key == "medication":
            line_to_name = normalize_med_name
        elif section_key == "abn_lab":
            line_to_name = lambda s: re.match(r"([^:]+):", s).group(1).strip() if re.match(r"([^:]+):", s) else s
        else:  # diagnosis / procedure
            line_to_name = lambda s: s.strip()

        new_lines = filter_section(section_key, m, line_to_name)
        # Replace the section content
        replacement = m.group(0).split(":\n", 1)[0] + ":\n"
        if new_lines:
            replacement += "\n".join(new_lines) + "\n"
        else:
            replacement += "  (no signal-rich features under KB filter)\n"
        out = out[: m.start()] + replacement + out[m.end():]

    # Also drop the "Normal lab measurements" and "No reference lab measurements"
    # blocks entirely (these are pure noise in our analysis)
    for noise_section in [
        r"Normal lab measurements:\n((?:  - .+\n?)+)",
        r"No reference lab measurements:\n((?:  - .+\n?)+)",
    ]:
        out = re.sub(noise_section, "", out)
    return out


# ─── Main ────────────────────────────────────────────────────────────────────
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--input-jsonl", required=True, type=Path,
                   help="dataset_all.jsonl path for the task")
    p.add_argument("--manifest", required=True, type=Path,
                   help="Sample manifest JSON with patient_ids/encounter_ids/gold_labels")
    p.add_argument("--arm", required=True,
                   choices=["baseline", "A_taskcond", "B_outbal",
                            "B_llmrerank", "C_kbfilter", "D_logitbucket",
                            "D_risk5", "D_risk30_cosine5", "D_risk30_random5",
                            "D_nolrprob", "D_nolabel",
                            "D_contrastive_rerank", "D_residual_pool",
                            "D_structured_rerank",
                            "D_slot_contrastive", "D_lr_error",
                            "D_queryfactor_contrastive",
                            "D_contrastive_nolrfinal"])
    p.add_argument("--kb-json", type=Path, default=None,
                   help="(arm C only) KB v1_doctext marginal_features_train.json")
    p.add_argument("--out-prompts", required=True, type=Path)
    p.add_argument("--top-k", type=int, default=5)
    p.add_argument("--llm-rerank-pool", type=int, default=30,
                   help="(arm B_llmrerank only) cosine top-K candidate pool size before LLM rerank")
    p.add_argument("--claude-bin", type=str,
                   default="<LOCAL_HOME>/.bun/bin/claude",
                   help="(arm B_llmrerank only) path to claude CLI binary")
    p.add_argument("--rerank-backend", choices=["claude", "codex"], default="claude",
                   help="LLM backend for B_llmrerank/D_logitbucket reranking")
    p.add_argument("--codex-bin", type=str, default=None,
                   help="Path to Codex CLI binary when --rerank-backend=codex")
    p.add_argument("--codex-model", type=str, default="gpt-5.5",
                   help="Codex model for reranking when --rerank-backend=codex")
    p.add_argument("--rerank-dump", type=Path, default=None,
                   help="(arm B_llmrerank only) path to write rerank decisions for inspection")
    p.add_argument("--reuse-rerank-dump", type=Path, default=None,
                   help="Existing D_logitbucket rerank_decisions.jsonl to reuse for noLR/noLabel ablations")
    args = p.parse_args()

    print(f"[build_prompts_4arm] arm = {args.arm}", flush=True)
    rows = [json.loads(l) for l in args.input_jsonl.open() if l.strip()]
    task = infer_task(rows)
    neg, pos = TASK_LABELS[task]
    train = [r for r in rows if meta(r).get("split") == "train"]
    test_pool = {(int(meta(r)["patient_id"]), int(meta(r)["encounter_id"])): r
                 for r in rows if meta(r).get("split") == "test"}

    # Manifest: which test patients to build prompts for
    manifest = json.loads(args.manifest.read_text())
    pids = manifest["patient_ids"]
    eids = manifest["encounter_ids"]
    golds = manifest["gold_labels"]

    # Filter out train rows with malformed embeddings (e.g. empty list saved
    # by builder when CLMBR encoder failed). Required: exactly 768-dim.
    n_before = len(train)
    train = [r for r in train
             if r.get("history_clmbr_embedding") is not None
             and len(r["history_clmbr_embedding"]) == 768]
    n_dropped = n_before - len(train)
    if n_dropped > 0:
        print(f"[build_prompts_4arm] dropped {n_dropped} train rows with bad embeddings",
              flush=True)
    # Build train embedding matrix (already normalized for cosine)
    train_emb_raw = np.asarray(
        [r["history_clmbr_embedding"] for r in train], dtype=np.float32
    )
    train_emb_norm = normalize_rows(train_emb_raw)
    train_y = np.array([
        int(list(r["labels"].values())[0]) for r in train
    ], dtype=np.int32)
    print(f"[build_prompts_4arm] train pool: {len(train)} patients", flush=True)
    print(f"[build_prompts_4arm] manifest: {len(pids)} test patients", flush=True)

    # Arm-specific setup
    if args.arm == "A_taskcond":
        print(f"[build_prompts_4arm] fitting LR on train CLMBR for weight vector ...",
              flush=True)
        clf = LogisticRegression(max_iter=1000, class_weight="balanced", random_state=42)
        clf.fit(train_emb_raw, train_y)
        lr_weight = clf.coef_[0].astype(np.float32)   # shape (768,)
        print(f"[build_prompts_4arm] LR weight stats: "
              f"|max|={np.abs(lr_weight).max():.3f}, "
              f"|mean|={np.abs(lr_weight).mean():.3f}, "
              f"nonzero={int((np.abs(lr_weight)>0.01).sum())}/{lr_weight.size}", flush=True)
        arm_state = {"lr_weight": lr_weight}
    elif args.arm == "C_kbfilter":
        if args.kb_json is None or not args.kb_json.exists():
            raise SystemExit("--kb-json required for arm C")
        kb_keep = load_kb_feature_set(args.kb_json, min_log_lr=0.3)
        sizes = {k: len(v) for k, v in kb_keep.items()}
        print(f"[build_prompts_4arm] KB feature sets (kept by |log LR+|≥0.3): {sizes}",
              flush=True)
        arm_state = {"kb_keep": kb_keep}
    elif args.arm == "B_llmrerank":
        if args.rerank_dump is None:
            raise SystemExit("--rerank-dump required for arm B_llmrerank")
        args.rerank_dump.parent.mkdir(parents=True, exist_ok=True)
        dump_handle = args.rerank_dump.open("w")
        print(f"[build_prompts_4arm] rerank-dump: {args.rerank_dump}", flush=True)
        print(f"[build_prompts_4arm] candidate_pool size = {args.llm_rerank_pool}",
              flush=True)
        print(f"[build_prompts_4arm] rerank backend = {args.rerank_backend}",
              flush=True)
        arm_state = {"rerank_dump_handle": dump_handle}
    elif args.arm in ("D_logitbucket", "D_nolrprob", "D_nolabel",
                      "D_contrastive_rerank", "D_residual_pool",
                      "D_structured_rerank", "D_slot_contrastive",
                      "D_lr_error", "D_queryfactor_contrastive",
                      "D_contrastive_nolrfinal"):
        if args.arm in ("D_logitbucket", "D_contrastive_rerank",
                        "D_residual_pool", "D_structured_rerank",
                        "D_slot_contrastive", "D_lr_error",
                        "D_queryfactor_contrastive",
                        "D_contrastive_nolrfinal") and args.rerank_dump is None:
            raise SystemExit(f"--rerank-dump required for arm {args.arm}")
        if args.arm in ("D_nolrprob", "D_nolabel") and args.reuse_rerank_dump is None:
            raise SystemExit("--reuse-rerank-dump required for noLR/noLabel ablations")
        dump_handle = None
        if args.rerank_dump is not None:
            args.rerank_dump.parent.mkdir(parents=True, exist_ok=True)
            dump_handle = args.rerank_dump.open("a")
        print(f"[build_prompts_4arm] {args.arm}: training CLMBR+LR on train ...",
              flush=True)
        lr_clf = LogisticRegression(max_iter=1000, class_weight="balanced",
                                    random_state=42)
        lr_clf.fit(train_emb_raw, train_y)
        train_lr_probs = lr_clf.predict_proba(train_emb_raw)[:, 1].astype(np.float32)
        print(f"[build_prompts_4arm] LR train AUROC (train-on-train, "
              f"sanity-only): "
              f"prob mean={train_lr_probs.mean():.3f}  "
              f"std={train_lr_probs.std():.3f}", flush=True)
        print(f"[build_prompts_4arm] candidate_pool size = {args.llm_rerank_pool}  "
              f"(by |Δp_LR|)", flush=True)
        print(f"[build_prompts_4arm] rerank backend = {args.rerank_backend}",
              flush=True)
        reused_rerank = {}
        if args.reuse_rerank_dump is not None:
            reused_rerank.update(load_reused_rerank(args.reuse_rerank_dump))
        # Resume partially completed rerank jobs without spending tokens again.
        # This is especially useful for long K=80/100 rerank experiments where
        # rerank_decisions.jsonl is flushed row-by-row before prompts are written.
        if args.rerank_dump is not None and args.rerank_dump.exists():
            reused_rerank.update(load_reused_rerank(args.rerank_dump))
        if reused_rerank:
            print(f"[build_prompts_4arm] loaded {len(reused_rerank)} reused rerank decisions "
                  f"for resume/reuse", flush=True)
        arm_state = {
            "rerank_dump_handle": dump_handle,
            "lr_clf": lr_clf,
            "train_lr_probs": train_lr_probs,
            "reused_rerank": reused_rerank,
        }
    elif args.arm in ("D_risk5", "D_risk30_cosine5", "D_risk30_random5"):
        print(f"[build_prompts_4arm] {args.arm}: training CLMBR+LR on train ...",
              flush=True)
        lr_clf = LogisticRegression(max_iter=1000, class_weight="balanced",
                                    random_state=42)
        lr_clf.fit(train_emb_raw, train_y)
        train_lr_probs = lr_clf.predict_proba(train_emb_raw)[:, 1].astype(np.float32)
        print(f"[build_prompts_4arm] LR prob mean={train_lr_probs.mean():.3f}  "
              f"std={train_lr_probs.std():.3f}", flush=True)
        arm_state = {
            "lr_clf": lr_clf,
            "train_lr_probs": train_lr_probs,
        }
    else:
        arm_state = {}

    # Build prompts
    args.out_prompts.parent.mkdir(parents=True, exist_ok=True)
    n_built, n_missing = 0, 0
    with args.out_prompts.open("w") as fout:
        for i, (pid, eid, gold) in enumerate(zip(pids, eids, golds)):
            r = test_pool.get((int(pid), int(eid)))
            if r is None:
                n_missing += 1
                continue
            q_emb = np.asarray(r["history_clmbr_embedding"], dtype=np.float32)

            # ── Retrieve ─────────────────────────────────────────────────
            if args.arm == "baseline":
                top_idx, top_sims = retrieve_baseline(q_emb, train_emb_norm, train_y, k=args.top_k)
            elif args.arm == "A_taskcond":
                top_idx, top_sims = retrieve_taskcond(q_emb, train_emb_norm, train_y,
                                                     arm_state["lr_weight"], k=args.top_k)
            elif args.arm == "B_outbal":
                top_idx, top_sims = retrieve_outcome_balanced(q_emb, train_emb_norm, train_y,
                                                              k=args.top_k, candidate_pool=30)
            elif args.arm == "B_llmrerank":
                if arm_state["rerank_dump_handle"] is None:
                    raise RuntimeError("rerank_dump_handle not opened")
                top_idx, top_sims = retrieve_llm_rerank(
                    q_emb, r["history_document"],
                    train_emb_norm, train_y, train,
                    task=task,
                    claude_bin=args.claude_bin,
                    k=args.top_k,
                    candidate_pool=args.llm_rerank_pool,
                    rerank_backend=args.rerank_backend,
                    codex_bin=args.codex_bin,
                    codex_model=args.codex_model,
                    rerank_dump_handle=arm_state["rerank_dump_handle"],
                    query_meta={
                        "i": i, "patient_id": int(pid), "encounter_id": int(eid),
                        "gold": int(gold),
                    },
                )
                if (i + 1) % 10 == 0:
                    print(f"  [B_llmrerank] processed {i+1} queries", flush=True)
            elif args.arm == "C_kbfilter":
                top_idx, top_sims = retrieve_baseline(q_emb, train_emb_norm, train_y, k=args.top_k)
            elif args.arm == "D_logitbucket":
                top_idx, top_sims, top_lr_probs, q_lr_prob = retrieve_logitbucket_then_llmrerank(
                    q_emb, r["history_document"],
                    train_emb_norm, train_y, train,
                    arm_state["train_lr_probs"], arm_state["lr_clf"],
                    task=task,
                    claude_bin=args.claude_bin,
                    k=args.top_k,
                    candidate_pool=args.llm_rerank_pool,
                    rerank_backend=args.rerank_backend,
                    codex_bin=args.codex_bin,
                    codex_model=args.codex_model,
                    rerank_dump_handle=arm_state["rerank_dump_handle"],
                    query_meta={
                        "i": i, "patient_id": int(pid), "encounter_id": int(eid),
                        "gold": int(gold),
                    },
                )
                if (i + 1) % 10 == 0:
                    print(f"  [D_logitbucket] processed {i+1} queries", flush=True)
            elif args.arm in ("D_contrastive_rerank", "D_residual_pool",
                              "D_structured_rerank", "D_slot_contrastive",
                              "D_lr_error", "D_queryfactor_contrastive",
                              "D_contrastive_nolrfinal"):
                mode = {
                    "D_contrastive_rerank": "contrastive",
                    "D_residual_pool": "residual_pool",
                    "D_structured_rerank": "structured",
                    "D_slot_contrastive": "slot_contrastive",
                    "D_lr_error": "lr_error",
                    "D_queryfactor_contrastive": "queryfactor_contrastive",
                    "D_contrastive_nolrfinal": "contrastive",
                }[args.arm]
                key = (int(pid), int(eid))
                reused = arm_state["reused_rerank"].get(key)
                if reused is not None:
                    top_idx = [int(x) for x in reused["selected_train_idx"][:args.top_k]]
                    top_lr_probs = [
                        float(arm_state["train_lr_probs"][j]) for j in top_idx
                    ]
                    q_lr_prob = float(reused["q_lr_prob"])
                    q_norm = normalize_vec(q_emb)
                    sims = train_emb_norm @ q_norm
                    top_sims = [float(sims[j]) for j in top_idx]
                else:
                    top_idx, top_sims, top_lr_probs, q_lr_prob = retrieve_informative_llmrerank(
                        q_emb, r["history_document"],
                        train_emb_norm, train_y, train,
                        arm_state["train_lr_probs"], arm_state["lr_clf"],
                        task=task,
                        claude_bin=args.claude_bin,
                        mode=mode,
                        k=args.top_k,
                        candidate_pool=args.llm_rerank_pool,
                        rerank_backend=args.rerank_backend,
                        codex_bin=args.codex_bin,
                        codex_model=args.codex_model,
                        rerank_dump_handle=arm_state["rerank_dump_handle"],
                        query_meta={
                            "i": i, "patient_id": int(pid), "encounter_id": int(eid),
                            "gold": int(gold),
                        },
                    )
                if (i + 1) % 10 == 0:
                    print(f"  [{args.arm}] processed {i+1} queries", flush=True)
            elif args.arm == "D_risk5":
                top_idx, top_sims, top_lr_probs, q_lr_prob = retrieve_risk5(
                    q_emb, train_emb_norm,
                    arm_state["train_lr_probs"], arm_state["lr_clf"],
                    k=args.top_k,
                )
            elif args.arm == "D_risk30_cosine5":
                top_idx, top_sims, top_lr_probs, q_lr_prob = retrieve_risk30_cosine5(
                    q_emb, train_emb_norm,
                    arm_state["train_lr_probs"], arm_state["lr_clf"],
                    k=args.top_k,
                    candidate_pool=args.llm_rerank_pool,
                )
            elif args.arm == "D_risk30_random5":
                top_idx, top_sims, top_lr_probs, q_lr_prob = retrieve_risk30_random5(
                    q_emb, train_emb_norm,
                    arm_state["train_lr_probs"], arm_state["lr_clf"],
                    query_seed=i,
                    k=args.top_k,
                    candidate_pool=args.llm_rerank_pool,
                )
            elif args.arm in ("D_nolrprob", "D_nolabel"):
                key = (int(pid), int(eid))
                reused = arm_state["reused_rerank"].get(key)
                if reused is None:
                    raise RuntimeError(f"missing reused rerank decision for {key}")
                top_idx = [int(x) for x in reused["selected_train_idx"][:args.top_k]]
                top_lr_probs = [float(x) for x in reused["selected_lr_probs"][:args.top_k]]
                q_lr_prob = float(reused["q_lr_prob"])
                q_norm = normalize_vec(q_emb)
                sims = train_emb_norm @ q_norm
                top_sims = [float(sims[j]) for j in top_idx]
            else:
                raise ValueError(args.arm)

            nb_rows = [train[int(j)] for j in top_idx]

            # ── Apply content filter (arm C only) ───────────────────────
            current_doc = r["history_document"]
            current_pred_time = (r.get("metadata") or {}).get("prediction_time")
            if args.arm == "C_kbfilter":
                # Filter neighbor documents
                filtered_nbs = []
                for nb in nb_rows:
                    nb_copy = dict(nb)
                    nb_copy["history_document"] = filter_doc_by_kb(nb["history_document"],
                                                                    arm_state["kb_keep"])
                    filtered_nbs.append(nb_copy)
                nb_rows = filtered_nbs
                # Filter current patient document
                current_doc = filter_doc_by_kb(current_doc, arm_state["kb_keep"])

            # ── Build neighbor block ─────────────────────────────────────
            d_style_arms = {
                "D_logitbucket", "D_risk5", "D_risk30_cosine5",
                "D_risk30_random5", "D_nolrprob", "D_nolabel",
                "D_contrastive_rerank", "D_residual_pool",
                "D_structured_rerank", "D_slot_contrastive",
                "D_lr_error", "D_queryfactor_contrastive",
                "D_contrastive_nolrfinal",
            }
            if args.arm in d_style_arms:
                show_lr = args.arm not in ("D_nolrprob", "D_contrastive_nolrfinal")
                show_label = args.arm != "D_nolabel"
                nb_block = _build_neighbour_block_ablation(
                    nb_rows, top_sims, top_lr_probs, neg, pos,
                    show_lr=show_lr, show_label=show_label,
                    q_lr_prob=q_lr_prob,
                )
                if args.arm == "D_risk5":
                    select_desc = "selected as the 5 train patients with the closest CLMBR+LR predicted risk"
                elif args.arm == "D_risk30_cosine5":
                    select_desc = "selected by CLMBR cosine similarity within the 30 train patients with the closest CLMBR+LR predicted risk"
                elif args.arm == "D_risk30_random5":
                    select_desc = "randomly selected within the 30 train patients with the closest CLMBR+LR predicted risk"
                elif args.arm in ("D_nolrprob", "D_nolabel"):
                    select_desc = "selected by the D_logitbucket LLM reranker from the 30 train patients with the closest CLMBR+LR predicted risk"
                elif args.arm == "D_contrastive_rerank":
                    select_desc = f"selected by {args.rerank_backend} as informative contrastive cases from {args.llm_rerank_pool} LR-risk-near candidates"
                elif args.arm == "D_residual_pool":
                    select_desc = f"selected by {args.rerank_backend} from a {args.llm_rerank_pool}-patient pool mixing LR-risk-near and LR failure-mode candidates"
                elif args.arm == "D_structured_rerank":
                    select_desc = f"selected by {args.rerank_backend} from {args.llm_rerank_pool} structured LR-risk-near candidate summaries"
                elif args.arm == "D_slot_contrastive":
                    select_desc = f"selected by {args.rerank_backend} as five role-constrained contrastive cases from {args.llm_rerank_pool} LR-risk-near candidates"
                elif args.arm == "D_lr_error":
                    select_desc = f"selected by {args.rerank_backend} as local CLMBR+LR error-correction cases from {args.llm_rerank_pool} LR-risk-near candidates"
                elif args.arm == "D_queryfactor_contrastive":
                    select_desc = f"selected by {args.rerank_backend} to cover query-specific clinical risk factors from {args.llm_rerank_pool} LR-risk-near candidates"
                elif args.arm == "D_contrastive_nolrfinal":
                    select_desc = f"selected by {args.rerank_backend} as informative contrastive cases from {args.llm_rerank_pool} LR-risk-near candidates; LR probabilities are hidden during final prediction"
                else:
                    select_desc = f"selected by {args.rerank_backend} from the {args.llm_rerank_pool} train patients with the closest CLMBR+LR predicted risk"
                attrs_desc = []
                attrs_desc.append("similarity")
                if show_lr:
                    attrs_desc.append("supervised LR probability")
                if show_label:
                    attrs_desc.append("known outcome")
                ref_header_note = (
                    "# These are NOT the patient you must predict. They are 5 patients\n"
                    f"# {select_desc}. Each shows " + ", ".join(attrs_desc) + "."
                )
                current_lr_note = "" if not show_lr else (
                    f"\n[Supervised CLMBR+LR risk estimate for THIS patient: "
                    f"{q_lr_prob:.3f}]\n"
                )
            else:
                nb_block = _build_neighbour_block_long(nb_rows, top_sims, neg, pos)
                ref_header_note = (
                    "# These are NOT the patient you must predict. They are retrieved\n"
                    "# nearest-neighbours (by CLMBR cosine similarity) shown for context only."
                )
                current_lr_note = ""

            # ── Build user prompt ────────────────────────────────────────
            current_clean = _clean_history_doc(current_doc, current_pred_time)
            # We can't use build_user_long directly if current_clean is already prepared,
            # so reimplement minimal version:
            bar = "=" * 60
            parts = [
                bar,
                "# OVERALL TASK",
                bar,
                f"Clinical Outcome Prediction: {task}",
                "",
                "Label Definition:",
                f"- 0 = {neg}",
                f"- 1 = {pos}",
                "",
                bar,
                "# REFERENCE: SIMILAR PATIENTS FROM DATABASE (with their known outcomes)",
                ref_header_note,
                bar,
                nb_block,
                "",
                bar,
                "# THE PATIENT TO PREDICT",
                "# This is the patient you must predict the outcome for.",
                bar,
                current_clean + current_lr_note,
                "",
                bar,
                "# YOUR TASK",
                bar,
                f"Think about whether the current patient is more likely 0 ({neg}) or 1 ({pos}).",
                "After your reasoning, output ONLY valid JSON with one key: probability.",
                "The value should be a real number in [0.0, 1.0].",
            ]
            user_prompt = "\n".join(parts)
            system_prompt = "You are an experienced clinical outcome predictor. Return strict JSON only."

            rec = {
                "task": task,
                "split": "test",
                "index": i,
                "patient_id": int(pid),
                "encounter_id": int(eid),
                "gold": int(gold),
                "arm": args.arm,
                "system_prompt": system_prompt,
                "user_prompt": user_prompt,
            }
            fout.write(json.dumps(rec) + "\n")
            n_built += 1

    print(f"[build_prompts_4arm] wrote {n_built} prompts, missing={n_missing}",
          flush=True)
    print(f"[build_prompts_4arm] → {args.out_prompts}", flush=True)

    if args.arm in ("B_llmrerank", "D_logitbucket", "D_nolrprob", "D_nolabel",
                    "D_contrastive_rerank", "D_residual_pool",
                    "D_structured_rerank", "D_slot_contrastive",
                    "D_lr_error", "D_queryfactor_contrastive",
                    "D_contrastive_nolrfinal"):
        if arm_state.get("rerank_dump_handle") is not None:
            arm_state["rerank_dump_handle"].close()
            print(f"[build_prompts_4arm] rerank decisions dumped to {args.rerank_dump}",
                  flush=True)


if __name__ == "__main__":
    main()
