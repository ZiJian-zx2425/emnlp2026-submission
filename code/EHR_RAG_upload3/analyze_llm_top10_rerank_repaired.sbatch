#!/bin/bash
#SBATCH --job-name=readm_llm_rep_an
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=02:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
EXP_ROOT="${ROOT}/paper/research/analyses/trace/expanded_0_59_readmission500"
OUT_DIR="${ROOT}/paper/research/analyses/trace/expanded_0_59_readmission500_llm_top10_analysis_repaired"
cd "${ROOT}"
mkdir -p "${OUT_DIR}"

"${PYTHON_BIN}" "${CODE3}/analyze_trace_retrieval_quality.py" \
  --input \
    paper/research/analyses/trace/l0_logit_neighbor_readmission/repLR500_L0_top30.jsonl \
    "${EXP_ROOT}/l0/expanded_L0_top30.jsonl" \
    "${EXP_ROOT}/experimental_rerank/l0_heavy_adaptive_tiebreak/top5_trace_evidence.jsonl" \
    "${EXP_ROOT}/experimental_rerank/l0_safe_mechanism_boost/top5_trace_evidence.jsonl" \
    "${EXP_ROOT}/llm_top10_rerank/attr_only/top5_trace_evidence.repaired.jsonl" \
    "${EXP_ROOT}/llm_top10_rerank/doc_only/top5_trace_evidence.repaired.jsonl" \
    "${EXP_ROOT}/llm_top10_rerank/attr_doc_interaction/top5_trace_evidence.repaired.jsonl" \
  --name \
    repLR500_L0_top30_0_19 \
    repLR500_exp0_59_L0_top30 \
    repLR500_exp0_59_XR_l0_heavy_adaptive_tiebreak \
    repLR500_exp0_59_XR_l0_safe_mechanism_boost \
    repLR500_exp0_59_LLM_attr_only_top10_repaired \
    repLR500_exp0_59_LLM_doc_only_top10_repaired \
    repLR500_exp0_59_LLM_attr_doc_interaction_top10_repaired \
  --out-dir "${OUT_DIR}" \
  --n-bootstrap 1000

echo "Done $(date)"
