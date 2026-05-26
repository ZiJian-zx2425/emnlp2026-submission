#!/bin/bash
#SBATCH --job-name=readm_story_rep
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=01:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
TRACE_ROOT="${ROOT}/paper/research/analyses/trace"
EXP_ROOT="${TRACE_ROOT}/expanded_0_59_readmission500"
OUT_ROOT="${EXP_ROOT}/storyline_judge_pilot100"
QUERY_TRACE_DIR="${TRACE_ROOT}/readmission_repLR500_trace500_B_top30_5shard_clean"
CANDIDATE_TRACE_DIR="${EXP_ROOT}/candidate_traces_top30"
ANALYSIS_DIR="${TRACE_ROOT}/expanded_0_59_readmission100_storyline_judge_analysis_repaired"
L0_PILOT="${OUT_ROOT}/baseline_l0_top5_pilot100.jsonl"

cd "${ROOT}"
mkdir -p "${ANALYSIS_DIR}"

for variant in anchor70_story30 anchor50_story50 story_only; do
  "${PYTHON_BIN}" "${CODE3}/repair_selected_trace_evidence.py" \
    --input-jsonl "${OUT_ROOT}/${variant}/top5_trace_evidence.jsonl" \
    --query-trace-dir "${QUERY_TRACE_DIR}" \
    --candidate-trace-dir "${CANDIDATE_TRACE_DIR}" \
    --out-jsonl "${OUT_ROOT}/${variant}/top5_trace_evidence.repaired.jsonl" \
    --top-factor-k 12
done

"${PYTHON_BIN}" "${CODE3}/analyze_trace_retrieval_quality.py" \
  --input \
    "${L0_PILOT}" \
    "${OUT_ROOT}/anchor70_story30/top5_trace_evidence.repaired.jsonl" \
    "${OUT_ROOT}/anchor50_story50/top5_trace_evidence.repaired.jsonl" \
    "${OUT_ROOT}/story_only/top5_trace_evidence.repaired.jsonl" \
  --name \
    repLR100_exp0_59_L0_top5 \
    repLR100_storyline_anchor70_story30_repaired \
    repLR100_storyline_anchor50_story50_repaired \
    repLR100_storyline_story_only_repaired \
  --out-dir "${ANALYSIS_DIR}" \
  --n-bootstrap 1000

echo "Repaired analysis written to ${ANALYSIS_DIR}"
