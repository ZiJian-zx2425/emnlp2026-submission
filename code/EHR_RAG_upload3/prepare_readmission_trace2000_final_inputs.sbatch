#!/bin/bash
#SBATCH --job-name=prep_tr2k_final
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=16gb
#SBATCH --time=02:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

ROUTE="${ROUTE:?Set ROUTE=A or B}"
PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/conda25/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"
TASK_ROOT="${ROOT}/Readmission30d"
TRACE_ROOT="/path/to/project/paper/research/analyses/trace"

if [[ "${ROUTE}" == "A" ]]; then
  TRACE_DIR="${TRACE_ROOT}/readmission_repLR2000_trace2000_A_top10_10shard"
  RUN_DIR="${TASK_ROOT}/outcome_codex_gpt55_D_trace_A_top10_repLR2000"
  CANDIDATE_LIMIT=10
  ARM="D_trace_A_top10"
elif [[ "${ROUTE}" == "B" ]]; then
  TRACE_DIR="${TRACE_ROOT}/readmission_repLR2000_trace2000_B_top30_10shard"
  RUN_DIR="${TASK_ROOT}/outcome_codex_gpt55_D_trace_B_top30_repLR2000"
  CANDIDATE_LIMIT=30
  ARM="D_trace_B_top30"
else
  echo "[error] ROUTE must be A or B, got ${ROUTE}" >&2
  exit 2
fi

EVIDENCE="${TRACE_DIR}/top5_trace_evidence.jsonl"
RERANK="${TRACE_DIR}/rerank_decisions_trace_top5.jsonl"
PROMPTS="${RUN_DIR}/prompts/prompts_test2000.jsonl"
mkdir -p "${RUN_DIR}/prompts"

echo "===================================================================="
echo "Date:            $(date)"
echo "Host:            $(hostname)"
echo "ROUTE:           ${ROUTE}"
echo "TRACE_DIR:       ${TRACE_DIR}"
echo "RUN_DIR:         ${RUN_DIR}"
echo "CANDIDATE_LIMIT: ${CANDIDATE_LIMIT}"
echo "===================================================================="

"${PYTHON_BIN}" "${CODE3}/build_trace_evidence_top5.py" \
  --trace-dir "${TRACE_DIR}" \
  --out-jsonl "${EVIDENCE}" \
  --out-rerank-decisions "${RERANK}" \
  --candidate-limit "${CANDIDATE_LIMIT}" \
  --top-k 5 \
  --top-factor-k 12

"${PYTHON_BIN}" "${CODE3}/build_trace_final_prompts.py" \
  --root "${ROOT}" \
  --task Readmission30d \
  --evidence-jsonl "${EVIDENCE}" \
  --out-prompts "${PROMPTS}" \
  --arm "${ARM}"

echo "[counts] evidence=$(wc -l < "${EVIDENCE}") prompts=$(wc -l < "${PROMPTS}")"
echo "Done $(date)"
