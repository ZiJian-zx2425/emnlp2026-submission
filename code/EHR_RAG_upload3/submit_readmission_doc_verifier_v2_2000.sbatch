#!/bin/bash
#SBATCH --job-name=docv2_2k
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --array=0-19
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=06:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/.conda/envs/akienv/bin/python3.13}"
ROOT="/path/to/project"
CODE3="${ROOT}/code/EHR_RAG_upload3"
OUT_DIR="${ROOT}/paper/research/analyses/readmission_doc_verifier_2000_v2"
PROMPT_PATH="${ROOT}/results_all/s1_ehrshot/batch_0_19/Readmission30d/outcome_codex_gpt55_D_trace_A_top10_repLR2000/prompts/prompts_test2000.jsonl"

cd "${ROOT}"
mkdir -p "${OUT_DIR}/raw" "${ROOT}/logs"

"${PYTHON_BIN}" "${CODE3}/build_readmission_doc_verifier_v2.py" \
  --out-dir "${OUT_DIR}" \
  --prompt-path "${PROMPT_PATH}" \
  --num-shards 20 \
  --shard-index "${SLURM_ARRAY_TASK_ID}" \
  --model gpt-5.5
