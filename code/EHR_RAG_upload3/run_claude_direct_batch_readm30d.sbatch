#!/bin/bash
#SBATCH --job-name=claude_readm30d
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=08:00:00
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"

# Put bun (and claude CLI) on PATH
export PATH="$HOME/.bun/bin:$PATH"

PROMPTS_JSONL="/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d/outcome_claude_sonnet_proba_long_pilot200/prompts/prompts_val0_200_test0_200.jsonl"
RAW_JSONL="/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d/outcome_claude_sonnet_proba_long_pilot200/raw/raw_val0_200_test0_200.jsonl"

echo "===================================================================="
echo "Host:  $(hostname)"
echo "Date:  $(date)"
echo "Job:   ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "Prompts: ${PROMPTS_JSONL}"
echo "Raw:     ${RAW_JSONL}"
echo "===================================================================="

n_prompts=$(wc -l < "${PROMPTS_JSONL}")
n_done=0
[[ -s "${RAW_JSONL}" ]] && n_done=$(wc -l < "${RAW_JSONL}")
echo "Prompts: ${n_prompts}  Already done: ${n_done}"

if (( n_done >= n_prompts )); then
  echo "Already complete. Exiting."
  exit 0
fi

mkdir -p "$(dirname "${RAW_JSONL}")"

${PYTHON_BIN} "${CODE3}/run_claude_direct_batch.py" \
  --prompts-jsonl "${PROMPTS_JSONL}" \
  --raw-jsonl     "${RAW_JSONL}" \
  --model         "claude-sonnet-4-6" \
  --sleep         0.3

echo ""
echo "Final row count: $(wc -l < "${RAW_JSONL}")"
echo "✅ Done: $(date)"
