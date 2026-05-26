#!/bin/bash
#SBATCH --job-name=claude_readm_batch
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=08:00:00
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

echo "===================================================================="
echo "Host:    $(hostname)"
echo "Date:    $(date)"
echo "Job:     ${SLURM_JOB_NAME:-local} (${SLURM_JOB_ID:-na})"
echo "===================================================================="

export PATH="$HOME/.bun/bin:$PATH"

PROMPTS="/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d/outcome_claude_sonnet_thinking_proba_short_pilot200/prompts/prompts_val0_200_test0_200.jsonl"
RAW="/path/to/project/results_all/s1_ehrshot/batch_0_19/Readmission30d/outcome_claude_sonnet_thinking_proba_short_pilot200/raw/raw_val0_200_test0_200.jsonl"
SCRIPT="/path/to/project/code/EHR_RAG_upload3/run_claude_api_batch.py"

mkdir -p "$(dirname "${RAW}")"

python3 "${SCRIPT}" "${PROMPTS}" "${RAW}"

echo "===================================================================="
echo "Final line count: $(wc -l < "${RAW}")"
echo "Done: $(date)"
echo "===================================================================="
