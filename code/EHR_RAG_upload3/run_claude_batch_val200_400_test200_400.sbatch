#!/bin/bash
#SBATCH --job-name=claude_LLoS_v200t200
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=16gb
#SBATCH --time=10:00:00
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

export PATH="$HOME/.bun/bin:$PATH"

PROMPTS_JSONL="/path/to/project/results_all/s1_ehrshot/batch_0_19/LongLengthOfStay/outcome_claude_sonnet_thinking_proba_short_pilot200/prompts/prompts_val200_400_test200_400.jsonl"
RAW_JSONL="/path/to/project/results_all/s1_ehrshot/batch_0_19/LongLengthOfStay/outcome_claude_sonnet_thinking_proba_short_pilot200/raw/raw_val200_400_test200_400.jsonl"
CODE3="/path/to/project/code/EHR_RAG_upload3"

echo "===================================================================="
echo "Host:     $(hostname)"
echo "Date:     $(date)"
echo "Job:      ${SLURM_JOB_NAME} (${SLURM_JOB_ID})"
echo "Prompts:  ${PROMPTS_JSONL}"
echo "Raw out:  ${RAW_JSONL}"
echo "===================================================================="

n_prompts=$(wc -l < "${PROMPTS_JSONL}")
n_raw=0
[[ -s "${RAW_JSONL}" ]] && n_raw=$(wc -l < "${RAW_JSONL}")
echo "Prompts: ${n_prompts}  Already done: ${n_raw}"

if (( n_raw >= n_prompts )); then
  echo "Nothing to do — raw already has ${n_raw}/${n_prompts} rows."
  exit 0
fi

bash "${CODE3}/run_ehrshot_claude_exec_batch.sh" "${PROMPTS_JSONL}" "${RAW_JSONL}"

n_final=$(wc -l < "${RAW_JSONL}")
echo "Done. Final raw row count: ${n_final}/${n_prompts}"
echo "Finished: $(date)"
