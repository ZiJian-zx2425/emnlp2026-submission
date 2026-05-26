#!/bin/bash
#SBATCH --job-name=rerun_mort_D_fails
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:30:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

CLAUDE_HOME="${CLAUDE_HOME:-/path/to/workspace/claude_account3}"
export HOME="${CLAUDE_HOME}"
export PATH="$HOME/.bun/bin:<LOCAL_HOME>/.bun/bin:$PATH"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
BASE="/path/to/project/results_all/s1_ehrshot/batch_0_19/MortalityNextAdmission/outcome_claude_opus_D_logitbucket_test100"

PROMPTS="${BASE}/rerun_parse_fail_prompts.jsonl"
RAW="${BASE}/rerun_parse_fail_raw_account3.jsonl"

rm -f "${RAW}"

echo "===================================================================="
echo "Date:        $(date)"
echo "Host:        $(hostname)"
echo "HOME:        ${HOME}"
echo "PROMPTS:     ${PROMPTS}"
echo "RAW:         ${RAW}"
echo "===================================================================="

"${PYTHON_BIN}" "${CODE3}/run_claude_row_inference.py" \
    --prompts "${PROMPTS}" \
    --raw     "${RAW}" \
    --model   "claude-opus-4-7" \
    --delay   1.0

echo "Done $(date)"
