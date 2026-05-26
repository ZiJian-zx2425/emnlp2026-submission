#!/bin/bash
#SBATCH --job-name=baselines_matched500
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=02:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python}"
CODE3="/path/to/project/code/EHR_RAG_upload3"
ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19"

${PYTHON_BIN} "${CODE3}/run_baselines_matched500.py" \
    --root "${ROOT}" \
    --tasks LongLengthOfStay Readmission30d ICUTransfer \
    --claude-subdir outcome_claude_sonnet_proba_long_test500 \
    --out "${ROOT}/comparison_matched500.csv"

echo "✅ Done $(date)"
