#!/bin/bash
#SBATCH --job-name=mine_features_kb
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=02:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

# Mine task-specific feature KB (marginal stats + XGBoost SHAP) for one task.
#
# Required env:
#   TASK   one of {Readmission30d, LongLengthOfStay, ICUTransfer}

TASK="${TASK:?Set TASK=Readmission30d|LongLengthOfStay|ICUTransfer}"

PYTHON_BIN="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
CODE3="/path/to/project/code/EHR_RAG_upload3"
TASK_ROOT="/path/to/project/results_all/s1_ehrshot/batch_0_19/${TASK}"

INPUT="${TASK_ROOT}/dataset_all.jsonl"
OUT_DIR="${TASK_ROOT}/feature_importance"
mkdir -p "${OUT_DIR}"

echo "===================================================================="
echo "Host:    $(hostname)"
echo "Date:    $(date)"
echo "Job:     ${SLURM_JOB_NAME:-<local>} (${SLURM_JOB_ID:-na})"
echo "TASK:    ${TASK}"
echo "INPUT:   ${INPUT}"
echo "OUT_DIR: ${OUT_DIR}"
echo "===================================================================="

# Only xgboost is needed (SHAP via xgboost.pred_contribs, no shap-lib dependency)
${PYTHON_BIN} -c "import xgboost; print(f'xgboost={xgboost.__version__}')" \
  || { echo "[ERR] xgboost not installed in ${PYTHON_BIN}" >&2;
       echo "      try: ${PYTHON_BIN} -m pip install xgboost" >&2;
       exit 2; }

${PYTHON_BIN} "${CODE3}/mine_features_kb.py" \
    --input "${INPUT}" \
    --task "${TASK}" \
    --out-dir "${OUT_DIR}" \
    --min-prev 0.005 \
    --min-log-lr 0.3

echo ""
echo "✅ Done $(date)"
echo "Outputs in: ${OUT_DIR}"
