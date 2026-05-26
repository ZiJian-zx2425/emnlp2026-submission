#!/usr/bin/env bash
#SBATCH --job-name=vanilla_tfidf_prep
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=8
#SBATCH --mem=64gb
#SBATCH --time=04:00:00

set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
TASK_KEY="${TASK_KEY:?Set TASK_KEY=readmission30|mortality30}"
MAX_FEATURES="${MAX_FEATURES:-100000}"
MIN_DF="${MIN_DF:-3}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"

cd "${ROOT}"
mkdir -p logs final_result/benchmark/vanilla_rag_tfidf_long_history

"${PY}" code/EHR_RAG_upload3_benchmark/vanilla_rag/prepare_tfidf_long_history_similar_prompts.py \
  --task-key "${TASK_KEY}" \
  --data-root "${ROOT}/results_all/s1_ehrshot_admissionv4" \
  --notes-path /path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz \
  --max-features "${MAX_FEATURES}" \
  --min-df "${MIN_DF}" \
  --query-batch-size "${QUERY_BATCH_SIZE}"
