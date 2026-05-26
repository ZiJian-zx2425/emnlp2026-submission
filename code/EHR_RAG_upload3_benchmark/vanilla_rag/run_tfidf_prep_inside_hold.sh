#!/usr/bin/env bash
set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/aki_data_processing/emnlp_rag_gemma_qwen35/bin/python"
SCRIPT="${ROOT}/code/EHR_RAG_upload3_benchmark/vanilla_rag/prepare_tfidf_long_history_similar_prompts.py"
NOTES="/path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz"
MAX_FEATURES="${MAX_FEATURES:-100000}"
MIN_DF="${MIN_DF:-3}"
QUERY_BATCH_SIZE="${QUERY_BATCH_SIZE:-64}"

cd "${ROOT}"
mkdir -p logs final_result/benchmark/vanilla_rag_tfidf_long_history

echo "started_at=$(date -Is)"
echo "host=$(hostname)"
echo "max_features=${MAX_FEATURES} min_df=${MIN_DF} query_batch_size=${QUERY_BATCH_SIZE}"

for task in readmission30 mortality30; do
  echo "task=${task} started_at=$(date -Is)"
  "${PY}" "${SCRIPT}" \
    --task-key "${task}" \
    --data-root "${ROOT}/results_all/s1_ehrshot_admissionv4" \
    --notes-path "${NOTES}" \
    --max-features "${MAX_FEATURES}" \
    --min-df "${MIN_DF}" \
    --query-batch-size "${QUERY_BATCH_SIZE}"
  echo "task=${task} finished_at=$(date -Is)"
done

echo "all_tasks_finished_at=$(date -Is)"
echo "keeping worker process alive; allocation job 32927064 remains held by its batch sleep."
sleep 48h
