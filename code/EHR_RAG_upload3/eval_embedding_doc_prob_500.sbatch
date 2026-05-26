#!/usr/bin/env bash
#SBATCH --job-name=eval_embdoc
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --cpus-per-task=2
#SBATCH --mem=8gb
#SBATCH --time=00:20:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail

ROOT="/path/to/project"
PYTHON_BIN="/path/to/workspace/.conda/envs/akienv/bin/python3.13"
CODE3="${ROOT}/code/EHR_RAG_upload3"
OUT_ROOT="${OUT_ROOT:-${ROOT}/paper/research/analyses/readmission_embedding_doc_prob_500}"

cd "${ROOT}"
for MODE in doc_evidence_prob doc_lr_anchor_prob; do
  RAW_FILES=("${OUT_ROOT}/${MODE}/raw"/raw.shard_*of10.jsonl)
  "${PYTHON_BIN}" "${CODE3}/eval_embedding_doc_prob.py" \
    --raw-jsonl "${RAW_FILES[@]}" \
    --prompts-jsonl "${OUT_ROOT}/${MODE}/prompts/prompts_test500.jsonl" \
    --out-csv "${OUT_ROOT}/${MODE}/results/metrics.${MODE}.all.csv" \
    --method "${MODE}_gpt55"
done
