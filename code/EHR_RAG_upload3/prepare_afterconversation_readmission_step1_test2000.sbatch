#!/usr/bin/env bash
#SBATCH --job-name=readm_after_2000
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=48gb
#SBATCH --time=03:00:00

set -euo pipefail

ROOT=/path/to/project
OUT_DIR="${ROOT}/final_result_afterconversation/readmission_step1_test2000"

cd "${ROOT}"
mkdir -p logs "${OUT_DIR}"

/usr/bin/python3 \
  code/EHR_RAG_upload3/prepare_afterconversation_readmission_step1.py \
  --case-index "${ROOT}/final_result/admissionv4_readmission_test2000_docs/case_index.jsonl" \
  --notes-path /path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz \
  --out-dir "${OUT_DIR}" \
  --top-k 5
