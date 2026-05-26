#!/usr/bin/env bash
#SBATCH --job-name=mort30_2k_prep
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=32gb
#SBATCH --time=02:00:00

set -euo pipefail

ROOT="/path/to/project"
PY="/path/to/workspace/.conda/envs/akienv/bin/python3.13"

cd "${ROOT}"
mkdir -p logs final_result_afterconversation/mortality30_step1_test2000

"${PY}" code/EHR_RAG_upload3/prepare_afterconversation_mortality30_step1.py \
  --case-index "${ROOT}/final_result/admissionv4_mortality30_test2000_docs/case_index.jsonl" \
  --notes-path /path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz \
  --out-dir "${ROOT}/final_result_afterconversation/mortality30_step1_test2000" \
  --top-k 5
