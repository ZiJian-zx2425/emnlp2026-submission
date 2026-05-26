#!/usr/bin/env bash
#SBATCH --job-name=final_readm_blue10
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=04:00:00

set -euo pipefail

ROOT=/path/to/project
cd "${ROOT}"
mkdir -p logs final_result/admissionv4_readmission_test1_docs

/usr/bin/python3 \
  code/EHR_RAG_upload3/build_final_result_readmission_docs.py \
  --sample-size 10 \
  --seed 20260520 \
  --data-root "${ROOT}/results_all/s1_ehrshot_admissionv4" \
  --model-path "${ROOT}/paper/research/analyses/admissionv4_readmission_lr_variants/l2_lbfgs_C1/linear_model_arrays.npz" \
  --notes-path /path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz \
  --out-root "${ROOT}/final_result/admissionv4_readmission_test1_docs" \
  --num-shards 1 \
  --shard-index 0
