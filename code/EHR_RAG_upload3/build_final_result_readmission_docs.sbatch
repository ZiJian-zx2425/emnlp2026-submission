#!/usr/bin/env bash
#SBATCH --job-name=final_readm_docs
#SBATCH --output=/path/to/project/logs/%x_%A_%a.out
#SBATCH --error=/path/to/project/logs/%x_%A_%a.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=4
#SBATCH --mem=64gb
#SBATCH --time=08:00:00
#SBATCH --array=0-9%4

set -euo pipefail

cd /path/to/project
mkdir -p logs final_result/admissionv4_readmission_test500_docs/documents

/usr/bin/python3 \
  code/EHR_RAG_upload3/build_final_result_readmission_docs.py \
  --sample-size 500 \
  --seed 20260520 \
  --data-root /path/to/project/results_all/s1_ehrshot_admissionv4 \
  --model-path /path/to/project/paper/research/analyses/admissionv4_readmission_lr_variants/l2_lbfgs_C1/linear_model_arrays.npz \
  --notes-path /path/to/restricted_data/MIMICIVnotes/physionet.org/files/mimic-iv-note/2.2/note/discharge.csv.gz \
  --out-root /path/to/project/final_result/admissionv4_readmission_test500_docs \
  --num-shards 10 \
  --shard-index "${SLURM_ARRAY_TASK_ID}"
