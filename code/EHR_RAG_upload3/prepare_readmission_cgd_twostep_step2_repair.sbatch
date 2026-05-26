#!/usr/bin/env bash
#SBATCH --job-name=prep_cgd_s2_rep
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=1
#SBATCH --mem=4gb
#SBATCH --time=00:10:00
set -euo pipefail

ROOT="/path/to/project"
OUT_ROOT="${OUT_ROOT:-${ROOT}/paper/research/analyses/readmission_cgd_twostep_500}"

cd "${ROOT}"
/path/to/workspace/aki_data_processing/conda25/bin/python \
  code/EHR_RAG_upload3/prepare_readmission_cgd_twostep_step2_repair.py \
  --root "${OUT_ROOT}"
