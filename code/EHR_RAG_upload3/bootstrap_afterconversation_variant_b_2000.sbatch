#!/usr/bin/env bash
#SBATCH --job-name=boot_vb2000
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=2
#SBATCH --mem=16gb
#SBATCH --time=02:00:00

set -euo pipefail

ROOT=/path/to/project
cd "${ROOT}"
mkdir -p logs

/usr/bin/python3 code/EHR_RAG_upload3/bootstrap_afterconversation_variant_b_2000.py \
  --n-bootstrap "${N_BOOTSTRAP:-5000}" \
  --seed "${SEED:-20260520}"
