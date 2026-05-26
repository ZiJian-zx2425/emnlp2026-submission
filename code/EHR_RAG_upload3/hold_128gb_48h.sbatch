#!/usr/bin/env bash
#SBATCH --job-name=hold128g
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=8
#SBATCH --mem=128gb
#SBATCH --time=48:00:00

set -euo pipefail

echo "SLURM_JOB_ID=${SLURM_JOB_ID}"
echo "SLURM_JOB_NODELIST=${SLURM_JOB_NODELIST}"
echo "hostname=$(hostname)"
echo "hostname -I=$(hostname -I || true)"
echo "started_at=$(date -Is)"
echo "This job intentionally sleeps to hold a 128GB CPU allocation."
echo "Attach with: ssh $(hostname)"
echo "Or use: srun --jobid ${SLURM_JOB_ID} --pty bash -l"

sleep 48h
