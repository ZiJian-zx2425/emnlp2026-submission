#!/usr/bin/env bash
#SBATCH --job-name=mimic22_full
#SBATCH --output=/path/to/project/logs/%x_%A.out
#SBATCH --error=/path/to/project/logs/%x_%A.err
#SBATCH --partition=hpg-default
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
#SBATCH --cpus-per-task=1
#SBATCH --mem=4gb
#SBATCH --time=24:00:00

set -euo pipefail

cd /path/to/project
mkdir -p logs

code/EHR_RAG_upload3/download_mimiciv22_full.sh
