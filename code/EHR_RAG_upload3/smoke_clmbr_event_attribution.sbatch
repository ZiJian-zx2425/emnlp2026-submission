#!/bin/bash
#SBATCH --job-name=clmbr_attr_smoke
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=4
#SBATCH --gres=gpu:1
#SBATCH --mem=64gb
#SBATCH --time=01:00:00
#SBATCH --account=ACCOUNT_NAME
#SBATCH --qos=QOS_NAME
set -euo pipefail
module load conda
conda activate /path/to/workspace/aki_data_processing/conda25
PY=/path/to/workspace/aki_data_processing/conda25/bin/python
$PY /path/to/project/code/EHR_RAG_upload3/smoke_clmbr_event_attribution.py
