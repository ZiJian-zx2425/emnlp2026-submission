#!/bin/bash
#SBATCH --job-name=build_ehrshot_pl_dbg1000
#SBATCH --partition=hpg-turin
#SBATCH --cpus-per-task=16
#SBATCH --gres=gpu:1
#SBATCH --mem=128gb
#SBATCH --time=24:00:00
#SBATCH --output=/path/to/project/logs/%x_%j.out
#SBATCH --error=/path/to/project/logs/%x_%j.err

set -euo pipefail

module load conda
conda activate /path/to/workspace/aki_data_processing/conda25

PYTHON_BIN="/path/to/workspace/aki_data_processing/conda25/bin/python"
CODE_ROOT="/path/to/project/code/EHR_RAG_upload3"
DATA_DIR="/path/to/workspace/mimicIV/mimiciv22output/data"
OUT_ROOT="/path/to/project/results_all/debug_ehrshot_patientlevel_small_1000"
TASKS="LongLengthOfStay,Readmission30d,ICUTransfer"

mkdir -p "$OUT_ROOT"

"$PYTHON_BIN" "$CODE_ROOT/build_ehrshot_moredemo_patientlevel.py" \
  --data-dir "$DATA_DIR" \
  --out-root "$OUT_ROOT" \
  --shard-start 0 \
  --shard-end 19 \
  --device cuda \
  --max-patients 1000 \
  --tasks "$TASKS"
