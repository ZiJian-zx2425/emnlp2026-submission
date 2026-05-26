#!/bin/bash
#SBATCH --job-name=build_ehrshot_pl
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
PYTHON_BIN="${PYTHON_BIN:-/path/to/workspace/aki_data_processing/conda25/bin/python}"
CODE_ROOT="/path/to/project/code/EHR_RAG_upload3"
DATA_DIR="${DATA_DIR:-/path/to/workspace/mimicIV/mimiciv22output/data}"
OUT_ROOT="${OUT_ROOT:-/path/to/project/results_all/s1_ehrshot_patientlevel/batch_0_19}"
SHARD_START="${SHARD_START:-0}"
SHARD_END="${SHARD_END:-19}"
TASKS="${TASKS:-}"
mkdir -p "$OUT_ROOT"
CMD=("${PYTHON_BIN}" "$CODE_ROOT/build_ehrshot_moredemo_patientlevel.py" --data-dir "$DATA_DIR" --out-root "$OUT_ROOT" --shard-start "$SHARD_START" --shard-end "$SHARD_END" --device cuda)
if [[ -n "$TASKS" ]]; then
  CMD+=(--tasks "$TASKS")
fi
"${CMD[@]}"
