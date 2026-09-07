#!/bin/bash
#SBATCH --job-name=original-gcn
#SBATCH --partition=gpu
#SBATCH --account=mpd_gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-19%8
#SBATCH --output=logs/raven-original-%A_%a.out

set -euo pipefail

module purge
module load anaconda/3/2021.11
module load pytorch/gpu-cuda-11.6/1.11.0

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

experiments=(
  paper_corrected_gcn_paper_compatible
  github_corrected_gcn_paper_compatible
  paper_corrected_gcn_structure_holdout
  github_corrected_gcn_structure_holdout
)
seeds=(7 42 2026 3407 12345)

experiment_index=$((SLURM_ARRAY_TASK_ID / ${#seeds[@]}))
seed_index=$((SLURM_ARRAY_TASK_ID % ${#seeds[@]}))
experiment=${experiments[$experiment_index]}
seed=${seeds[$seed_index]}

echo "array_task=${SLURM_ARRAY_TASK_ID} experiment=${experiment} seed=${seed}"
python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable inside the allocated GPU job")
print("gpu", torch.cuda.get_device_name(0))
PY

PYTHONPATH=.:${PYTHONPATH:-} python -m fcda_gat.cli train-one \
  --protocol configs/original_protocol.json \
  --experiment "${experiment}" \
  --seed "${seed}"
