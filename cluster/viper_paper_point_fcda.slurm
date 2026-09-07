#!/bin/bash -l
#SBATCH --job-name=fcda-point
#SBATCH --constraint=apu
#SBATCH --gres=gpu:1
#SBATCH --time=00:20:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-9%10
#SBATCH --output=logs/viper-point-fcda-%A_%a.out

set -euo pipefail

module purge
module load gcc/14 rocm/6.3

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
export PYTHONUNBUFFERED=1

experiments=(
  fcda_gat_paper_point_kfold
  full_node_fcda_gat_paper_point_kfold
)
seeds=(7 42 2026 3407 12345)

experiment_index=$((SLURM_ARRAY_TASK_ID / ${#seeds[@]}))
seed_index=$((SLURM_ARRAY_TASK_ID % ${#seeds[@]}))
experiment=${experiments[$experiment_index]}
seed=${seeds[$seed_index]}

echo "array_task=${SLURM_ARRAY_TASK_ID} experiment=${experiment} seed=${seed}"
/ptmp/jiya/cpgnn-rocm/bin/python - <<'PY'
import torch
print("torch", torch.__version__)
print("hip", torch.version.hip)
print("cuda_api_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("ROCm accelerator is unavailable inside the allocated APU job")
print("gpu", torch.cuda.get_device_name(0))
PY

PYTHONPATH=.:${PYTHONPATH:-} /ptmp/jiya/cpgnn-rocm/bin/python -m fcda_gat.cli train-one \
  --protocol configs/paper_point_fcda_protocol.json \
  --experiment "${experiment}" \
  --seed "${seed}"
