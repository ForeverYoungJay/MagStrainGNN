#!/bin/bash -l
#SBATCH --job-name=original-gcn
#SBATCH --constraint=apu
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-19%8
#SBATCH --output=logs/viper-original-%A_%a.out

set -euo pipefail

module purge
module load gcc/14 rocm/6.3

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
export PYTHONUNBUFFERED=1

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
  --protocol configs/original_protocol.json \
  --experiment "${experiment}" \
  --seed "${seed}"
