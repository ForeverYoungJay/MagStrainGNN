#!/bin/bash
#SBATCH --job-name=fcda-smoke
#SBATCH --partition=gpu
#SBATCH --account=mpd_gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/raven-smoke-%j.out

set -euo pipefail

module purge
module load anaconda/3/2021.11
module load pytorch/gpu-cuda-11.6/1.11.0

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

python - <<'PY'
import torch
print("torch", torch.__version__)
print("cuda_build", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable inside the allocated GPU job")
print("gpu", torch.cuda.get_device_name(0))
PY

PYTHONPATH=.:${PYTHONPATH:-} python -m fcda_gat.cli train --config configs/smoke.json
