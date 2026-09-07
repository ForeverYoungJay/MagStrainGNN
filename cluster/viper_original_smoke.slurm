#!/bin/bash -l
#SBATCH --job-name=original-smoke
#SBATCH --partition=apudev
#SBATCH --constraint=apu
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/viper-original-smoke-%j.out

set -euo pipefail
module purge
module load gcc/14 rocm/6.3
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs

/ptmp/jiya/cpgnn-rocm/bin/python - <<'PY'
import torch
print("torch", torch.__version__, "hip", torch.version.hip)
print("cuda_api_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("ROCm accelerator is unavailable")
print("gpu", torch.cuda.get_device_name(0))
PY

PYTHONPATH=.:${PYTHONPATH:-} /ptmp/jiya/cpgnn-rocm/bin/python -m fcda_gat.cli train \
  --config configs/original_smoke.json
