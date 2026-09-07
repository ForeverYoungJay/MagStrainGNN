#!/bin/bash -l
#SBATCH --job-name=fcda-cqproxy
#SBATCH --constraint=apu
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-74%10
#SBATCH --output=logs/viper-cqproxy-%A_%a.out

set -euo pipefail

module purge || true
module load gcc/14 || true
module load rocm/6.3 || true

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
export PYTHONUNBUFFERED=1

PYTHON=/ptmp/jiya/cpgnn-rocm/bin/python

read -r experiment seed total_runs < <("${PYTHON}" - <<'PY'
import json, os
protocol = json.load(open("configs/canonical_proxy_protocol.json", encoding="utf-8"))
experiments = list(protocol["experiments"])
seeds = [int(seed) for seed in protocol["seeds"]]
task = int(os.environ["SLURM_ARRAY_TASK_ID"])
total = len(experiments) * len(seeds)
if task >= total:
    raise SystemExit(f"array task {task} is outside total runs {total}")
print(experiments[task // len(seeds)], seeds[task % len(seeds)], total)
PY
)

echo "array_task=${SLURM_ARRAY_TASK_ID}/${total_runs} experiment=${experiment} seed=${seed}"
"${PYTHON}" - <<'PY'
import torch, numpy
print("torch", torch.__version__)
print("numpy", numpy.__version__)
print("hip", torch.version.hip)
print("cuda_api_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("ROCm accelerator is unavailable inside the allocated APU job")
print("gpu", torch.cuda.get_device_name(0))
PY

PYTHONPATH=.:${PYTHONPATH:-} "${PYTHON}" -m fcda_gat.cli train-one \
  --protocol configs/canonical_proxy_protocol.json \
  --experiment "${experiment}" \
  --seed "${seed}"
