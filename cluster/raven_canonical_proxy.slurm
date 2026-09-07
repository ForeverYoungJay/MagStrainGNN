#!/bin/bash
#SBATCH --job-name=fcda-cqproxy
#SBATCH --partition=gpu
#SBATCH --account=mpd_gpu
#SBATCH --gres=gpu:a100:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-74%8
#SBATCH --output=logs/raven-cqproxy-%A_%a.out

set -euo pipefail

module purge
module load anaconda/3/2021.11
module load pytorch/gpu-cuda-11.6/1.11.0

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
export PYTHONUNBUFFERED=1

read -r experiment seed total_runs < <(python - <<'PY'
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
python - <<'PY'
import torch, numpy
print("torch", torch.__version__)
print("numpy", numpy.__version__)
print("cuda_build", torch.version.cuda)
print("cuda_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("CUDA is unavailable inside the allocated GPU job")
print("gpu", torch.cuda.get_device_name(0))
PY

PYTHONPATH=.:${PYTHONPATH:-} python -m fcda_gat.cli train-one \
  --protocol configs/canonical_proxy_protocol.json \
  --experiment "${experiment}" \
  --seed "${seed}"
