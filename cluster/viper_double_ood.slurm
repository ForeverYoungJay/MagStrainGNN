#!/bin/bash -l
#SBATCH --job-name=fcda-double-ood
#SBATCH --account=mpd_apu
#SBATCH --partition=apu1
#SBATCH --gres=gpu:1
#SBATCH --time=00:30:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=0-34%10
#SBATCH --output=logs/viper-double-ood-%A_%a.out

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
protocol = json.load(open("configs/double_ood_protocol.json", encoding="utf-8"))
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
PYTHONPATH=.:${PYTHONPATH:-} "${PYTHON}" -m fcda_gat.cli train-one \
  --protocol configs/double_ood_protocol.json \
  --experiment "${experiment}" \
  --seed "${seed}"
