#!/bin/bash -l
#SBATCH --job-name=original-bench
#SBATCH --partition=apudev
#SBATCH --constraint=apu
#SBATCH --gres=gpu:1
#SBATCH --time=00:15:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --output=logs/viper-original-benchmark-%j.out

set -euo pipefail
module purge
module load gcc/14 rocm/6.3
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
export PYTHONUNBUFFERED=1

PYTHONPATH=.:${PYTHONPATH:-} /ptmp/jiya/cpgnn-rocm/bin/python - <<'PY'
from fcda_gat.config import load_config
from fcda_gat.train import train_experiment

config = load_config("configs/original_smoke.json")
config.training.epochs = 100
config.training.output_dir = "outputs/original-benchmark-viper"
print(train_experiment(config))
PY
