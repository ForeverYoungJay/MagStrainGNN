#!/bin/bash -l
#SBATCH --job-name=author-seed
#SBATCH --constraint=apu
#SBATCH --gres=gpu:1
#SBATCH --time=01:00:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=32G
#SBATCH --array=0-1%2
#SBATCH --output=logs/viper-author-seed-%A_%a.out

set -euo pipefail
module purge
module load gcc/14 rocm/6.3
cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
export PYTHONUNBUFFERED=1

experiments=(
  paper_corrected_gcn_paper_compatible
  github_corrected_gcn_paper_compatible
)
experiment=${experiments[$SLURM_ARRAY_TASK_ID]}

PYTHONPATH=.:${PYTHONPATH:-} /ptmp/jiya/cpgnn-rocm/bin/python -m fcda_gat.cli train-one \
  --protocol configs/original_protocol.json \
  --experiment "${experiment}" \
  --seed 124
