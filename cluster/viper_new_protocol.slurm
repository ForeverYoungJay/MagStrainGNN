#!/bin/bash -l
#SBATCH --job-name=fcda-new
#SBATCH --constraint=apu
#SBATCH --gres=gpu:1
#SBATCH --time=00:40:00
#SBATCH --cpus-per-task=4
#SBATCH --mem=48G
#SBATCH --array=35-69%10
#SBATCH --output=logs/viper-new-%A_%a.out

set -euo pipefail

module purge || true
module load gcc/14 || true
module load rocm/6.3 || true

cd "${SLURM_SUBMIT_DIR}"
mkdir -p logs
export PYTHONUNBUFFERED=1

experiments=(
  topology_degree_features
  structural_node_features
  volume_attention_pooling
  field_virtual_node
  structural_volume_virtual_node
  positive_rate_integral
  structural_volume_virtual_rate_integral
  node_physics_proxy
  graph_physics_proxy
  node_graph_physics_proxy
  structural_physics_virtual_rate_integral
  canonical_quat_edges
  symmetry_orbit_edges
  structural_physics_orbit_rate_integral
)
seeds=(7 42 2026 3407 12345)

experiment_index=$((SLURM_ARRAY_TASK_ID / ${#seeds[@]}))
seed_index=$((SLURM_ARRAY_TASK_ID % ${#seeds[@]}))
experiment=${experiments[$experiment_index]}
seed=${seeds[$seed_index]}

echo "array_task=${SLURM_ARRAY_TASK_ID} experiment=${experiment} seed=${seed}"
/ptmp/jiya/cpgnn-rocm/bin/python - <<'PY'
import torch
import numpy
print("torch", torch.__version__)
print("numpy", numpy.__version__)
print("hip", torch.version.hip)
print("cuda_api_available", torch.cuda.is_available())
if not torch.cuda.is_available():
    raise SystemExit("ROCm accelerator is unavailable inside the allocated APU job")
print("gpu", torch.cuda.get_device_name(0))
PY

PYTHONPATH=.:${PYTHONPATH:-} /ptmp/jiya/cpgnn-rocm/bin/python -m fcda_gat.cli train-one \
  --protocol configs/new_protocol.json \
  --experiment "${experiment}" \
  --seed "${seed}"
