#!/bin/bash
# Time the Johnson-Cook solver on one GPU, or on a whole CPU node.
#     sbatch -M cardinal -A <project> --gpus-per-node=1 --cpus-per-task=24 benchmarks/osc/metal.slurm cuda:0
# Do not run two CPU jobs in one folder at the same time: each builds libteam.so there.
#     sbatch -M cardinal -A <project> -p cache --exclusive benchmarks/osc/metal.slurm cpu
#SBATCH --job-name=gpumpm-metal
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --time=00:12:00
#SBATCH --output=%x_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/lmod.sh 2>/dev/null || true
module load python/3.12
export PYTHONPATH="$PWD/src" WARP_CACHE_PATH="$TMPDIR/warp" PYTHONDONTWRITEBYTECODE=1
OUT="results/osc/${SLURM_CLUSTER_NAME}_metal/${1%%:*}"
mkdir -p "$OUT"
THREADS=1
if [ "$1" = cpu ]; then
  gfortran -O2 -fopenmp -shared -fPIC src/gpumpm/team.f90 -o src/gpumpm/libteam.so
  THREADS="24 48 $(nproc)"
fi
{
  date -Is
  nvidia-smi --query-gpu=name,driver_version --format=csv 2>/dev/null || true
  lscpu | grep -E "Model name|Socket|Core\(s\)|NUMA node\(s\)"
  echo "cores: $(nproc)"
  echo "job: partition $SLURM_JOB_PARTITION, $SLURM_CPUS_ON_NODE CPUs, exclusive: $(scontrol show job "$SLURM_JOB_ID" | grep -o 'OverSubscribe=[^ ]*' || true)"
} | tee "$OUT/machine.txt"
.venv/bin/python -m unittest tests.test_mechanical tests.test_thermomechanical 2>&1 | tee "$OUT/tests.txt"     # stops the job on failure
for cells in ${CELLS:-32}; do
  .venv/bin/python benchmarks/metal_profile.py --devices "$1" --cells $cells --threads $THREADS --out "$OUT/cells$cells" \
    | tee "$OUT/cells$cells.txt"
done
date -Is
