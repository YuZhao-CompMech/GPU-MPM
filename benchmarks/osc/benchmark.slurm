#!/bin/bash
# Time the solver on one data-centre GPU and on the CPU cores beside it.
#     sbatch -M cardinal -A <project> benchmarks/osc/benchmark.slurm      H100
#     sbatch -M ascend   -A <project> benchmarks/osc/benchmark.slurm      A100
#SBATCH --job-name=gpumpm
#SBATCH --nodes=1
#SBATCH --ntasks-per-node=1
#SBATCH --cpus-per-task=24
#SBATCH --gpus-per-node=1
#SBATCH --time=00:30:00
#SBATCH --output=%x_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/lmod.sh 2>/dev/null || true
module load python/3.12
export PYTHONPATH="$PWD/src" WARP_CACHE_PATH="$TMPDIR/warp" PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
OUT="results/osc/$SLURM_CLUSTER_NAME"
mkdir -p "$OUT"
{
  date -Is
  nvidia-smi --query-gpu=name,driver_version,memory.total,power.limit,ecc.mode.current --format=csv
  lscpu | grep -E "Model name|Socket|Core\(s\)|MHz|L3|NUMA node\(s\)"
  echo "cores: $(nproc)"
  $PY -c "import platform, numpy, warp; print(platform.python_version(), numpy.__version__, warp.__version__)"
} > "$OUT/machine.txt"
cat "$OUT/machine.txt"
$PY -m unittest discover -s tests -t . 2>&1 | tee "$OUT/tests.txt"
$PY benchmarks/solid_profile.py --cells 16 32 48 96 --out "$OUT"
$PY benchmarks/solid_profile.py --device cpu --cells 48 --orders lattice --threads 1 6 12 --out "$OUT/cpu48"
$PY benchmarks/solid_profile.py --device cpu --cells 96 --orders lattice --threads 6 12 24 --out "$OUT/cpu96"
$PY examples/taylor.py --cases linear --out "$OUT/taylor"
date -Is
