#!/bin/bash
# Time the CPU version on a whole node, one thread per core. The nodes of the "cache" partition
# use their fast on-package memory without further settings.
#     sbatch -M cardinal -A <project> -p cache benchmarks/osc/cpu_node.slurm
#SBATCH --job-name=gpumpm-cpu
#SBATCH --nodes=1
#SBATCH --exclusive
#SBATCH --time=00:40:00
#SBATCH --output=%x_%j.log
set -euo pipefail
cd "$SLURM_SUBMIT_DIR"
source /etc/profile.d/lmod.sh 2>/dev/null || true
module load python/3.12
export PYTHONPATH="$PWD/src" WARP_CACHE_PATH="$TMPDIR/warp" PYTHONDONTWRITEBYTECODE=1
PY=.venv/bin/python
OUT="results/osc/${SLURM_CLUSTER_NAME}_cpu"
mkdir -p "$OUT"
{
  date -Is
  lscpu | grep -E "Model name|Socket|Core\(s\)|Thread|L2|L3|NUMA"
  numactl --hardware | grep -E "available|size"
  echo "cores: $(nproc)"
  gfortran --version | head -1
} > "$OUT/machine.txt"
cat "$OUT/machine.txt"
bench() { $PY benchmarks/solid_profile.py --device cpu --orders lattice "$@"; }
FULL=$(nproc)
rm -f src/gpumpm/libteam.so
bench --cells 96 --threads 24 $FULL --precision fp64 --out "$OUT/python_threads"
gfortran -O2 -fopenmp -shared -fPIC src/gpumpm/team.f90 -o src/gpumpm/libteam.so
$PY -m unittest tests.test_mechanical tests.test_thermomechanical 2>&1 | tee "$OUT/tests.txt"
bench --cells 48 --threads 1 12 24 48 $FULL --out "$OUT/openmp48"
bench --cells 96 --threads 12 24 48 $FULL --out "$OUT/openmp96"
numactl --membind=0 $PY benchmarks/solid_profile.py --device cpu --orders lattice --cells 96 --precision fp64 \
  --threads 12 24 $FULL --out "$OUT/one_memory_domain"
date -Is
