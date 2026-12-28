#!/bin/bash
# One-time setup on an OSC login node (Ascend and Cardinal share the home directory).
#     bash benchmarks/osc/setup.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
source /etc/profile.d/lmod.sh 2>/dev/null || true
module load python/3.12
python -m venv .venv
.venv/bin/python -m pip install --quiet --no-cache-dir "numpy<3" warp-lang==1.20.1
.venv/bin/python -m pip list --format=freeze | grep -iE "^(numpy|warp)"
