#!/bin/bash
#SBATCH -J luadq
#SBATCH -p scu-cpu
#SBATCH -t 4:00:00
#SBATCH -c 8
#SBATCH --mem=250G
#SBATCH -o ${PROJECT_ROOT}/logs/pipeline/luadq_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/pipeline/luadq_%j.err
set -euo pipefail
ROOT=${PROJECT_ROOT}
exec "$ROOT/envs/state_conda/bin/python" "$ROOT/scripts/state_scripts/luad/build_luad_state_query.py" \
  --out "${OUT:-$ROOT/data/CD4_LUAD_data/CD4_luad_state_query.h5ad}" \
  --n-cells "${NCELLS:-512}"
