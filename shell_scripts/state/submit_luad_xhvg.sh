#!/bin/bash
#SBATCH -J luadhvg
#SBATCH -p scu-cpu
#SBATCH -t 4:00:00
#SBATCH -c 4
#SBATCH --mem=200G
#SBATCH -o ${PROJECT_ROOT}/logs/pipeline/luadhvg_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/pipeline/luadhvg_%j.err
#
# D1 is index 0 in batch_onehot_map, which is also infer's silent fallback for unknown
# donors -- setting it explicitly makes the choice visible in the output file.
set -euo pipefail
ROOT=${PROJECT_ROOT}
OUT=${OUT:-$ROOT/data/CD4_LUAD_data/CD4_raw_data_xhvg.h5ad}
exec "$ROOT/envs/state_conda/bin/python" "$ROOT/scripts/state_scripts/luad/build_luad_xhvg.py" \
  --out "$OUT" --donor-value "${DONOR:-D1}"
