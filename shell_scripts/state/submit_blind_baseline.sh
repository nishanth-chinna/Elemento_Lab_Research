#!/bin/bash
#SBATCH -J stblind
#SBATCH -p scu-cpu
#SBATCH -t 8:00:00
#SBATCH -c 8
#SBATCH --mem=400G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/stblind_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/stblind_%j.err
set -euo pipefail
ROOT=${PROJECT_ROOT}
exec "$ROOT/envs/state_conda/bin/python" "$ROOT/scripts/state_scripts/analysis/blind_baseline.py" \
  --out "$ROOT/results/cd4_perturb/analysis/state/blind_baseline.csv"
