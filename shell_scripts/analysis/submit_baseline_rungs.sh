#!/bin/bash
#SBATCH -J rungs
#SBATCH -p scu-cpu
#SBATCH -t 8:00:00
#SBATCH -c 8
#SBATCH --mem=300G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/rungs_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/rungs_%x_%j.err
set -euo pipefail
ROOT=${PROJECT_ROOT}
RS=${ROW_SET:-test_heldout}
RUN=${PIE_RUN:-cd4_perturb_shared_lr1e4_30k}
exec "$ROOT/envs/pie_conda/bin/python" "$ROOT/scripts/pie_scripts/analysis/informed_baseline.py" \
  --pred "$ROOT/results/cd4_perturb/pie/$RUN/eval/$RS/predictions_best_auprc.parquet" \
  --out "$ROOT/results/cd4_perturb/analysis/pie/$RUN/${RS}_informed_baseline.csv"
