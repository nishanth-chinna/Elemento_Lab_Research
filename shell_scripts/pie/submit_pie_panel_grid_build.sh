#!/bin/bash
#SBATCH -J piegridbuild
#SBATCH -p scu-cpu
#SBATCH -t 2:00:00
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/piegridbuild_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/piegridbuild_%j.err
#
# The CELL-level panel grid: three contrasts x seven sizes x {all genes, lineage dropped}.
# Substitutes for submit_pie_build_panels.sh when you want the panel-SIZE sweep -- these
# panels overlap the donor-pseudobulk ones only 17/25, so do not mix the two in one figure.
set -euo pipefail
ROOT=${PROJECT_ROOT}
echo "host : $(hostname)   job: ${SLURM_JOB_ID:-none}"
"$ROOT/envs/pie_conda/bin/python" "$ROOT/scripts/pie_scripts/luad/build_panel_grid.py" \
  ${SIZES:+--sizes "$SIZES"} ${OUT_DIR:+--out-dir "$OUT_DIR"}
echo "done $(date)"
