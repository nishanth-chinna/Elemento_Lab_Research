#!/bin/bash
#SBATCH -J screenfig
#SBATCH -p scu-cpu
#SBATCH -t 4:00:00
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/screenfig_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/screenfig_%j.err
#
# Readouts computed on the MEASURED screen, not on predictions: the AUCell ranking of the
# screen's own perturbations, the condition-split figures, and the transfer slide.
# plot_by_condition.py needs submit_filter_exhaustion_cells.sh and
# submit_exhaustion_fraction.sh to have run first.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/non_scgpt/bin/python3

echo "host : $(hostname)   job: ${SLURM_JOB_ID:-none}"
echo "=================================================="
rc=0
echo "--- aucell_rank_perturbations ---"
"$PY" "$ROOT/scripts/cd4_perturb_scripts/aucell/aucell_rank_perturbations.py" \
  || { echo "FAILED: aucell_rank_perturbations" >&2; rc=1; }
echo "--- plot_by_condition ---"
"$PY" "$ROOT/scripts/cd4_perturb_scripts/exhaustion/plot_by_condition.py" \
  || { echo "FAILED: plot_by_condition" >&2; rc=1; }
echo "--- plot_transfer_slide ---"
"$PY" "$ROOT/scripts/cd4_perturb_scripts/analysis/plot_transfer_slide.py" \
  || { echo "FAILED: plot_transfer_slide" >&2; rc=1; }
echo "=================================================="
echo "done $(date)"; exit $rc
