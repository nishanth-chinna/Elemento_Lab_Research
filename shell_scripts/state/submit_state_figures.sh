#!/bin/bash
#SBATCH -J statefig
#SBATCH -p scu-cpu
#SBATCH -t 1:00:00
#SBATCH -c 4
#SBATCH --mem=32G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/statefig_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/statefig_%j.err
#
# Validation curves for the STATE shared-split runs, with the plateau marked.
set -euo pipefail
ROOT=${PROJECT_ROOT}
echo "host : $(hostname)   job: ${SLURM_JOB_ID:-none}"
"$ROOT/envs/non_scgpt/bin/python3" "$ROOT/scripts/state_scripts/analysis/plot_state_val_curves.py"
echo "done $(date)"
