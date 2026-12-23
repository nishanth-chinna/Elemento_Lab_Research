#!/bin/bash
#SBATCH -J scgptanalysis
#SBATCH -p scu-cpu
#SBATCH -t 4:00:00
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/scgptanalysis_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/scgptanalysis_%j.err
#
# All three scGPT evaluation steps in order: the run audit, then the two figure sets.
# evaluate_runs.py runs first because its preflight refuses to trust the numbers when the
# panels, the candidate list and the scorer disagree -- no point plotting before it passes.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/non_scgpt/bin/python3

echo "host : $(hostname)   job: ${SLURM_JOB_ID:-none}"
echo "=================================================="
rc=0
for rel in scgpt_scripts/analysis/evaluate_runs.py \
           scgpt_scripts/analysis/plot_finetune_metrics.py \
           scgpt_scripts/analysis/plot_prediction_rank_tables.py; do
  echo "--- $(basename "$rel" .py) ---"
  "$PY" "$ROOT/scripts/$rel" || { echo "FAILED: $rel" >&2; rc=1; }
done
echo "=================================================="
echo "done $(date)"; exit $rc
