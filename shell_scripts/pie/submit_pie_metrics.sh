#!/bin/bash
#SBATCH -J piemetrics
#SBATCH -p scu-cpu
#SBATCH -t 4:00:00
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/piemetrics_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/piemetrics_%j.err
#
# PIE metric tables and figures. collect_pie_metrics.py runs first because plot_pie_metrics.py
# reads the table it writes. scgpt_all_runs_baselines.py is here rather than with the scGPT
# analysis because it shares this module's baseline machinery.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/non_scgpt/bin/python3
GEN=${GEN:-v3}

echo "host : $(hostname)   job: ${SLURM_JOB_ID:-none}   generation: $GEN"
echo "=================================================="
rc=0
echo "--- collect_pie_metrics ---"
"$PY" "$ROOT/scripts/pie_scripts/analysis/collect_pie_metrics.py" \
  || { echo "FAILED: collect_pie_metrics" >&2; rc=1; }
echo "--- scgpt_all_runs_baselines ---"
"$PY" "$ROOT/scripts/pie_scripts/analysis/scgpt_all_runs_baselines.py" --generation "$GEN" \
  || { echo "FAILED: scgpt_all_runs_baselines" >&2; rc=1; }
for rel in pie_scripts/analysis/plot_pie_metrics.py \
           pie_scripts/analysis/plot_pie_val_curves.py; do
  echo "--- $(basename "$rel" .py) ---"
  "$PY" "$ROOT/scripts/$rel" || { echo "FAILED: $rel" >&2; rc=1; }
done
echo "=================================================="
echo "done $(date)"; exit $rc
