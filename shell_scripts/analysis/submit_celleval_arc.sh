#!/bin/bash
#SBATCH -J ce-arc
#SBATCH -p scu-cpu
#SBATCH -t 72:00:00
#SBATCH -c 64
#SBATCH --mem=450G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/cearc_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/cearc_%x_%j.err
#
# Arc's published protocol via the Python API. The cell-eval CLI cannot express it: it
# forwards only cpm_filter/epsilon to pdex, never exp_post_agg/is_log1p.
set -euo pipefail
EV="${1:?usage: sbatch submit_celleval_arc.sh <eval_dir>}"
EV=$(cd "$EV" && pwd)
ROOT=${PROJECT_ROOT}
echo "eval dir : $EV"
exec "$ROOT/envs/state_conda/bin/python" "$ROOT/scripts/state_scripts/analysis/celleval_arc_protocol.py" \
  "$EV" --pert-col "${PERT_COL:-gene}" --control-pert "${CTRL:-non-targeting}" \
  --celltype-col "${CTCOL:-cell_type}" --threads "${THREADS:-64}"
