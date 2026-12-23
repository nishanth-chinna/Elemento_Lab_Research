#!/bin/bash
#SBATCH -J piepanel
#SBATCH -p scu-cpu
#SBATCH -t 6:00:00
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/piepanel_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/piepanel_%j.err
#
# The three panel evaluations, all on the same predictions: does PIE predict exhaustion-panel
# responses for held-out perturbations (mean-delta, then rank-based, then per-gene)?
# All three take the same --predictions/--preprocessed pair, so they belong in one job.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/pie_conda/bin/python
NAME=${NAME:-cd4_perturb_shared_lr1e4_30k}
PRED=${PRED:-$ROOT/results/cd4_perturb/pie/$NAME/eval/val_heldout/predictions_best_auprc.parquet}
PREP=${PREP:-$ROOT/data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb}
OUT=${OUT:-$ROOT/results/cd4_perturb/analysis/pie/panel}

[ -f "$PRED" ] || { echo "ERROR: predictions not found: $PRED" >&2; exit 2; }
[ -f "$PREP/meta.json" ] || { echo "ERROR: $PREP/meta.json missing" >&2; exit 2; }
mkdir -p "$OUT"
echo "host : $(hostname)   job: ${SLURM_JOB_ID:-none}"
echo "pred : $PRED"
echo "=================================================="
rc=0
for rel in pie_scripts/panel/panel_eval.py \
           pie_scripts/panel/panel_rank_eval.py \
           pie_scripts/panel/panel_per_gene.py; do
  n=$(basename "$rel" .py)
  echo "--- $n ---"
  "$PY" "$ROOT/scripts/$rel" --predictions "$PRED" --preprocessed "$PREP" \
    --out "$OUT/$n.csv" || { echo "FAILED: $rel" >&2; rc=1; }
done
echo "=================================================="
echo "done $(date)"; exit $rc
