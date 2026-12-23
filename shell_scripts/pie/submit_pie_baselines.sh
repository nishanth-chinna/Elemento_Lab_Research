#!/bin/bash
#SBATCH -J piebase
#SBATCH -p scu-cpu
#SBATCH -t 8:00:00
#SBATCH -c 8
#SBATCH --mem=250G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/piebase_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/piebase_%x_%j.err
#
# Paths are passed explicitly: both the old `splits` dir and the old wide run still exist,
# so relying on defaults can silently score the wrong run.
#   ROW_SET=test_heldout sbatch --dependency=afterok:<evaljob> submit_pie_baselines.sh
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/pie_conda/bin/python
NAME=${NAME:-cd4_perturb_shared_lr1e4_30k}
ROW_SET=${ROW_SET:-val_heldout}
CKPT=${CKPT:-best_auprc}
D=$ROOT/data/pie_data/cd4_perturb_wide_sorted
E=$ROOT/results/cd4_perturb/pie/$NAME/eval/$ROW_SET
PRED=$E/predictions_$CKPT.parquet
MET=$E/metrics_$CKPT.csv
SPL=$D/splits_shared
PREP=$D/preprocessed/cd4_perturb
for f in "$PRED" "$MET"; do [ -f "$f" ] || { echo "ERROR: missing $f" >&2; exit 2; }; done
A=$ROOT/results/cd4_perturb/analysis/pie/$NAME
mkdir -p "$A"
echo "run=$NAME row_set=$ROW_SET"; echo "pred=$PRED"; echo "out=$A"

echo "=== 1/3 delta_baselines ==="
"$PY" "$ROOT/scripts/pie_scripts/analysis/delta_baselines.py" --model pie \
  --prep "$PREP" --splits "$SPL" --pred "$PRED" \
  --out "$A/${ROW_SET}_gears_style.csv"

echo "=== 2/3 pie_all_metrics_baselines ==="
"$PY" "$ROOT/scripts/pie_scripts/analysis/pie_all_metrics_baselines.py" \
  --prep "$PREP" --splits "$SPL" --pred "$PRED" \
  --out "$A/${ROW_SET}_all_metrics_vs_baselines.csv"

echo "=== 3/3 baseline_comparison ==="
"$PY" "$ROOT/scripts/pie_scripts/analysis/baseline_comparison.py" \
  --prep "$PREP" --splits "$SPL" --pie-metrics "$MET" \
  --out "$A/${ROW_SET}_pie_vs_baselines.csv"
echo "done $(date)"
