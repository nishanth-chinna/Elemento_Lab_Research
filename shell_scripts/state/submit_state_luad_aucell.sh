#!/bin/bash
#SBATCH -J stauc
#SBATCH -p scu-cpu
#SBATCH -t 6:00:00
#SBATCH -c 8
#SBATCH --mem=250G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/stauc_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/stauc_%j.err
#
# Same AUCell readout PIE uses, so the two models are comparable. STATE's own LUAD path
# scores with SignatureScorer (mean panel expression), which is a different quantity.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/state_conda/bin/python
SIM=${SIM:?need the LUAD_*_simulated.h5ad}
OUT=${OUT:-$ROOT/results/cd4_perturb/analysis/state/luad_aucell}
mkdir -p "$OUT"

echo "=== 1/2 adapt STATE predictions to the AUCell input format ==="
"$PY" "$ROOT/scripts/state_scripts/luad/state_luad_to_aucell.py" "$SIM" --out-dir "$OUT"

for P in protected40 pub39 cd8_exh_pub; do
  [ "$P" = cd8_exh_pub ] && [ ! -f "$ROOT/data/panels/cd8_exh_pub_genes.txt" ] && continue
  echo "=== 2/2 luad_aucell_rank [$P] ==="
  "$PY" "$ROOT/scripts/pie_scripts/luad/luad_aucell_rank.py" \
    --predictions "$OUT/state_luad_predictions.parquet" \
    --preprocessed "$OUT/preprocessed/state_luad" \
    --panel "$P" --min-coverage 0.5 \
    --out "$OUT/aucell_$P.csv" || echo "  [$P] failed (likely panel coverage)"
done
echo "done $(date)"
