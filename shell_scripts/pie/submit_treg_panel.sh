#!/bin/bash
#SBATCH -J tregpanel
#SBATCH -p scu-cpu
#SBATCH -t 12:00:00
#SBATCH -c 16
#SBATCH --mem=200G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/tregpanel_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/tregpanel_%j.err
#
# Build and score the Treg readout panel end to end. Four stages, in order.
#
# Stage 2 writes to a STAGING directory and copies only treg* across, after
# checking the three already-reported panels are byte-identical. Rebuilding in
# place would silently re-derive exh25/preexh25/exh_preexh25 from whatever the
# DE step produces today and invalidate every ranking already reported on them.
set -euo pipefail
ROOT=${PROJECT_ROOT:?set PROJECT_ROOT}
PY=$ROOT/envs/pie_conda/bin/python
PERTPY=$ROOT/envs/pertpy_env/bin/python     # de_test_panel needs pertpy, not pie
S=$ROOT/scripts/pie_scripts/luad
PANELS=$ROOT/data/panels
STAGE=$PANELS/_stage_treg
RUN=${RUN:?e.g. luad_cd4_perturb_shared_lr1e4_30k}
PRED=${PRED:-$ROOT/results/cd4_perturb/pie/$RUN/infer/luad.parquet}
PP=${PP:-$ROOT/data/pie_data/luad_context/preprocessed/luad}
OUT=${OUT:-$ROOT/results/cd4_perturb/analysis/pie/$RUN}

echo "=== 1. donor-level pseudobulk DE: Tregs vs Naive/TCM ==="
"$PERTPY" "$S/de_test_panel.py" --contrast treg

echo "=== 2. build the panels into a staging dir ==="
"$PY" "$S/build_panels_pseudobulk.py" --out-dir "$STAGE"
# Refuse to continue if a previously reported panel would change.
for p in exh25 preexh25 exh_preexh25; do
  a=$PANELS/grid_pseudobulk/${p}_genes.txt
  b=$STAGE/${p}_genes.txt
  [ -f "$b" ] || continue
  cmp -s "$a" "$b" || { echo "ERROR: $p changed -- refusing to overwrite reported panels" >&2; exit 3; }
done
echo "  reported panels unchanged; copying treg* across"
cp "$STAGE"/treg*_genes.txt "$PANELS/grid_pseudobulk/"

echo "=== 3. solve maxRank so control AUCell = 0.50 per context ==="
# Chosen from the control profile and the panel alone, before any result is seen.
"$PY" "$S/solve_maxrank.py" --panels "$PANELS"/grid_pseudobulk/treg*_genes.txt \
    --preprocessed "$PP" --out "$PANELS/maxrank_treg_ctrlauc50.json"

echo "=== 4. score and null ==="
# --exclude-panel-perts: knocking out a panel member lowers the score mechanically.
"$PY" "$S/luad_aucell_rank.py" \
    --predictions "$PRED" --preprocessed "$PP" \
    --panel-file "$S/treg25_genes.txt" --exclude-panel-perts \
    --n-null "${N_NULL:-200}" --out "$OUT/pb_solved/aucell_treg25.csv"

echo "done $(date)"
echo "Report luad_treg at the solved maxRank only. Larger cutoffs saturate"
echo "(control AUCell 0.82-0.94) and their z values are not interpretable."
