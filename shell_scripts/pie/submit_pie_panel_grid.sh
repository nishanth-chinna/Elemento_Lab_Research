#!/bin/bash
#SBATCH -J piegrid
#SBATCH -p scu-cpu
#SBATCH -t 8:00:00
#SBATCH -c 16
#SBATCH --mem=300G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/piegrid_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/piegrid_%j.err
#
# 3 contrasts x 7 sizes x {all, lineage dropped}, all at mr=220 on the non-essential /
# non-TCR subset, with panel-member perturbations excluded. One comparable z per panel.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/pie_conda/bin/python
NAME=${NAME:-cd4_perturb_shared_lr1e4_30k}
PRED=$ROOT/results/cd4_perturb/pie/$NAME/infer/luad_zeroshot.parquet
LUAD_PP=$ROOT/data/pie_data/luad_context/preprocessed/cd4_luad
OUT=$ROOT/results/cd4_perturb/analysis/pie/luad_$NAME/panelgrid
SUB=$ROOT/data/panels/perts_nonessential_nontcr.txt
mkdir -p "$OUT"
rc=0
for f in "$ROOT"/data/panels/grid/*_genes.txt; do
  P=$(basename "$f" _genes.txt)
  echo "=================== [$P] ==================="
  "$PY" "$ROOT/scripts/pie_scripts/luad/luad_aucell_rank.py" \
    --predictions "$PRED" --preprocessed "$LUAD_PP" --panel-file "$f" \
    --max-rank-fracs 0.015 --pert-subset "$SUB" --exclude-panel-perts \
    --out "$OUT/aucell_${P}.csv" || { echo "FAILED: $P" >&2; rc=1; }
done
echo "done $(date)"; exit $rc
