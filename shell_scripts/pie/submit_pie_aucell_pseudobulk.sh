#!/bin/bash
#SBATCH -J pieaucpb
#SBATCH -p scu-cpu
#SBATCH -t 6:00:00
#SBATCH -c 16
#SBATCH --mem=300G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/pieaucpb_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/pieaucpb_%j.err
#
# AUCell on the DONOR-LEVEL PSEUDOBULK panels (FDR<0.05 then mean log1p diff, patients
# weighted equally). Thresholds solved by bisection so ctrl AUCell = 0.50 per panel x context.
# Runs both the filtered subset and the unfiltered full set.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/pie_conda/bin/python
NAME=${NAME:-cd4_perturb_shared_lr1e4_30k}
PRED=$ROOT/results/cd4_perturb/pie/$NAME/infer/luad_split.parquet
LUAD_PP=$ROOT/data/pie_data/luad_context_split/preprocessed/cd4_luad
SUB=$ROOT/data/panels/perts_nonessential_nontcr.txt
MRJ=$ROOT/data/panels/maxrank_pseudobulk_ctrlauc50.json
G=14643
rc=0
for MODE in solved unfiltered; do
  OUT=$ROOT/results/cd4_perturb/analysis/pie/luad_${NAME}/pb_${MODE}
  mkdir -p "$OUT"
  for P in exh25 preexh25 exh_preexh25; do
    FR=$("$PY" -c "
import json; m=json.load(open('$MRJ'))
v=sorted({mr for k,mr in m.items() if k.startswith('$P|')})
print(','.join('%.6f' % (x/$G) for x in v))")
    EXTRA=(); [ "$MODE" = solved ] && EXTRA=(--pert-subset "$SUB" --exclude-panel-perts)
    echo "=================== [$MODE] [$P] fracs=$FR ==================="
    "$PY" "$ROOT/scripts/pie_scripts/luad/luad_aucell_rank.py" \
      --predictions "$PRED" --preprocessed "$LUAD_PP" \
      --panel-file "$ROOT/data/panels/grid_pseudobulk/${P}_genes.txt" \
      --max-rank-fracs "$FR" --n-null 500 "${EXTRA[@]}" \
      --out "$OUT/aucell_${P}.csv" || { echo "FAILED: $MODE/$P" >&2; rc=1; }
  done
done
echo "done $(date)"; exit $rc
