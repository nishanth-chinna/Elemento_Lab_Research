#!/bin/bash
#SBATCH -J pieluadev
#SBATCH -p scu-cpu
#SBATCH -t 12:00:00
#SBATCH -c 16
#SBATCH --mem=300G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/pieluadev_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/pieluadev_%x_%j.err
#
# transfer_eval runs FIRST: if the LUAD delta is one shared constant, or self-knockdown
# fails, the AUCell ranking below it is not interpretable.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/pie_conda/bin/python
NAME=${NAME:-cd4_perturb_shared_lr1e4_30k}
PRED=$ROOT/results/cd4_perturb/pie/$NAME/infer/luad_zeroshot.parquet
INVITRO=$ROOT/results/cd4_perturb/pie/$NAME/eval/test_heldout/predictions_best_auprc.parquet
LUAD_PP=$ROOT/data/pie_data/luad_context/preprocessed/cd4_luad
OUT=$ROOT/results/cd4_perturb/analysis/pie/luad_$NAME
mkdir -p "$OUT"
for f in "$PRED" "$INVITRO"; do [ -f "$f" ] || { echo "ERROR: missing $f" >&2; exit 2; }; done
echo "model=$NAME"; echo "pred=$PRED"

echo "=== 1/2 luad_transfer_eval (validity gates) ==="
"$PY" "$ROOT/scripts/pie_scripts/luad/luad_transfer_eval.py" \
  --luad-predictions "$PRED" --invitro-predictions "$INVITRO" \
  --out "$OUT/transfer_eval.csv"

# protected40 is the requested ranking; pub39 is kept alongside it because the 5 extra
# genes (LAG3/HAVCR2/TIGIT/LAYN/ENTPD1) are CD8/Treg markers in CD4 data.
for P in protected40 pub39; do
  echo "=== 2/2 luad_aucell_rank [$P] ==="
  "$PY" "$ROOT/scripts/pie_scripts/luad/luad_aucell_rank.py" \
    --predictions "$PRED" --preprocessed "$LUAD_PP" --panel "$P" \
    --out "$OUT/aucell_$P.csv"
done
echo "done $(date)"
