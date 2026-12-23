#!/bin/bash
#SBATCH -J piepbfig
#SBATCH -p scu-cpu
#SBATCH -t 4:00:00
#SBATCH -c 8
#SBATCH --mem=120G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/piepbfig_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/piepbfig_%j.err
#
# Figures for the donor-level pseudobulk panels: 9 filtered tables, 9 unfiltered, and the
# agreement heatmaps. Depends on the AUCell job having written pb_solved / pb_unfiltered.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/pertpy_env/bin/python
PIEPY=$ROOT/envs/pie_conda/bin/python
NAME=cd4_perturb_shared_lr1e4_30k
A=$ROOT/results/cd4_perturb/analysis/pie
MRJ=$ROOT/data/panels/maxrank_pseudobulk_ctrlauc50.json
declare -A DESC=( ["exh25"]="Exh vs Naive" ["preexh25"]="Pre-exh vs Naive" ["exh_preexh25"]="Exh+Pre-exh vs Naive" )
declare -A CELLS=( ["luad_exh"]="Exh only, 1,390 cells" ["luad_preexh"]="Pre-exh only, 1,612 cells" ["luad_exh_preexh"]="Exh+Pre-exh pooled, 3,002 cells" )

for MODE in solved unfiltered; do
  SRC=$A/luad_${NAME}/pb_${MODE}
  OUT=$A/top50_pb${MODE/solved/}
  OUT=${OUT/top50_pbunfiltered/top50_pb_unfiltered}
  mkdir -p "$OUT"; rm -f "$OUT"/*.png
  NOTE="non-essential, non-TCR, panel members excluded"
  [ "$MODE" = unfiltered ] && NOTE="UNFILTERED: essential, TCR and panel members all retained"
  for P in exh25 preexh25 exh_preexh25; do for C in luad_exh luad_preexh luad_exh_preexh; do
    m=$("$PIEPY" -c "import json;print(json.load(open('$MRJ'))['$P|$C'])")
    "$PY" "$ROOT/scripts/pie_scripts/analysis/plot_luad_top50.py" \
      --csv "$SRC/aucell_$P.csv" --context "$C" --max-rank "$m" --top 50 --depmap \
      --title "Top 50 exhaustion-reducing | panel ${P} (${DESC[$P]}, donor-level pseudobulk) | cells: ${CELLS[$C]} | maxRank=${m} (ctrl AUCell=0.50) | ${NOTE}" \
      --out "$OUT/top50_${P}_on_${C}.png" || echo "FAILED render $MODE/$P/$C" >&2
  done; done
  echo "--- $MODE: $(ls "$OUT" | wc -l) tables in $OUT"
done

echo "=== agreement heatmaps ==="
"$PY" "$ROOT/scripts/pie_scripts/analysis/top_agreement.py" \
  --dir "$A/luad_${NAME}/pb_solved" --mrfile "$MRJ" --suffix "" \
  --out "$A/agreement_heatmaps_pseudobulk.png"
echo "done $(date)"
