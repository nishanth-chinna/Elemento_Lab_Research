#!/bin/bash
#SBATCH -J piebuildpanels
#SBATCH -p scu-cpu
#SBATCH -t 2:00:00
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -o ${PROJECT_ROOT}/logs/eval/piebuildpanels_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/piebuildpanels_%j.err
#
# Build the donor-pseudobulk panels, then solve the AUCell threshold for each. Strictly
# ordered: solve_maxrank reads the panel files build_panels_pseudobulk writes.
# Depends on submit_de_test_panel.sh having produced the DE tables.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/pie_conda/bin/python
DE=${DE:-$ROOT/results/cd4_perturb/analysis/pie/de_panels}
PANELS=${PANELS:-$ROOT/data/panels/grid_pseudobulk}
PREP=${PREP:-$ROOT/data/pie_data/luad_context_split/preprocessed/cd4_luad}
MRJ=${MRJ:-$ROOT/data/panels/maxrank_pseudobulk_ctrlauc50.json}
TARGET=${TARGET:-0.5}

[ -d "$DE" ] || { echo "ERROR: DE tables not found: $DE (run submit_de_test_panel.sh)" >&2; exit 2; }
echo "host : $(hostname)   job: ${SLURM_JOB_ID:-none}"
echo "=================================================="
echo "--- build_panels_pseudobulk ---"
"$PY" "$ROOT/scripts/pie_scripts/luad/build_panels_pseudobulk.py" \
  --de-dir "$DE" --out-dir "$PANELS"

echo "--- solve_maxrank (ctrl AUCell = $TARGET) ---"
"$PY" "$ROOT/scripts/pie_scripts/luad/solve_maxrank.py" \
  --preprocessed "$PREP" --target "$TARGET" --out "$MRJ" \
  --panels "$PANELS"/exh25_genes.txt "$PANELS"/preexh25_genes.txt "$PANELS"/exh_preexh25_genes.txt
echo "=================================================="
echo "wrote $MRJ"
echo "done $(date)"
