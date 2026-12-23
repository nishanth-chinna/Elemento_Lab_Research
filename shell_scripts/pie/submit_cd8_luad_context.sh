#!/bin/bash
#SBATCH -J cd8ctx
#SBATCH -p scu-cpu
#SBATCH -t 6:00:00
#SBATCH -c 8
#SBATCH --mem=250G
#SBATCH -o ${PROJECT_ROOT}/logs/pipeline/cd8ctx_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/pipeline/cd8ctx_%j.err
#
# Stage 1 of the CD8 LUAD arm: context h5ad -> pie prep (controls_only) -> query.
# NOT the inference; that is submit_pie_infer_luad.sh with LUAD_PP/QUERY pointed here.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/pie_conda/bin/python
PIE=$ROOT/envs/pie_conda/bin/pie
export HF_HOME=$ROOT/data/pie_data/hf_cache
export PIE_DATA_ROOT=$ROOT/data/pie_data
export PIE_RUNS_ROOT=$ROOT/results/cd4_perturb/pie
export PIE_CACHE_DIR=$ROOT/data/pie_data/cache

D=$ROOT/data/pie_data/luad_cd8_context
MODEL_PP=${MODEL_PP:-$ROOT/data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb}
AXIS=$ROOT/data/pie_data/cd4_perturb_wide_sorted/gene_axis.txt
mkdir -p "$D"

echo "=== 1/3 build CD8 LUAD context h5ad ==="
"$PY" "$ROOT/scripts/pie_scripts/luad/build_luad_context.py" \
  --lineage cd8 --gene-axis "$AXIS" \
  ${STATE_MAP:+--state-map "$STATE_MAP"} \
  --out "$D/cd8_luad_context.h5ad" --overwrite

echo "=== 2/3 pie prep (controls_only) ==="
"$PIE" prep \
  name=cd8_luad \
  h5ad="$D/cd8_luad_context.h5ad" \
  output_dir="$D/preprocessed/cd8_luad" \
  controls_only=true \
  obs.context_col=condition \
  obs.pert_col=perturbed_gene_name \
  obs.control_label=NTC \
  overwrite=true

echo "=== 3/3 build the query ==="
"$PY" "$ROOT/scripts/pie_scripts/luad/make_luad_query.py" \
  --model-preprocessed "$MODEL_PP" \
  --luad-preprocessed "$D/preprocessed/cd8_luad" \
  --out "$D/luad_cd8_query.json"
echo "done $(date)"
