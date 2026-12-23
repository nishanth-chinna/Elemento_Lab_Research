#!/bin/bash
#SBATCH -J luadsplit
#SBATCH -p scu-cpu
#SBATCH -t 6:00:00
#SBATCH -c 16
#SBATCH --mem=250G
#SBATCH -o ${PROJECT_ROOT}/logs/pipeline/luadsplit_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/pipeline/luadsplit_%j.err
#
# Pre-exh gets its OWN context instead of being pooled into luad_exh. Writes to a NEW
# directory; data/pie_data/luad_context is left untouched.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/pie_conda/bin/python
PIE=$ROOT/envs/pie_conda/bin/pie
export HF_HOME=$ROOT/data/pie_data/hf_cache
export PIE_DATA_ROOT=$ROOT/data/pie_data
export PIE_CACHE_DIR=$ROOT/data/pie_data/cache
D=$ROOT/data/pie_data/luad_context_split
MODEL_PP=$ROOT/data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb
AXIS=$ROOT/data/pie_data/cd4_perturb_wide_sorted/gene_axis.txt
mkdir -p "$D"

echo "=== 1/3 build LUAD context h5ad with Pre-exh split out ==="
"$PY" "$ROOT/scripts/pie_scripts/luad/build_luad_context.py" \
  --lineage cd4 --gene-axis "$AXIS" \
  --state-map "$D/state_map_cd4_split.json" \
  --out "$D/cd4_luad_contexts.h5ad" --overwrite

echo "=== 1b/4 append pooled Exh+Pre-exh context ==="
"$PY" "$ROOT/scripts/pie_scripts/luad/add_pooled_context.py" \
  --h5ad "$D/cd4_luad_contexts.h5ad"

echo "=== 2/4 pie prep (controls_only) ==="
# controls_only: no DE labels, so `pie process` is not involved at all -- prep reads the
# context h5ad directly and writes ctrl_means per context.
# genes= pins the axis to the ORIGINAL luad_context dir's 14,643 genes (extracted from its
# meta.json). Without it prep keeps all 28,687 LUAD genes and nothing is comparable to the
# existing rankings.
"$PIE" prep \
  name=cd4_luad \
  h5ad="$D/cd4_luad_contexts.h5ad" \
  output_dir="$D/preprocessed/cd4_luad" \
  controls_only=true \
  obs.context_col=condition \
  obs.pert_col=perturbed_gene_name \
  obs.control_label=NTC \
  genes="$D/luad_gene_axis_14643.txt" \
  overwrite=true

echo "=== 3/4 build the query over the model's perturbation vocabulary ==="
"$PY" "$ROOT/scripts/pie_scripts/luad/make_luad_query.py" \
  --model-preprocessed "$MODEL_PP" \
  --luad-preprocessed "$D/preprocessed/cd4_luad" \
  --out "$D/luad_query_split.json"
echo "done $(date)"
