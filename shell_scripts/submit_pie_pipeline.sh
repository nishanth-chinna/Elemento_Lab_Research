#!/bin/bash
#SBATCH -J piepipe
#SBATCH -p scu-gpu
#SBATCH -t 24:00:00
#SBATCH -c 16
#SBATCH --mem=700G
#SBATCH --gres=gpu:1
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/pipeline/piepipe_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/pipeline/piepipe_%x_%j.err
#
#   sbatch submit_pie_pipeline.sh              # process + prep
#   STAGE=prep sbatch submit_pie_pipeline.sh   # prep only
#
# Raw counts -> filtered counts -> log1p expression -> DE parquets -> one preprocessed
# dataset with the three conditions as contexts. GPU because the de stage is CUDA-only.
# Each stage does a full read_h5ad; ~240 GB peak.
set -euo pipefail

ROOT=/athena/cayuga_0014/scratch/nic4030
PIE=$ROOT/envs/pie_conda/bin/pie
PY=$ROOT/envs/pie_conda/bin/python
OUT=${OUT:-$ROOT/data/pie_data/cd4_perturb}
PREP_OUT=${PREP_OUT:-$OUT/preprocessed/cd4_perturb}
IN_GLOB=${IN_GLOB:-"$ROOT/data/marson2025_data/*_selected_perts_pie.h5ad"}
STAGE=${STAGE:-all}

mkdir -p "$ROOT/logs" "$OUT"
echo "host   : $(hostname)   job: ${SLURM_JOB_ID:-none}   stage: $STAGE"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo "  no nvidia-smi"

# Skip process when its DE output is already there, so a prep retry does not trip
# check_writable and redo the expensive GPU stage.
run_process=1
if [ "$STAGE" = "prep" ]; then run_process=0
elif compgen -G "$OUT/de/*.parquet" >/dev/null && [ "${OVERWRITE:-0}" != "1" ]; then
  echo "de parquets exist -> skipping process (OVERWRITE=1 to force)"; run_process=0
fi

if [ "$run_process" = 1 ]; then
  echo "inputs :"; for f in $IN_GLOB; do echo "           $(basename "$f")  $(du -h "$f" | cut -f1)"; done
  echo "--- process ---------------------------------------"
  "$PIE" process \
    input="$IN_GLOB" \
    overwrite="${OVERWRITE:-false}" \
    filter.enabled=true \
    filter.output_dir="$OUT/filtered" \
    filter.perturbation_column=perturbed_gene_name \
    filter.control_label=NTC \
    filter.var_gene_name=null \
    filter.context_column=condition \
    filter.residual_expression=0.30 \
    filter.cell_residual_expression=0.50 \
    filter.min_cells=30 \
    normalize.enabled=true \
    normalize.output_dir="$OUT/expression" \
    normalize.target_sum=10000.0 \
    de.enabled=true \
    de.output_dir="$OUT/de" \
    de.groupby=perturbed_gene_name \
    de.reference=NTC \
    de.context_column=condition \
    de.filter_gene_min_cpm_cell=5.0 \
    de.device=cuda
  cat "$OUT/filtered/filter_stats.csv" 2>/dev/null || true
fi

if [ "$STAGE" = "process" ]; then echo "stage=process, stopping"; exit 0; fi

if [ -e "$PREP_OUT" ] && [ "${OVERWRITE:-0}" != "1" ]; then
  echo "REFUSING TO OVERWRITE existing $PREP_OUT (set OVERWRITE=1)" >&2; exit 3
fi

# Explicit gene axis = DE-tested genes + the protected exhaustion panel. prep's default
# axis drops any gene the DE stage tested in NO context, which would silently remove a
# marginal panel gene (CXCL13 is tested in only 0.7% of rows).
AXIS=${AXIS:-$OUT/gene_axis.txt}
if [ ! -f "$AXIS" ]; then
  "$PY" "$ROOT/scripts/pie_scripts/build_gene_axis.py" \
    --de-glob "$OUT/de/*.parquet" \
    --h5ad-glob "$OUT/expression/*.h5ad" \
    --out "$AXIS"
fi

echo "--- prep ------------------------------------------"
ls -1 "$OUT"/de/*.parquet | sed 's/^/  labels: /'
ls -1 "$OUT"/expression/*.h5ad | sed 's/^/  h5ad  : /'
mkdir -p "$(dirname "$PREP_OUT")"
"$PIE" prep \
  name=cd4_perturb \
  label_format=pie_process \
  labels="$OUT/de/*.parquet" \
  h5ad="$OUT/expression/*.h5ad" \
  output_dir="$PREP_OUT" \
  obs.context_col=condition \
  obs.pert_col=perturbed_gene_name \
  obs.pert_id_col=perturbed_gene_id \
  obs.control_label=NTC \
  genes="$AXIS" \
  overwrite="${OVERWRITE:-false}"

python3 -c "
import json
m=json.load(open('$PREP_OUT/meta.json'))
for k in ('dataset','num_rows','num_genes','num_contexts','num_perts','control_label'):
    print(f'  {k:13} {m.get(k)}')
print('  contexts     ', list(m.get('context_to_id',{}).keys()))
" 2>/dev/null || echo "  meta.json not readable"
echo "done $(date)"
