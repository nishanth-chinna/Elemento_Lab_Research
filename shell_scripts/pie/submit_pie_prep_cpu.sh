#!/bin/bash
#SBATCH -J pieprep
#SBATCH -p scu-cpu
#SBATCH -t 7-00:00:00
#SBATCH -c 16
#SBATCH --mem=740G
#SBATCH -o ${PROJECT_ROOT}/logs/pipeline/pieprep_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/pipeline/pieprep_%x_%j.err
#
#   OUT=$ROOT/data/pie_data/<ds> sbatch submit_pie_prep_cpu.sh
#
# prep only, on CPU. Same stage as submit_pie_pipeline.sh but off scu-gpu, whose 48h wall
# is under the ~43h prep needs at 18.5k rows. Only the `de` stage is CUDA-only.
set -euo pipefail

ROOT=${PROJECT_ROOT}
PIE=$ROOT/envs/pie_conda/bin/pie
PY=$ROOT/envs/pie_conda/bin/python
OUT=${OUT:?set OUT to the dataset root, e.g. $ROOT/data/pie_data/cd4_perturb_wide}
PREP_OUT=${PREP_OUT:-$OUT/preprocessed/cd4_perturb}

echo "host   : $(hostname)   job: ${SLURM_JOB_ID:-none}"
echo "OUT    : $OUT"
echo "PREP   : $PREP_OUT"

if ! compgen -G "$OUT/de/*.parquet" >/dev/null; then
  echo "NO DE PARQUETS in $OUT/de -- run STAGE=process on scu-gpu first" >&2; exit 4
fi
# -r, not just the glob: a dangling symlink still matches the glob, so job 4731792 passed
# this guard and died 76 s later inside pyarrow.
for _p in "$OUT"/de/*.parquet; do
  [ -r "$_p" ] || { echo "UNREADABLE: $_p (dangling symlink?)" >&2; exit 4; }
done
if [ -e "$PREP_OUT" ] && [ "${OVERWRITE:-0}" != "1" ]; then
  echo "REFUSING TO OVERWRITE existing $PREP_OUT (set OVERWRITE=1)" >&2; exit 3
fi

AXIS=${AXIS:-$OUT/gene_axis.txt}
if [ ! -f "$AXIS" ]; then
  "$PY" "$ROOT/scripts/pie_scripts/data_prep/build_gene_axis.py" \
    --de-glob "$OUT/de/*.parquet" \
    --h5ad-glob "$OUT/expression/*.h5ad" \
    --out "$AXIS"
fi
echo "axis   : $AXIS  ($(wc -l < "$AXIS") genes)"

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

"$PY" -c "
import json
m=json.load(open('$PREP_OUT/meta.json'))
for k in ('dataset','num_rows','num_genes','num_contexts','num_perts','control_label'):
    print(f'  {k:13} {m.get(k)}')
print('  contexts     ', list(m.get('context_to_id',{}).keys()))
"
echo "done $(date)"
