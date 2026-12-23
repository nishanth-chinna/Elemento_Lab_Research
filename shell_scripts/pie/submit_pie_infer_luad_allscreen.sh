#!/bin/bash
#SBATCH -J pieluadall
#SBATCH -p scu-gpu
#SBATCH -t 12:00:00
#SBATCH -c 8
#SBATCH --mem=250G
#SBATCH --gres=gpu:1
#SBATCH -o ${PROJECT_ROOT}/logs/eval/pieluadall_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/pieluadall_%x_%j.err
#
# Every gene the screen targets, not just PIE's training vocab. PIE's perturbation identity
# is gene-keyed knowledge sources, so unseen perts are scorable; see make_luad_query.py.
set -euo pipefail
ROOT=${PROJECT_ROOT}
export HF_HOME=$ROOT/data/pie_data/hf_cache
export PIE_DATA_ROOT=$ROOT/data/pie_data
export PIE_RUNS_ROOT=$ROOT/results/cd4_perturb/pie
export PIE_CACHE_DIR=$ROOT/data/pie_data/cache

NAME=${NAME:-cd4_perturb_shared_lr1e4_30k}
MODEL_PP=${MODEL_PP:-$ROOT/data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb}
LUAD_PP=${LUAD_PP:-$ROOT/data/pie_data/luad_context/preprocessed/cd4_luad}
GATE=${GATE:-all}
QUERY=${QUERY:-$ROOT/data/pie_data/luad_context/luad_query_allscreen.json}
OUT=${OUT:-$PIE_RUNS_ROOT/$NAME/infer/luad_allscreen.parquet}

if [ ! -f "$QUERY" ]; then
  "$ROOT/envs/pie_conda/bin/python" "$ROOT/scripts/pie_scripts/luad/make_luad_query.py" \
    --scope allscreen \
    --luad-preprocessed "$LUAD_PP" --model-preprocessed "$MODEL_PP" \
    --gate "$GATE" --out "$QUERY"
fi

echo "host : $(hostname)   job: ${SLURM_JOB_ID:-none}"
echo "model: $NAME   query: $QUERY"
echo "out  : $OUT"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true
echo "--------------------------------------------------"
"$ROOT/envs/pie_conda/bin/pie" infer \
  experiment_name="$NAME" \
  ckpt="${CKPT:-best_auprc}" \
  rows_kind=query \
  rows_path="$QUERY" \
  preprocessed_dirs="[$MODEL_PP,$LUAD_PP]" \
  output_path="$OUT" \
  overwrite="${OVERWRITE:-false}" \
  device=cuda
echo "--------------------------------------------------"
ls -1sh "$OUT"
echo "done $(date)"
