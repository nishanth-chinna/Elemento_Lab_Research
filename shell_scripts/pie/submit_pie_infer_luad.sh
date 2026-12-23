#!/bin/bash
#SBATCH -J pieluad
#SBATCH -p scu-gpu
#SBATCH -t 12:00:00
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH -o ${PROJECT_ROOT}/logs/eval/pieluad_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/pieluad_%x_%j.err
#
#   sbatch submit_pie_infer_luad.sh
#
# Zero-shot: predict every perturbation in each LUAD context. The LUAD dir is controls-only,
# so it supplies ctrl_means and nothing else; both dirs are passed so the model dir keeps
# the gene axis and the pert vocabulary.
set -euo pipefail
ROOT=${PROJECT_ROOT}
export HF_HOME=$ROOT/data/pie_data/hf_cache
export PIE_DATA_ROOT=$ROOT/data/pie_data
export PIE_RUNS_ROOT=$ROOT/results/cd4_perturb/pie
export PIE_CACHE_DIR=$ROOT/data/pie_data/cache

NAME=${NAME:-cd4_perturb_shared_lr1e4_30k}
MODEL_PP=${MODEL_PP:-$ROOT/data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb}
LUAD_PP=${LUAD_PP:-$ROOT/data/pie_data/luad_context/preprocessed/cd4_luad}
QUERY=${QUERY:-$ROOT/data/pie_data/luad_context/luad_query.json}
OUT=${OUT:-$PIE_RUNS_ROOT/$NAME/infer/luad_zeroshot.parquet}

if [ ! -f "$QUERY" ]; then
  "$ROOT/envs/pie_conda/bin/python" "$ROOT/scripts/pie_scripts/luad/make_luad_query.py" \
    --model-preprocessed "$MODEL_PP" --luad-preprocessed "$LUAD_PP" --out "$QUERY"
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
