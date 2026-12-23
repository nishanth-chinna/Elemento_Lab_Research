#!/bin/bash
#SBATCH -J luadsplitinf
#SBATCH -p preempt_gpu
#SBATCH -q low
#SBATCH -t 12:00:00
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH -o ${PROJECT_ROOT}/logs/eval/luadsplitinf_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/luadsplitinf_%j.err
set -euo pipefail
ROOT=${PROJECT_ROOT}
export HF_HOME=$ROOT/data/pie_data/hf_cache
export PIE_DATA_ROOT=$ROOT/data/pie_data
export PIE_RUNS_ROOT=$ROOT/results/cd4_perturb/pie
export PIE_CACHE_DIR=$ROOT/data/pie_data/cache
NAME=${NAME:-cd4_perturb_shared_lr1e4_30k}
MODEL_PP=$ROOT/data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb
LUAD_PP=$ROOT/data/pie_data/luad_context_split/preprocessed/cd4_luad
QUERY=$ROOT/data/pie_data/luad_context_split/luad_query_split.json
OUT=$ROOT/results/cd4_perturb/pie/$NAME/infer/luad_split.parquet
for f in "$QUERY" "$LUAD_PP/meta.json"; do [ -f "$f" ] || { echo "ERROR: missing $f" >&2; exit 2; }; done
nvidia-smi --query-gpu=name --format=csv,noheader || true
"$ROOT/envs/pie_conda/bin/pie" infer \
  experiment_name="$NAME" ckpt=best_auprc rows_kind=query rows_path="$QUERY" \
  preprocessed_dirs="[$MODEL_PP,$LUAD_PP]" output_path="$OUT" \
  overwrite=true device=cuda
ls -1sh "$OUT"; echo "done $(date)"
