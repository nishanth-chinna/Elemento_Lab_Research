#!/bin/bash
#SBATCH -J pieeval
#SBATCH -p scu-gpu
#SBATCH -t 8:00:00
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH --gres=gpu:1
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/eval/pieeval_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/eval/pieeval_%x_%j.err
#
#   NAME=cd4_perturb_lr2e4 sbatch submit_pie_eval.sh
#
# Scores best_auprc.ckpt on the val split and writes per-gene predictions.
# preprocessed_dirs come from the checkpoint, so only the split path is needed.
set -euo pipefail
ROOT=/athena/cayuga_0014/scratch/nic4030
export HF_HOME=$ROOT/data/pie_data/hf_cache
export PIE_DATA_ROOT=$ROOT/data/pie_data
export PIE_RUNS_ROOT=$ROOT/results/pie_runs
export PIE_CACHE_DIR=$ROOT/data/pie_data/cache

NAME=${NAME:-cd4_perturb_lr2e4}
SPLIT=${SPLIT:-$ROOT/data/pie_data/cd4_perturb_v2/splits/val.json}
ROW_SET=${ROW_SET:-val_heldout}
CKPT=${CKPT:-best_auprc}

echo "host : $(hostname)   job: ${SLURM_JOB_ID:-none}"
echo "run  : $PIE_RUNS_ROOT/$NAME   ckpt: $CKPT"
echo "split: $SPLIT"
nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null || true
echo "--------------------------------------------------"
"$ROOT/envs/pie_conda/bin/pie" eval \
  experiment_name="$NAME" \
  ckpt="$CKPT" \
  split_path="$SPLIT" \
  row_set="$ROW_SET" \
  save_predictions=true \
  overwrite="${OVERWRITE:-false}" \
  device=cuda
echo "--------------------------------------------------"
ls -1sh "$PIE_RUNS_ROOT/$NAME/eval/$ROW_SET"
echo "--- metrics ---"; cat "$PIE_RUNS_ROOT/$NAME/eval/$ROW_SET/metrics_$CKPT.csv"
echo "done $(date)"
