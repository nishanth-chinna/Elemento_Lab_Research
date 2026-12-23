#!/bin/bash
#SBATCH -J ftgrid
#SBATCH -p scu-gpu
#SBATCH -t 47:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=80GB
#SBATCH -o ${PROJECT_ROOT}/logs/train/ftgrid_%A_%a.out
#SBATCH -e ${PROJECT_ROOT}/logs/train/ftgrid_%A_%a.err
#SBATCH --array=0-29%4
#
# 3 conditions x {plain, scgenept} x 5 lrs = 30 finetunes on the v3pub gene space.
# The %4 throttle matches the normal QOS gres/gpu=4 cap, so the array fills GPUs as they
# free instead of 30 jobs sitting PENDING.
#
#   sbatch submit_grid.sh                 # all 30
#   sbatch --array=0-2 submit_grid.sh     # rest only, plain, all lrs -- see mapping
#   LRS="5e-6 1e-5" sbatch --array=0-11%4 submit_grid.sh
#
# DATA_TAG=v3pub is mandatory and set here: the delta-eval smoke test silently ran on the
# OLD dataset because it was omitted.
set -euo pipefail
ROOT=${PROJECT_ROOT}

CONDS=(${CONDS:-rest stim8hr stim48hr})
GENEPT=(${GENEPT:-0 1})
LRS=(${LRS:-1e-6 5e-6 1e-5 5e-5 1e-4})

nC=${#CONDS[@]}; nG=${#GENEPT[@]}; nL=${#LRS[@]}
TOTAL=$((nC * nG * nL))
i=${SLURM_ARRAY_TASK_ID:-0}
if [ "$i" -ge "$TOTAL" ]; then
  echo "index $i >= grid size $TOTAL -- nothing to do"; exit 0
fi
ci=$(( i / (nG * nL) ))
gi=$(( (i / nL) % nG ))
li=$(( i % nL ))
COND=${CONDS[$ci]}; GP=${GENEPT[$gi]}; LR=${LRS[$li]}

TAG="v3pub_$( [ "$GP" = 1 ] && echo gp || echo plain )"
export DATA_TAG=v3pub
export DELTA_EVAL_EVERY=${DELTA_EVAL_EVERY:-1}
export RUN_TAG="grid_${TAG}"
# scgenept is a POSITIONAL arg to submit_job_cd4_perturb.sh, not an env var
GP_ARG=""; [ "$GP" = 1 ] && GP_ARG="scgenept"

echo "=================================================="
echo " grid index : $i of $TOTAL"
echo " condition  : $COND"
echo " scgenept   : $GP"
echo " lr         : $LR"
echo " data_tag   : $DATA_TAG   run_tag: $RUN_TAG"
echo " delta_eval : every $DELTA_EVAL_EVERY epoch(s)"
echo "=================================================="

exec "$ROOT/scripts/shell_scripts/scgpt/submit_job_cd4_perturb.sh" finetune "$COND" "$LR" $GP_ARG
