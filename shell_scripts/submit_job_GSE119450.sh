#!/bin/bash
#SBATCH -J GSE119450
#SBATCH -p scu-gpu
#SBATCH -t 30:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=80GB
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/train/GSE119450_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/train/GSE119450_%x_%j.err
#
# Usage:
#   sbatch submit_job_GSE119450.sh <stage> <condition> [lr] [scgenept]
#
#   RUN_TAG=<tag> in the environment suffixes the run directory, so a config can be
#   re-trained and re-scored without replacing what is already there. Pass the SAME tag to
#   both stages: predict reads the model from the tagged directory and writes results back
#   into it, so an untagged predict would score the original weights.
#     sbatch --export=ALL,RUN_TAG=grid2 submit_job_GSE119450.sh finetune full 5e-6
#
#     stage      preprocess | finetune | predict | predict-pretrained
#     condition  full | stim | nostim
#     lr         learning rate (finetune/predict only). predict-pretrained has none, so it
#                accepts the architecture in this slot instead of needing a placeholder.
#     scgenept   pass the literal word "scgenept" to use scGenePT instead of scGPT
#
# 'nostim' is the closest analogue to the CD4 'rest' domain, which transferred best to
# LUAD; 'full' pools stimulated and unstimulated cells.
#
#   sbatch submit_job_GSE119450.sh preprocess nostim
#   sbatch submit_job_GSE119450.sh finetune   nostim 1e-5
#   sbatch submit_job_GSE119450.sh predict    nostim 1e-5 scgenept
#
# predict-pretrained scores the un-fine-tuned base model. It is the control for whether
# fine-tuning improves the DOWNSTREAM ranking, not just the held-out metric. lr is ignored,
# so there is one such run per condition per architecture (6 total, not 30):
#   sbatch submit_job_GSE119450.sh predict-pretrained nostim
#   sbatch submit_job_GSE119450.sh predict-pretrained nostim scgenept
#
# Submit the whole grid (30 runs):
#   for c in nostim stim full; do
#     for lr in 1e-6 5e-6 1e-5 5e-5 1e-4; do
#       for a in "" scgenept; do
#         sbatch -J "ft-$c-$lr${a:+-sg}" submit_job_GSE119450.sh finetune $c $lr $a
#       done
#     done
#   done
#
# -J is set per submission above so squeue is readable; SBATCH directives cannot read the
# script's own arguments, so it has to be passed to sbatch rather than set in here.

set -euo pipefail

STAGE=${1:?stage required: preprocess | finetune | predict | predict-pretrained}
CONDITION=${2:?condition required: full | stim | nostim}
LR=${3:-1e-5}
ARCH=${4:-}

# predict-pretrained has no learning rate, so accept the architecture in the third slot and
# skip the placeholder. Both spellings work:
#   predict-pretrained nostim scgenept
#   predict-pretrained nostim - scgenept
if [ "$STAGE" = "predict-pretrained" ] && [ "$LR" = "scgenept" ]; then
  ARCH="scgenept"
  LR=""
fi

# For the stages that DO take a learning rate, "scgenept" in that slot means the lr was
# forgotten. Catch it here rather than letting argparse reject it after SLURM has already
# allocated a GPU and loaded the environment.
case "$STAGE" in
  finetune|predict)
    if [ "$LR" = "scgenept" ]; then
      echo "ERROR: '$STAGE' needs a learning rate before the architecture." >&2
      echo "       Did you mean: $STAGE $CONDITION <lr> scgenept" >&2
      exit 2
    fi
    ;;
esac

case "$STAGE" in
  preprocess|finetune|predict|predict-pretrained) ;;
  *) echo "ERROR: unknown stage '$STAGE' (expected preprocess|finetune|predict|predict-pretrained)" >&2; exit 2 ;;
esac
case "$CONDITION" in
  full|stim|nostim) ;;
  *) echo "ERROR: unknown condition '$CONDITION'" >&2; exit 2 ;;
esac

# RUN_TAG comes from the environment rather than a positional, so it does not disturb the
# lr/arch slot shuffling above. Every stage but preprocess reads it.
RUN_TAG=${RUN_TAG:-}
RUN_TAG_FLAG=""
if [ -n "$RUN_TAG" ]; then
  RUN_TAG_FLAG="--run-tag $RUN_TAG"
fi

# SEED, from the environment like RUN_TAG. ONLY finetune takes it: predict does not train,
# and its control-pool draw is deliberately seed-fixed so every run is scored against the
# same cells. Measured on CD4: the finetune seed moved rho_z from +0.324 to -0.382 on the
# old mem_eff-exhaust axis, while the predict seed changed it by at most 0.04. Pair SEED
# with RUN_TAG or each seed overwrites the previous one's model.
SEED=${SEED:-}
SEED_FLAG=""
if [ -n "$SEED" ]; then
  SEED_FLAG="--seed $SEED"
  if [ -z "$RUN_TAG" ]; then
    echo "REFUSING: SEED=$SEED set without RUN_TAG -- every seed would write the same" >&2
    echo "          results directory and overwrite the previous model." >&2
    exit 2
  fi
fi

SCGENEPT_FLAG=""
if [ -n "$ARCH" ]; then
  if [ "$ARCH" = "scgenept" ]; then
    SCGENEPT_FLAG="--scgenept"
  else
    echo "ERROR: 4th argument must be the literal word 'scgenept' or be omitted (got '$ARCH')" >&2
    exit 2
  fi
fi

echo "=================================================="
echo " stage      : $STAGE"
echo " condition  : $CONDITION"
case "$STAGE" in
  finetune|predict) echo " lr         : $LR" ;;
  predict-pretrained) echo " lr         : (ignored - no fine-tuning)" ;;
esac
echo " model      : ${SCGENEPT_FLAG:-scGPT (default)}"
echo " started    : $(date)"
echo "=================================================="

module load anaconda3
# ~/.bashrc line 18 invokes an alias as a command. Aliases are not expanded in a
# non-interactive shell, so it returns 127. Harmless in itself, and it has always printed
# that warning, but `set -e` promotes it to a fatal error and the job dies before doing any
# work. Suspend errexit across the source only; it is needed just to put conda on PATH.
set +e
source ~/.bashrc
set -e
conda activate /athena/cayuga_0014/scratch/nic4030/envs/scgpt_conda
echo "Activated conda environment"

BASE=/athena/cayuga_0014/scratch/nic4030/scripts/GSE119450_scripts

case "$STAGE" in
  preprocess)
    # lr and scgenept do not apply -- preprocessing runs once per condition, before either.
    cd "$BASE"
    python3 preprocess_GSE119450.py --condition "$CONDITION"
    ;;
  finetune)
    cd "$BASE/perturbation_finetune"
    python3 perturbation_finetune_GSE119450.py \
        --condition "$CONDITION" --lr "$LR" $SCGENEPT_FLAG $RUN_TAG_FLAG $SEED_FLAG
    ;;
  predict)
    cd "$BASE/perturbation_predict"
    python3 perturbation_predict_GSE119450.py \
        --condition "$CONDITION" --lr "$LR" $SCGENEPT_FLAG $RUN_TAG_FLAG
    ;;
  predict-pretrained)
    cd "$BASE/perturbation_predict"
    python3 perturbation_predict_GSE119450.py \
        --condition "$CONDITION" --pretrained $SCGENEPT_FLAG $RUN_TAG_FLAG
    ;;
esac

echo "Finished at $(date)"
