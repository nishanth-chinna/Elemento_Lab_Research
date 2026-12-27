#!/bin/bash
#SBATCH -J cd4_perturb
#SBATCH -p scu-gpu
#SBATCH -t 30:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=80GB
#SBATCH -o ${PROJECT_ROOT}/logs/train/cd4_perturb_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/train/cd4_perturb_%x_%j.err
#
# Usage:
#   sbatch submit_job_cd4_perturb.sh <stage> <condition> [lr] [scgenept]
#
#     stage      preprocess | finetune | predict | predict-pretrained
#     condition  rest | stim8hr | stim48hr
#     lr         learning rate (finetune/predict only). predict-pretrained has none, so it
#                accepts the architecture in this slot instead of needing a placeholder.
#     scgenept   pass the literal word "scgenept" to use scGenePT instead of scGPT
#
#   RUN_TAG=<tag> suffixes the run directory. Pass the SAME tag to both stages -- an
#   untagged predict scores the original weights instead of the tagged run.
#     sbatch --export=ALL,RUN_TAG=repro submit_job_cd4_perturb.sh finetune stim8hr 5e-6
#
#   sbatch submit_job_cd4_perturb.sh preprocess rest
#   sbatch submit_job_cd4_perturb.sh finetune   rest 1e-5
#   sbatch submit_job_cd4_perturb.sh predict    rest 1e-5 scgenept
#
# predict-pretrained scores the un-fine-tuned base model as the control for the DOWNSTREAM
# ranking; lr is ignored, so there is one run per condition per architecture (6, not 30).
# For the full grid use submit_grid.sh, which sets -J per submission so squeue is readable.

set -euo pipefail

STAGE=${1:?stage required: preprocess | finetune | predict | predict-pretrained}
CONDITION=${2:?condition required: rest | stim8hr | stim48hr}
LR=${3:-1e-5}
ARCH=${4:-}

# predict-pretrained takes no lr, so the architecture may sit in the third slot.
if [ "$STAGE" = "predict-pretrained" ] && [ "$LR" = "scgenept" ]; then
  ARCH="scgenept"
  LR=""
fi

# "scgenept" in the lr slot means the lr was forgotten. Caught here rather than by argparse
# after SLURM has already allocated a GPU.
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
  rest|stim8hr|stim48hr) ;;
  *) echo "ERROR: unknown condition '$CONDITION'" >&2; exit 2 ;;
esac

# RUN_TAG and DATA_TAG come from the environment so they do not disturb the lr/arch slots.
# DATA_TAG selects which FILTERED dataset to use: empty reproduces v1, DATA_TAG=v2 uses
# cd4_perturb_<cond>_v2 and writes to its own results dir, so no v1 run is touched.
DATA_TAG=${DATA_TAG:-}
DATA_TAG_FLAG=""
if [ -n "$DATA_TAG" ]; then
  if ! [[ "$DATA_TAG" =~ ^[A-Za-z0-9_-]+$ ]]; then
    echo "ERROR: DATA_TAG must be alphanumeric with - or _ (got '$DATA_TAG')" >&2; exit 2
  fi
  DATA_TAG_FLAG="--data-tag $DATA_TAG"
  if [ ! -d "${PROJECT_ROOT}/data/cd4_perturb_data/cd4_perturb_${CONDITION}_${DATA_TAG}" ]; then
    echo "ERROR: no dataset dir data/cd4_perturb_data/cd4_perturb_${CONDITION}_${DATA_TAG}" >&2
    echo "       run the filter + preprocess for that tag first" >&2; exit 2
  fi
fi

RUN_TAG=${RUN_TAG:-}
RUN_TAG_FLAG=""
if [ -n "$RUN_TAG" ]; then
  RUN_TAG_FLAG="--run-tag $RUN_TAG"
fi

# SEED likewise. Only finetune takes it: predict does not train, and its cell-pool draw stays
# seed-fixed on purpose so replicates are scored against the same pool.
SEED=${SEED:-}
SEED_FLAG=""
if [ -n "$SEED" ]; then
  SEED_FLAG="--seed $SEED"
fi

# DELTA_EVAL_EVERY=N logs pearson_delta / pearson_delta_de on val every N epochs; 0 = off.
# Read this curve, not val_loss, which is flat and uninformative. Costs one no-grad pass.
export DELTA_EVAL_EVERY=${DELTA_EVAL_EVERY:-0}

# EPOCHS raises the finetune ceiling. Only finetune reads it.
EPOCHS=${EPOCHS:-}
EPOCHS_FLAG=""
if [ -n "$EPOCHS" ]; then
  EPOCHS_FLAG="--epochs $EPOCHS"
fi

# Per-gene loss weighting. Both are needed for any effect: naming a gene set without a
# weight above 1.0 leaves the loss unchanged. Only finetune reads them.
LOSS_WEIGHT_GENES=${LOSS_WEIGHT_GENES:-}
LOSS_WEIGHT=${LOSS_WEIGHT:-}
LOSS_FLAGS=""
if [ -n "$LOSS_WEIGHT_GENES" ]; then
  LOSS_FLAGS="--loss-weight-genes $LOSS_WEIGHT_GENES"
fi
if [ -n "$LOSS_WEIGHT" ]; then
  LOSS_FLAGS="$LOSS_FLAGS --loss-weight $LOSS_WEIGHT"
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
echo " delta_eval : every ${DELTA_EVAL_EVERY} epochs (0 = off)"
echo " condition  : $CONDITION"
case "$STAGE" in
  finetune|predict) echo " lr         : $LR" ;;
  predict-pretrained) echo " lr         : (ignored - no fine-tuning)" ;;
esac
echo " model      : ${SCGENEPT_FLAG:-scGPT (default)}"
echo " run tag    : ${RUN_TAG:-none - writes to the directory for this config}"
case "$STAGE" in finetune|predict) echo " seed       : ${SEED:-42 (default)}" ;; esac
case "$STAGE" in finetune) echo " loss weight: ${LOSS_WEIGHT_GENES:-none} x ${LOSS_WEIGHT:-1.0}" ;; esac
echo " started    : $(date)"
echo "=================================================="

module load anaconda3
# ~/.bashrc invokes an alias, which returns 127 in a non-interactive shell and `set -e`
# then makes fatal. Suspend errexit across the source only; it just puts conda on PATH.
set +e
source ~/.bashrc
set -e
conda activate ${PROJECT_ROOT}/envs/scgpt_conda
echo "Activated conda environment"

BASE=${PROJECT_ROOT}/scripts/cd4_perturb_scripts

case "$STAGE" in
  preprocess)
    # lr and scgenept do not apply -- preprocessing runs once per condition, before either.
    cd "$BASE/data_prep"
    python3 preprocess_cd4_perturb.py --condition "$CONDITION"
    ;;
  finetune)
    cd "$BASE/../scgpt_scripts/finetune"
    python3 perturbation_finetune_cd4_perturb.py \
        --condition "$CONDITION" --lr "$LR" $SCGENEPT_FLAG $RUN_TAG_FLAG $DATA_TAG_FLAG $SEED_FLAG $EPOCHS_FLAG $LOSS_FLAGS
    ;;
  predict)
    cd "$BASE/../scgpt_scripts/predict"
    python3 perturbation_predict_cd4_perturb.py \
        --condition "$CONDITION" --lr "$LR" $SCGENEPT_FLAG $RUN_TAG_FLAG $DATA_TAG_FLAG $SEED_FLAG
    ;;
  predict-pretrained)
    cd "$BASE/../scgpt_scripts/predict"
    python3 perturbation_predict_cd4_perturb.py \
        --condition "$CONDITION" --pretrained $SCGENEPT_FLAG $RUN_TAG_FLAG $DATA_TAG_FLAG
    ;;
esac

echo "Finished at $(date)"
