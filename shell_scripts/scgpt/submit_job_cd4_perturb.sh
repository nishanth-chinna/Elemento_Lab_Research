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
#   RUN_TAG=<tag> in the environment suffixes the run directory, so a config can be
#   re-trained and re-scored without replacing what is already there. Pass the SAME tag to
#   both stages: predict reads the model from the tagged directory and writes results back
#   into it, so an untagged predict would score the original weights.
#     sbatch --export=ALL,RUN_TAG=repro submit_job_cd4_perturb.sh finetune stim8hr 5e-6
#     sbatch --export=ALL,RUN_TAG=repro submit_job_cd4_perturb.sh predict  stim8hr 5e-6
#
#   sbatch submit_job_cd4_perturb.sh preprocess rest
#   sbatch submit_job_cd4_perturb.sh finetune   rest 1e-5
#   sbatch submit_job_cd4_perturb.sh predict    rest 1e-5 scgenept
#
# predict-pretrained scores the un-fine-tuned base model. It is the control for whether
# fine-tuning improves the DOWNSTREAM ranking, not just the held-out metric. lr is ignored,
# so there is one such run per condition per architecture (6 total, not 30):
#   sbatch submit_job_cd4_perturb.sh predict-pretrained rest
#   sbatch submit_job_cd4_perturb.sh predict-pretrained rest scgenept
#
# Submit the whole grid (30 runs):
#   for c in rest stim8hr stim48hr; do
#     for lr in 1e-6 5e-6 1e-5 5e-5 1e-4; do
#       for a in "" scgenept; do
#         sbatch -J "ft-$c-$lr${a:+-sg}" submit_job_cd4_perturb.sh finetune $c $lr $a
#       done
#     done
#   done
#
# -J is set per submission above so squeue is readable; SBATCH directives cannot read the
# script's own arguments, so it has to be passed to sbatch rather than set in here.

set -euo pipefail

STAGE=${1:?stage required: preprocess | finetune | predict | predict-pretrained}
CONDITION=${2:?condition required: rest | stim8hr | stim48hr}
LR=${3:-1e-5}
ARCH=${4:-}

# predict-pretrained has no learning rate, so accept the architecture in the third slot and
# skip the placeholder. Both spellings work:
#   predict-pretrained rest scgenept
#   predict-pretrained rest - scgenept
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
  rest|stim8hr|stim48hr) ;;
  *) echo "ERROR: unknown condition '$CONDITION'" >&2; exit 2 ;;
esac

# RUN_TAG comes from the environment rather than a positional, so it does not disturb the
# lr/arch slot shuffling above. Every stage but preprocess reads it.
# DATA_TAG selects which FILTERED dataset to fine-tune on. Empty (default) reproduces v1
# exactly. DATA_TAG=v2 uses data/cd4_perturb_data/cd4_perturb_<cond>_v2 (311 perturbations
# including the curated signature arm) and writes to its own results directory, so no v1
# run is touched. Why it matters: in v1 only 6 of the 58 expected-direction candidates are
# in the dataset at all (2 train, 4 test); the other 52 are absent, so the candidate rho is
# literature agreement for genes that were never measured. v2 raises that to ~31.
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

# DELTA_EVAL_EVERY=N logs pearson_delta / pearson_delta_de on the val split every N
# epochs. val_loss is masked MSE over all genes and collapses to the basal-reconstruction
# solution within ~20 batches, so it is flat and uninformative about perturbation
# prediction; this is the curve worth reading. 0 = off. Costs one extra no-grad val pass.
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
# ~/.bashrc line 18 invokes an alias as a command. Aliases are not expanded in a
# non-interactive shell, so it returns 127. Harmless in itself, and it has always printed
# that warning, but `set -e` promotes it to a fatal error and the job dies before doing any
# work. Suspend errexit across the source only; it is needed just to put conda on PATH.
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
