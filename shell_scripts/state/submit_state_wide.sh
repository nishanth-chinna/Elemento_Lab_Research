#!/bin/bash
#SBATCH -J state_wide
#SBATCH -p scu-gpu
#SBATCH -t 36:00:00
#SBATCH --gres=gpu:1
# ~6.5 GB per dataloader worker; 10 workers fit in 300 G, 46 needed 900 G.
#SBATCH --mem=400G
# 12, not 48: 46 workers gave a 32-min startup with ZERO steps (job 4723941) because each
# worker builds its own metadata cache over the 9 files. The I/O fix is the sorted dataset
# plus use_consecutive_loading, not more workers.
#SBATCH -c 12
#SBATCH -o ${PROJECT_ROOT}/logs/train/state_wide_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/train/state_wide_%x_%j.err
#
# STATE on the WIDE CD4 dataset: one dataset spanning all three culture conditions as
# cell_type, cell-level split. submit_job_state_cd4_perturb.sh cannot drive this -- it
# builds DATA from a hardcoded cd4_perturb_<condition> path, one condition per run.
#
#   sbatch submit_state_wide.sh train   [lr]
#   sbatch submit_state_wide.sh predict [lr]
set -euo pipefail

STAGE=${1:?stage required: train | predict}
LR=${2:-1e-4}
case "$STAGE" in train|predict) ;; *) echo "ERROR: unknown stage '$STAGE'" >&2; exit 2 ;; esac

ROOT=${PROJECT_ROOT}
STATE_ENV=${STATE_ENV:-state_conda}
STATE=$ROOT/envs/$STATE_ENV/bin/state

# Default to the SORTED copy: each (cell_type,pert) group is one contiguous run, which
# use_consecutive_loading requires. Unsorted the groups were ~469 separate runs and
# every 512-cell set became ~512 random Lustre reads (16 s/step, job 4719759).
DS_NAME=${DS_NAME:-cd4_perturb_wide_cs_sorted}
DATA=${DATA:-$ROOT/data/state_data/$DS_NAME}
# overridable: the fewshot split lives in a differently-named TOML in the same dir
TOML=${TOML:-$DATA/$DS_NAME.toml}
[ -f "$TOML" ] || { echo "ERROR: no TOML at $TOML" >&2; exit 2; }

# Defaults track Arc's own README example for `state tx train`:
#   data.kwargs.embed_key=X_hvg  training.max_steps=40000  training.batch_size=8  model=state
# `shared` runs 100k steps at batch 8 with basal_mapping_strategy=batch and
# batch_encoder=true -- NOT STATE's defaults (16 / random / False). Match it only when
# comparability with the shared-split results is the point.
MAX_STEPS=${MAX_STEPS:-40000}
BATCH_SIZE=${BATCH_SIZE:-8}      # cell SETS (x cell_set_len=512 cells), NOT cells
MODEL_PRESET=${MODEL_PRESET:-state}   # state (1 enc/dec, 768) | tahoe_best (4 enc/dec, 1440)
# Arc trains ST on ~2000 HVGs in obsm["X_hvg"] (checkpoints are named ST-HVG-*), not the full
# gene matrix. Our h5ads have NO obsm, so this stays empty until they are rebuilt.
EMBED_KEY=${EMBED_KEY:-}
VAL_FREQ=${VAL_FREQ:-1000}
# The 10% val split is 1.05M cells and one full pass measured 78 MINUTES, so at
# VAL_FREQ=1000 over 25k steps validation alone would cost ~32 h. Subsample it.
VAL_SUBSAMPLE=${VAL_SUBSAMPLE:-0.05}
CONSECUTIVE=${CONSECUTIVE:-true}   # requires the sorted dataset; cell_load validates it
PREDICT_ONLY=${PREDICT_ONLY:-1}    # metrics come from cell-eval, not from predict
RUN_SUFFIX=${RUN_SUFFIX:-}
EXTRA_OVERRIDES=${EXTRA_OVERRIDES:-}
# Layout: results/cd4_perturb/state/<name>/ -- name is <split> for a model and
# <split>_<arm> for a baseline, so the name alone says which is which. `state tx train`
# writes output_dir/name/, so setting output_dir to the state/ dir puts the run exactly one
# level deep instead of the old state_<long>/<long>/ double nesting.
RUN_NAME=${RUN_NAME:-${DS_NAME}_${LR}${RUN_SUFFIX}}
NAME="$RUN_NAME"
RUN=$ROOT/results/cd4_perturb/state

CORES=$(nproc 2>/dev/null || echo 1)
NUM_WORKERS=${NUM_WORKERS:-$(( CORES > 1 ? CORES - 2 : 1 ))}

echo "=================================================="
echo " stage       : $STAGE"
echo " host / job  : $(hostname) / ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || echo " no nvidia-smi"
echo " toml        : $TOML"
echo " lr          : $LR"
echo " max_steps   : $MAX_STEPS"
echo " model       : $MODEL_PRESET   embed_key: ${EMBED_KEY:-<none, full gene space>}"
echo " batch_size  : $BATCH_SIZE  (= $((BATCH_SIZE * 512)) cells/step)"
echo " val_freq    : $VAL_FREQ   val_subsample: $VAL_SUBSAMPLE"
echo " num_workers : $NUM_WORKERS  (cores=$CORES)"
echo " consecutive : $CONSECUTIVE"
echo " run         : $RUN"
echo "=================================================="

case "$STAGE" in
  train)
    mkdir -p "$RUN"
    "$STATE" tx train \
        data.kwargs.toml_config_path="$TOML" \
        data.kwargs.pert_col=gene \
        data.kwargs.cell_type_key=cell_type \
        data.kwargs.batch_col=gem_group \
        data.kwargs.control_pert=non-targeting \
        data.kwargs.num_workers="$NUM_WORKERS" \
        model="$MODEL_PRESET" \
        ${EMBED_KEY:+data.kwargs.embed_key=$EMBED_KEY} \
        training.lr="$LR" \
        training.max_steps="$MAX_STEPS" \
        training.batch_size="$BATCH_SIZE" \
        training.val_freq="$VAL_FREQ" \
        data.kwargs.val_subsample_fraction="$VAL_SUBSAMPLE" \
        data.kwargs.use_consecutive_loading="$CONSECUTIVE" \
        training.ckpt_every_n_steps="$VAL_FREQ" \
        use_wandb=false \
        name="$NAME" \
        output_dir="$RUN" \
        $EXTRA_OVERRIDES
    ;;
  predict)
    # --output-dir must be the NESTED <RUN>/<name> dir holding config.yaml; `state tx
    # train` writes to output_dir/name/. --checkpoint resolves under <output-dir>/
    # checkpoints/ despite the help text, so pass "best.ckpt", not "checkpoints/best.ckpt".
    MODELDIR="$RUN/$NAME"
    CKPT_NAME=${CKPT_NAME:-best.ckpt}
    [ -f "$MODELDIR/config.yaml" ] || { echo "ERROR: no config.yaml at $MODELDIR" >&2; exit 2; }
    [ -f "$MODELDIR/checkpoints/$CKPT_NAME" ] || { echo "ERROR: no $CKPT_NAME in $MODELDIR/checkpoints" >&2; exit 2; }
    # --predict-only: write adata_{pred,real}.h5ad and compute NO metrics. predict's own
    # evaluator hardcodes skip_metrics, so its table has two fewer columns than
    # `cell-eval run` and cannot be diffed against a baseline. It is also what made this
    # job blow a 6 h wall (job 4728147): the DE pass is ~10 h at its 12 threads.
    # Score afterwards with shell_scripts/analysis/submit_celleval_baseline.sh.
    "$STATE" tx predict --output-dir "$MODELDIR" --checkpoint "$CKPT_NAME" ${PREDICT_ONLY:+--predict-only}
    ;;
esac
echo "done $(date)"
