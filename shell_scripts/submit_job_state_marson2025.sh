#!/bin/bash
#SBATCH -J state_marson
#SBATCH -p scu-gpu
#SBATCH -t 30:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=80GB
# 12 cores, because the data module forks num_workers=12 dataloader processes
# (state/configs/data/perturbation.yaml). Without this line SLURM allocates ONE cpu
# -- measured on job 3705548: AllocTRES cpu=1 -- so all 12 workers contend for a
# single core and the GPU idles ~97% of wall time (8.45 s/step wall vs 0.196 s of
# actual compute). This is a CPU-starvation bug, not a reason to lower num_workers.
#SBATCH -c 12
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/train/state_marson_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/train/state_marson_%x_%j.err
#
# Arc Institute STATE on marson2025, mirroring submit_job_marson2025.sh so the two
# model families are driven the same way.
#
# Usage:
#   sbatch submit_job_state_marson2025.sh <stage> <condition> [lr] [init_ckpt]
#
#     stage      preprocess | train | predict | predict-pretrained
#     condition  rest | stim8hr | stim48hr
#     lr         learning rate (train only; STATE's default is 1e-4)
#     init_ckpt  optional path to a pretrained STATE checkpoint. Supplying it makes the
#                run a FINE-TUNE (model.kwargs.init_from); omitting it trains from scratch.
#                Those are different experiments -- scGPT runs are all fine-tunes, so a
#                from-scratch STATE run is not a like-for-like comparison.
#
#   sbatch submit_job_state_marson2025.sh preprocess rest
#   sbatch submit_job_state_marson2025.sh train      rest 1e-4
#   sbatch submit_job_state_marson2025.sh train      rest 1e-4 /path/to/ST-Tahoe.ckpt
#   sbatch submit_job_state_marson2025.sh predict    rest 1e-4
#
# predict-pretrained runs the DOWNLOADED Replogle checkpoint with no fine-tuning at all.
# It is the control for whether fine-tuning adds anything, matching predict-pretrained in
# the scGPT submit script. The 4th argument selects the model directory; it defaults to
# the full-gene-space jurkat split.
#   sbatch submit_job_state_marson2025.sh predict-pretrained rest - \
#          /athena/cayuga_0014/scratch/nic4030/models/state/st-x-replogle-full-jurkat
#
# STATE lives in its own environment: it needs torch>=2.7 and numpy>=2.2, while
# scgpt_conda is pinned at torch 2.1.2 / numpy 1.26.4. Installing it there would
# have broken scGPT.

set -euo pipefail

STAGE=${1:?stage required: preprocess | train | testeval | predict | predict-pretrained}
CONDITION=${2:?condition required: rest | stim8hr | stim48hr}
LR=${3:-1e-4}
# Positional 4 if given, otherwise the environment. The bare ${4:-} this used to be
# UNCONDITIONALLY overwrote an exported INIT_CKPT with an empty positional, so
# `INIT_CKPT=... sbatch ... train stim8hr 1e-4` silently trained from scratch while the
# header still printed a value. That cost one wasted GPU run on 2026-11-08.
INIT_CKPT=${4:-${INIT_CKPT:-}}

case "$STAGE" in
  preprocess|train|testeval|predict|predict-pretrained) ;;
  *) echo "ERROR: unknown stage '$STAGE'" >&2; exit 2 ;;
esac
case "$CONDITION" in
  rest|stim8hr|stim48hr) ;;
  *) echo "ERROR: unknown condition '$CONDITION'" >&2; exit 2 ;;
esac

ROOT=/athena/cayuga_0014/scratch/nic4030

# STATE_ENV defaults to state_conda, built 2026-11-09 with the upper bounds arc-state
# leaves open: transformers<5 (transformers 5's validate_architecture refuses the released
# checkpoints' 328-dim / 12-head config even with head_dim given) and pandas<3 (pandas 3's
# nullable str dtype makes anndata write obs/_index as an h5 group cell_load cannot read).
# envs/state_env has transformers 5.15.0 / pandas 3.0.5 and CANNOT warm-start from the
# pretrained checkpoints -- it is left in place but is not the default.
STATE_ENV=${STATE_ENV:-state_conda}
PY=$ROOT/envs/$STATE_ENV/bin/python

# Training-budget knobs, all overridable from the environment.
MAX_STEPS=${MAX_STEPS:-8000}      # placeholder: calibrate from the first run's step rate
BATCH_SIZE=${BATCH_SIZE:-16}      # 16 cell SETS (= 16 x cell_set_len cells), NOT 16 cells
VAL_FREQ=${VAL_FREQ:-500}         # library default 2000 is too coarse for an 8000-step run

# Arbitrary extra hydra overrides, space-separated. Needed for warm-starting: the released
# Replogle checkpoints were trained at hidden_dim=328 / cell_set_len=64 while this repo's
# default model config is 768 / 512. Those two values feed transformer_backbone_kwargs via
# ${model.kwargs.hidden_dim} and ${model.kwargs.cell_set_len}, and every other backbone
# kwarg already matches -- so WITHOUT matching them init_from shape-filters away the entire
# backbone and "fine-tuning" silently becomes training from scratch. Example:
#   EXTRA_OVERRIDES="model.kwargs.hidden_dim=328 model.kwargs.cell_set_len=64"
EXTRA_OVERRIDES=${EXTRA_OVERRIDES:-}

# RUN_SUFFIX keeps a smoke test or a variant from overwriting a real run's output dir.
RUN_SUFFIX=${RUN_SUFFIX:-}
STATE=$ROOT/envs/$STATE_ENV/bin/state
BASE=$ROOT/scripts/state_scripts
# DATA_ROOT lets a re-preprocessed copy be used without overwriting the original. The
# originals in data/state_data/ were written before the pandas-3 nullable-string fix and
# have obs/_index as an h5 GROUP, which cell_load cannot read, so they are unusable for
# training -- but they are kept rather than deleted.
# Keep the dataloader worker count at or below the cores SLURM actually gave us. Oversub-
# scribing cores makes the workers contend and the GPU starve; `nproc` inside the job
# reports the cgroup allocation, so it is the honest ceiling. One core is left for the
# main process and the pin_memory thread.
# PERT_FEATURES switches the perturbation representation from a learned ONE-HOT SLOT to a
# feature vector, which is what allows STATE to say anything at all about a perturbation
# held out of training. With the default one-hot, the perturbation only indexes a column of
# pert_encoder.0.weight, so a held-out gene's column never gets a gradient and stays at
# init -- measured on run state_marson2025_stim8hr_v2_1e-4: column norms 1.1309 +/- 0.136
# for the 205 train perts vs 0.9038 +/- 0.015 for the 83 test perts, against the 0.9058
# expected from untouched init (Mann-Whitney p = 3e-40). Build the file with
# scripts/state_scripts/build_pert_features.py, which refuses to emit partial coverage
# because cell_load would silently zero-fill the gaps onto the control embedding.
PERT_FEATURES=${PERT_FEATURES:-}
if [ -n "$PERT_FEATURES" ] && [ ! -f "$PERT_FEATURES" ]; then
  echo "ERROR: PERT_FEATURES set but not a file: $PERT_FEATURES" >&2; exit 2
fi

CORES=$(nproc 2>/dev/null || echo 1)
NUM_WORKERS=${NUM_WORKERS:-$(( CORES > 1 ? CORES - 2 : 1 ))}

DATA_ROOT=${DATA_ROOT:-$ROOT/data/state_data}

# DATA_TAG picks which preprocessed dataset to use, and MUST match the tag the STATE
# preprocess stage was run with. Empty = v1 (240 perturbations). DATA_TAG=v2 = the
# re-filtered dataset (311 perturbations incl. the curated signature arm) with the v2
# stratified split. It is threaded into DATA, RUN and the run name so a v1 and a v2 run at
# the same lr cannot overwrite each other's output.
DATA_TAG=${DATA_TAG:-}
DATA_SFX=${DATA_TAG:+_$DATA_TAG}
DATA=$DATA_ROOT/marson2025_${CONDITION}${DATA_SFX}
RUN=$ROOT/results/state_marson2025_${CONDITION}${DATA_SFX}_${LR}${RUN_SUFFIX}

# Resolve the TOML and the h5ad by glob rather than by constructed name: the preprocess
# stage tags the TOML filename but not the h5ad (the h5ad is identified by its directory),
# so hardcoding either spelling breaks for one tag or the other. Requiring exactly one of
# each also catches a half-written dataset dir before a GPU is allocated.
resolve_one() {   # $1 = glob pattern, $2 = human label
  local m=( $1 )
  if [ ! -e "${m[0]}" ]; then echo "ERROR: no $2 matching $1" >&2; exit 2; fi
  if [ "${#m[@]}" -ne 1 ]; then echo "ERROR: ${#m[@]} $2 files match $1; expected 1" >&2; exit 2; fi
  echo "${m[0]}"
}

echo "=================================================="
echo " stage      : $STAGE"
echo " condition  : $CONDITION"
case "$STAGE" in
  train)   echo " data tag   : ${DATA_TAG:-<none = v1, 240 perts>}"
           echo " cores/workers: $CORES / $NUM_WORKERS"
           echo " pert repr  : ${PERT_FEATURES:-<one-hot: CANNOT predict held-out perturbations>}"
           echo " data dir   : $DATA"
           echo " lr         : $LR"
           echo " max_steps  : $MAX_STEPS"
           echo " batch_size : $BATCH_SIZE  (cell SETS; x cell_set_len=512 cells each)"
           echo " val_freq   : $VAL_FREQ"
           echo " init_from  : ${INIT_CKPT:-<none -- TRAINING FROM SCRATCH>}"
           echo " overrides  : ${EXTRA_OVERRIDES:-<none>}"
           echo " init from  : ${INIT_CKPT:-(none - training from scratch)}" ;;
  predict) echo " run dir    : $RUN" ;;
esac
echo " started    : $(date)"
echo "=================================================="

module load anaconda3
# ~/.bashrc invokes an alias as a command and returns 127; harmless, but `set -e`
# would make it fatal. Suspend errexit across the source only.
set +e
source ~/.bashrc
set -e

case "$STAGE" in
  preprocess)
    # Uses scanpy from the analysis env; no STATE import needed.
    $ROOT/envs/pertpy_env/bin/python "$BASE/preprocess_marson2025_state.py" --condition "$CONDITION"
    ;;

  train)
    EXTRA=""
    if [ -n "$INIT_CKPT" ]; then
      [ -f "$INIT_CKPT" ] || { echo "ERROR: checkpoint not found: $INIT_CKPT" >&2; exit 2; }
      EXTRA="model.kwargs.init_from=$INIT_CKPT"
    fi
    mkdir -p "$RUN"
    # MAX_STEPS and BATCH_SIZE are passed explicitly. The library default is
    # max_steps=400000 at batch_size=16, and ONE STATE batch is 16 cell SETS of
    # cell_set_len=512 cells = 8192 cells, so the default would process 3.3e9 cell
    # presentations -- orders of magnitude past this script's 30 h wall. Left implicit, a
    # run simply gets killed at 30 h and you keep whichever checkpoint landed on the last
    # ckpt_every_n_steps=2000 boundary, which is not a converged model and not reproducible.
    # Calibrate MAX_STEPS from the step rate the first run logs, then fix it.
    #
    # Do NOT set BATCH_SIZE to 32 to "match scGPT": scGPT's 32 is 32 CELLS, STATE's 16 is
    # 16 cell sets = 8192 cells. 32 would be 16384 cells per step through an 8-layer
    # transformer over 512-length sequences, which will OOM on an 80 GB card.
    $STATE tx train \
        data.kwargs.toml_config_path="$(resolve_one "$DATA/*.toml" TOML)" \
        data.kwargs.pert_col=gene \
        data.kwargs.cell_type_key=cell_type \
        data.kwargs.batch_col=gem_group \
        data.kwargs.control_pert=non-targeting \
        training.lr="$LR" \
        training.max_steps="$MAX_STEPS" \
        training.batch_size="$BATCH_SIZE" \
        training.val_freq="$VAL_FREQ" \
        data.kwargs.num_workers="$NUM_WORKERS" \
        ${PERT_FEATURES:+data.kwargs.perturbation_features_file="$PERT_FEATURES"} \
        training.ckpt_every_n_steps="$VAL_FREQ" \
        use_wandb=false \
        name="marson2025_${CONDITION}${DATA_SFX}_${LR}" \
        output_dir="$RUN" \
        $EXTRA $EXTRA_OVERRIDES
    ;;

  testeval)
    # Evaluate on the HELD-OUT TEST SPLIT (the perturbations copied from the GEARS
    # pickle). Two commands: predict writes the prediction, cell-eval scores it.
    #
    # `state tx predict` is run with --predict-only and computes NO metrics. Its internal
    # evaluator hardcodes skip_metrics=["pearson_edistance", "clustering_agreement"]
    # (state/_cli/_tx/_predict.py ~l.617 and ~l.852), so its table carries two fewer
    # columns than anything `cell-eval run` produces. That made the model/baseline
    # comparison impossible: `cell-eval score` aborted on the column mismatch, and a
    # hand-rolled diff dropped those two columns without saying so. All metrics now come
    # from submit_celleval_baseline.sh, which runs `cell-eval run --profile full` on BOTH
    # the prediction and the baseline -- same command, same profile, identical columns --
    # so the diff is valid and `cell-eval score` works as shipped.
    #
    # Two path traps, both hit on 2026-11-09:
    #   * --output-dir must be the NESTED <RUN>/<name> dir that holds config.yaml, because
    #     `state tx train` writes to output_dir/name/. Passing <RUN> gives
    #     "Could not find config file: <RUN>/config.yaml".
    #   * --checkpoint is resolved under <output-dir>/checkpoints/ despite the help text
    #     saying "relative to the output directory", so pass "best.ckpt", NOT
    #     "checkpoints/best.ckpt" (that yields checkpoints/checkpoints/best.ckpt).
    #
    # best.ckpt is the minimum-val_loss checkpoint (ModelCheckpoint monitors val_loss,
    # mode=min, save_top_k=1). There is no EarlyStopping in arc-state, so training always
    # runs to max_steps and best.ckpt is the only convergence selection you get.
    NAME="marson2025_${CONDITION}${DATA_SFX}_${LR}"
    MODELDIR="$RUN/$NAME"
    CKPT_NAME=${CKPT_NAME:-best.ckpt}
    [ -f "$MODELDIR/config.yaml" ] || { echo "ERROR: no config.yaml at $MODELDIR" >&2; exit 2; }
    [ -f "$MODELDIR/checkpoints/$CKPT_NAME" ] || { echo "ERROR: no checkpoint $CKPT_NAME in $MODELDIR/checkpoints/" >&2; exit 2; }
    EV="$MODELDIR/eval_${CKPT_NAME}"
    echo " model dir  : $MODELDIR"
    echo " checkpoint : $CKPT_NAME"
    echo " eval dir   : $EV"

    if [ -s "$EV/adata_pred.h5ad" ] && [ -s "$EV/adata_real.h5ad" ] && [ "${FORCE_PREDICT:-0}" != "1" ]; then
      echo "--- reusing existing adata_pred.h5ad / adata_real.h5ad (FORCE_PREDICT=1 to redo) ---"
    else
      echo "--- state tx predict --predict-only (prediction only, no metrics) ---"
      # Never add --skip-adatas here: it suppresses exactly the two files cell-eval needs,
      # and with --predict-only the command would then produce nothing at all (predict
      # rejects the combination at _predict.py l.117).
      $STATE tx predict --output-dir "$MODELDIR" --checkpoint "$CKPT_NAME" --predict-only
    fi

    echo "--- cell-eval: model, control-only baseline, and the diff ---"
    # Run inline rather than sbatch'd so this job either produces metrics or fails
    # visibly. These are CPU statistics over the saved AnnDatas; the GPU idles through
    # them, which is the price of keeping prediction and scoring in one reproducible job.
    THREADS=${THREADS:-${SLURM_CPUS_PER_TASK:-8}} \
    STATE_ENV=$STATE_ENV CE_PROFILE=${CE_PROFILE:-full} CEILING=${CEILING:-0} \
      bash "$ROOT/scripts/shell_scripts/submit_celleval_baseline.sh" "$EV"
    ;;

  predict)
    $PY "$BASE/state_predict_marson2025.py" --condition "$CONDITION" --lr "$LR"
    ;;

  predict-pretrained)
    # No fine-tuning: the downloaded checkpoint is applied as-is. Note this uses the
    # PRETRAINED model's perturbation vocabulary and gene space, so perturbations absent
    # from pert_onehot_map.pt cannot be encoded at all -- check the overlap before
    # reading anything into the output.
    MODEL=${4:-$ROOT/models/state/st-x-replogle-full-jurkat}
    [ -d "$MODEL" ] || { echo "ERROR: model dir not found: $MODEL" >&2; exit 2; }
    OUTDIR=$ROOT/results/state_pretrained_marson2025_${CONDITION}${DATA_SFX}
    mkdir -p "$OUTDIR"
    echo " model dir  : $MODEL"
    $STATE tx infer \
        --model-dir    "$MODEL" \
        --checkpoint   "$MODEL/checkpoints/best.ckpt" \
        --adata        "$(resolve_one "$DATA/*.h5ad" h5ad)" \
        --pert-col     gene \
        --celltype-col cell_type \
        --control-pert non-targeting \
        --output       "$OUTDIR/marson2025_${CONDITION}${DATA_SFX}_simulated.h5ad"
    ;;
esac

echo "Finished at $(date)"
