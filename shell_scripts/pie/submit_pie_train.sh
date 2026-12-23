#!/bin/bash
#SBATCH -J pietrain
#SBATCH -p scu-gpu
#SBATCH -t 48:00:00
#SBATCH -c 16
#SBATCH --mem=250G
#SBATCH --gres=gpu:1
#SBATCH -o ${PROJECT_ROOT}/logs/train/pietrain_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/train/pietrain_%x_%j.err
#
#   sbatch submit_pie_train.sh                 # train cd4_perturb FROM SCRATCH
#   MAX_STEPS=200 sbatch submit_pie_train.sh   # short run
#
# From scratch: no checkpoint, dataset_weights={cd4_perturb:1.0}. SPLIT defaults to
# splits_shared -- the per-context split the reported run was trained on.
# No experiment overlay: pie composes configs from its install dir, so every ??? is given
# as a CLI override instead of adding a file to site-packages.
set -euo pipefail

ROOT=${PROJECT_ROOT}
PIE=$ROOT/envs/pie_conda/bin/pie
PY=$ROOT/envs/pie_conda/bin/python
export HF_HOME=$ROOT/data/pie_data/hf_cache
export PIE_DATA_ROOT=$ROOT/data/pie_data
export PIE_RUNS_ROOT=$ROOT/results/cd4_perturb/pie
export PIE_CACHE_DIR=$ROOT/data/pie_data/cache   # required by pie.utils.ENV_ROOTS

# default repointed off the deleted v1 dataset (2026-12-09); wide_sorted is the live one
PP=${PP:-$ROOT/data/pie_data/cd4_perturb_wide_sorted/preprocessed/cd4_perturb}
SPLIT=${SPLIT:-$ROOT/data/pie_data/cd4_perturb_wide_sorted/splits_shared}
NAME=${NAME:-cd4_perturb_scratch}
SRC=$PIE_DATA_ROOT/sources
# 25000: at ~8.5h for 10k steps this is ~21h, inside the 48h limit. The 10k default gave
# ~20 epochs on 8,143 rows but only ~4-7 on the full screen; best_auprc.ckpt guards overrun.
MAX_STEPS=${MAX_STEPS:-25000}
LR=${LR:-1.0e-4}            # their value, tuned at eff batch 128; ours is 16

[ -f "$PP/meta.json" ] || { echo "ERROR: $PP/meta.json missing (run the process/prep pipeline first)" >&2; exit 2; }
mkdir -p "$ROOT/logs" "$PIE_RUNS_ROOT"

# Not auto-generated: make_split_from_state.py needs the STATE toml, and its default
# reproduces splits_fs701515, not splits_shared.
if [ ! -f "$SPLIT/train.json" ]; then
  echo "ERROR: $SPLIT/train.json missing. Build it with:" >&2
  echo "  make_split_from_state.py --preprocessed $PP --out-dir $SPLIT \\" >&2
  echo "    --state-toml \$ROOT/data/state_data/cd4_perturb_wide_cs_hvg/cd4_perturb_wide_fs701515.toml" >&2
  exit 2
fi

echo "host    : $(hostname)   job: ${SLURM_JOB_ID:-none}"
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader 2>/dev/null || true
echo "data    : $PP"
echo "splits  : $SPLIT"
echo "run_dir : $PIE_RUNS_ROOT/$NAME"
echo "steps   : $MAX_STEPS"
echo "lr      : $LR"
"$PY" -c "
import json; m=json.load(open('$PP/meta.json'))
print('  rows',m['num_rows'],' genes',m['num_genes'],' contexts',m['num_contexts'],' perts',m['num_perts'])"
echo "--------------------------------------------------"

# context_text is included so the source set matches the released checkpoint, which keeps a
# later fine-tune drop-in. Our contexts have no Cellosaurus entry, so those tokens are
# simply absent and get masked (data/dataset.py skips a source whose tokens() is None).
RUNNER=("$PIE" train); [ "${CSVLOG:-1}" = "1" ] && RUNNER=("$PY" "$ROOT/scripts/pie_scripts/pie_csvlogger.py" train)
"${RUNNER[@]}" \
  experiment_name="$NAME" \
  seed=42 \
  overwrite="${OVERWRITE:-false}" \
  data.preprocessed_dirs="[$PP]" \
  data.dataset_weights="{cd4_perturb: 1.0}" \
  data.split_dir="$SPLIT" \
  data.source_dirs="{esm2: $SRC/esm2, ncbi_text: $SRC/ncbi_text, string_space: $SRC/string_space, depmap_gene_effect: $SRC/depmap_gene_effect, context_text: $SRC/context_text, perturbation_text: $SRC/perturbation_text, smiles: $SRC/smiles, l1000_tas: $SRC/l1000_tas, prism_secondary: $SRC/prism_secondary, jump_morphology: $SRC/jump_morphology}" \
  data.gene_text_dir="$SRC/gene_text" \
  data.delta_p.bin_width_fold_change=1.01 \
  data.evidence.seed=0 \
  data.evidence.chunk=2048 \
  data.batch_size="${BATCH:-16}" \
  optimizer.lr="$LR" \
  trainer.devices=1 \
  trainer.num_nodes=1 \
  trainer.max_steps="$MAX_STEPS" \
  trainer.accumulate_grad_batches="${ACCUM:-1}" \
  logger.enabled="${LOGGER_ENABLED:-true}"

echo "--------------------------------------------------"
ls -1sh "$PIE_RUNS_ROOT/$NAME" 2>/dev/null | head
echo "done $(date)"
