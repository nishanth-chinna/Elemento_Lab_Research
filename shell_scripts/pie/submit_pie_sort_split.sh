#!/bin/bash
#SBATCH -J piesortsplit
#SBATCH -p scu-cpu
#SBATCH -t 12:00:00
#SBATCH -c 8
#SBATCH --mem=400G
#SBATCH -o ${PROJECT_ROOT}/logs/pipeline/piesortsplit_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/pipeline/piesortsplit_%x_%j.err
#
# Stage 2a + 3: sort the expression h5ads so each (condition, perturbation) group is one
# contiguous run, then inherit STATE's per-context split.
#
# 400 G is not padding: sort_pie_expression.py does a full read_h5ad and the files are
# 104-124 GB each, plus a reorder copy. This CANNOT run on a login node (62 GB).
# Sorting takes prep from ~31 h to 17.5 min, so it is not optional.
#
#   sbatch submit_pie_sort_split.sh sort <rest|stim8hr|stim48hr>
#   sbatch submit_pie_sort_split.sh split
set -euo pipefail
STAGE=${1:?stage: sort | split}
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/pie_conda/bin/python
SRC=${SRC:-$ROOT/data/pie_data/cd4_perturb_wide}
DST=${DST:-$ROOT/data/pie_data/cd4_perturb_wide_sorted}

echo "host : $(hostname)   job: ${SLURM_JOB_ID:-none}   stage: $STAGE"
case "$STAGE" in
  sort)
    C=${2:?condition}
    F=$SRC/expression/${C}_selected_perts_pie_wide.h5ad
    [ -f "$F" ] || { echo "ERROR: missing $F" >&2; exit 2; }
    mkdir -p "$DST/expression"
    "$PY" "$ROOT/scripts/pie_scripts/data_prep/sort_pie_expression.py" \
      --h5ad "$F" --out "$DST/expression/$(basename "$F")"
    ;;
  split)
    # Writes splits_shared -- the split the reported run trained on. The script's own
    # --out-dir default writes splits_fs701515, a DIFFERENT draw; pass it explicitly.
    "$PY" "$ROOT/scripts/pie_scripts/data_prep/make_split_from_state.py" \
      --preprocessed "$DST/preprocessed/cd4_perturb" \
      --out-dir "$DST/splits_shared" \
      --state-toml "$ROOT/data/state_data/cd4_perturb_wide_cs_hvg/cd4_perturb_wide_fs701515.toml"
    ;;
  *) echo "ERROR: unknown stage '$STAGE'" >&2; exit 2 ;;
esac
echo "done $(date)"
