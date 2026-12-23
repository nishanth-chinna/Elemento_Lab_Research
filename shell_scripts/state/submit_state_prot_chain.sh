#!/bin/bash
#SBATCH -J protchain
#SBATCH -p scu-cpu
#SBATCH -t 10:00:00
#SBATCH -c 8
#SBATCH --mem=700G
#SBATCH -o ${PROJECT_ROOT}/logs/pipeline/protchain_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/pipeline/protchain_%x_%j.err
#
# Stage of the protected-axis STATE rebuild. Everything writes to *_prot_* paths; the
# original cd4_perturb_wide_* and cd4_perturb_shared datasets are never touched.
#   split <cond>  cd4_perturb_wide_prot_<cond>  -> cd4_perturb_prot_cs/{train,val,test}/
#   sort  <split> <cond>   re-sort that file in place by (donor, cell_type, pert); without
#                          this use_consecutive_loading breaks and training regresses from
#                          ~6 h to ~143 h for 25k steps.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/state_conda/bin/python
OUT=cd4_perturb_prot_cs
STAGE=${1:?stage: split | sort | toml}
case "$STAGE" in
  split)
    C=${2:?condition}
    "$PY" "$ROOT/scripts/state_scripts/data_prep/make_cellsplit_state_wide.py" \
      --stage split --condition "$C" --in-tag prot --out-name "$OUT"
    ;;
  toml)
    "$PY" "$ROOT/scripts/state_scripts/data_prep/make_cellsplit_state_wide.py" \
      --stage toml --out-name "$OUT"
    ;;
  sort)
    S=${2:?split}; C=${3:?condition}
    F=$ROOT/data/state_data/$OUT/$S/${OUT}_${S}_${C}.h5ad
    [ -f "$F" ] || { echo "ERROR: missing $F" >&2; exit 2; }
    # NO --batch-col: that makes donor the PRIMARY key, so each (cell_type, pert) group
    # recurs once per donor and cell_load's use_consecutive_loading validator rejects it.
    # The working cd4_perturb_shared files are contiguous by gene (4,499 runs / 4,499 genes).
    "$PY" "$ROOT/scripts/state_scripts/data_prep/sort_state_h5ad.py" --h5ad "$F"
    ;;
esac
echo "done $(date)"
