#!/bin/bash
#SBATCH -J xhvg
#SBATCH -p scu-cpu
#SBATCH -t 3-00:00:00
#SBATCH -c 8
#SBATCH --mem=200G
#SBATCH -o ${PROJECT_ROOT}/logs/pipeline/xhvg_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/pipeline/xhvg_%x_%j.err
#
#   sbatch --mem=200G submit_xhvg.sh hvg     # pick the 2000 HVGs + 40 readouts
#   sbatch --mem=64G  submit_xhvg.sh build   # write the 9 h5ads with obsm/X_hvg
#
# Must be a batch job: the hvg stage densifies ~600k x 10,357 per batch_key group, which
# OOMs the 62 GB login node.
set -euo pipefail
STAGE=${1:?stage required: hvg | build}
case "$STAGE" in hvg|build) ;; *) echo "ERROR: unknown stage '$STAGE'" >&2; exit 2 ;; esac

# The hvg stage densifies a whole batch_key group. An 8 GB default allocation dies ~60 s in
# with a bare "Killed", which reads like a code fault rather than a missing --mem.
MEM_MB=${SLURM_MEM_PER_NODE:-0}
if [ "$STAGE" = hvg ] && [ "$MEM_MB" -lt 100000 ] 2>/dev/null; then
  echo "ERROR: hvg stage needs >=100G, got ${MEM_MB}M. Resubmit with --mem=200G." >&2
  exit 4
fi

ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/state_conda/bin/python
HVG_LIST=${HVG_LIST:-$ROOT/data/state_data/cd4_perturb_wide_hvg2000.txt}
OUT_DIR=${OUT_DIR:-$ROOT/data/state_data/cd4_perturb_wide_cs_hvg}
N_TOP=${N_TOP:-2000}
PER_CTX=${PER_CTX:-200000}

echo "host  : $(hostname)  job: ${SLURM_JOB_ID:-none}  stage: $STAGE"
echo "list  : $HVG_LIST"
[ "$STAGE" = build ] && echo "out   : $OUT_DIR"
df -h "$ROOT" | tail -1

if [ "$STAGE" = build ] && [ ! -s "$HVG_LIST" ]; then
  echo "ERROR: $HVG_LIST missing or empty -- run the hvg stage first" >&2; exit 3
fi

"$PY" "$ROOT/scripts/state_scripts/data_prep/add_xhvg_state.py" \
    --stage "$STAGE" --hvg-list "$HVG_LIST" --out-dir "$OUT_DIR" \
    --n-top "$N_TOP" --per-ctx "$PER_CTX"
echo "done $(date)"
