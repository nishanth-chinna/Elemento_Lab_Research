#!/bin/bash
#SBATCH -J dsort
#SBATCH -p scu-cpu
#SBATCH -t 8:00:00
#SBATCH -c 4
#SBATCH --mem=420G
#SBATCH -o ${PROJECT_ROOT}/logs/pipeline/dsort_%A_%a.out
#SBATCH -e ${PROJECT_ROOT}/logs/pipeline/dsort_%A_%a.err
#SBATCH --array=0-8%3
#
# Re-sort the shared dataset by (donor, cell_type, pert) in place, so
# basal_mapping_strategy=batch keeps each group one contiguous run. Without this,
# use_consecutive_loading breaks and we regress to the 16 s/step I/O problem.
# %3 because each task holds the whole file in memory twice (read + reorder copy).
set -euo pipefail
ROOT=${PROJECT_ROOT}
D=$ROOT/data/state_data/cd4_perturb_shared
STEM=cd4_perturb_wide_cs_sorted
SPLITS=(train val test); CTX=(rest stim8hr stim48hr)
i=${SLURM_ARRAY_TASK_ID:-0}
S=${SPLITS[$((i / 3))]}; C=${CTX[$((i % 3))]}
F=$D/$S/${STEM}_${S}_${C}.h5ad
echo "task $i -> $S/$C  $F"
exec "$ROOT/envs/state_conda/bin/python" "$ROOT/scripts/state_scripts/data_prep/sort_state_h5ad.py" \
  --h5ad "$F" --batch-col donor
