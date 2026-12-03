#!/bin/bash
#SBATCH -J filterkd
#SBATCH -p scu-cpu
#SBATCH -t 48:00:00
#SBATCH -c 8
#SBATCH --mem=320G
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/filter/filterkd_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/filter/filterkd_%x_%j.err
#
# Re-run the ORIGINAL v1 filter at a different knockdown gate.
#
#   KD_GATE=50 sbatch -J f-stim8hr submit_filter_kd.sh stim8hr
#
# Reads  data/marson2025_data/D*_<cond>.assigned_guide.h5ad  (read-only, ~600 GB streamed)
# Writes data/marson2025_data/<cond>_selected_perts_kd<KD_GATE>.h5ad
#
# This is filter_marson2025.py -- the v1 filter -- NOT filter_marson2025_v2.py. The only
# change from the dataset that backs the existing models is the knockdown gate (75 -> 50);
# every other filter is identical: on-target KD, target_baseMean>10, effect_size<0, and the
# 125/100/25 high/medium/low effect tiers.
#
# WHY THE OUT_TAG MATTERS: filter_marson2025.py DELETES its output path before writing
# (line ~460). OUT_TAG defaults to _kd<KD_GATE>, so the 75% files (<cond>_selected_perts.h5ad)
# that back all trained models are never touched. Do not set OUT_TAG="" here.
#
# I/O-bound, not compute-bound: the slab reader streams X in row blocks and never
# materialises the full matrix, so more cores will not make it faster.
set -e
COND="${1:?usage: KD_GATE=50 sbatch submit_filter_kd.sh <rest|stim8hr|stim48hr>}"
case "$COND" in rest|stim8hr|stim48hr) ;; *) echo "bad condition: $COND"; exit 2 ;; esac

KD_GATE="${KD_GATE:-50}"
OUT_TAG="${OUT_TAG:-_kd${KD_GATE%.*}}"
OUT=/athena/cayuga_0014/scratch/nic4030/data/marson2025_data/${COND}_selected_perts${OUT_TAG}.h5ad

# Refuse to clobber. The python script removes OUT_PATH unconditionally, so the guard has
# to live here, before it runs.
if [ -e "$OUT" ]; then
  echo "REFUSING TO OVERWRITE: $OUT already exists. Change KD_GATE or OUT_TAG." >&2
  exit 3
fi

module load anaconda3
# ~/.bashrc line 18 invokes an alias as a command; aliases do not expand in a
# non-interactive shell, so it returns 127 and `set -e` would kill the job.
set +e
source ~/.bashrc
set -e
conda activate /athena/cayuga_0014/scratch/nic4030/envs/scgpt_conda

cd /athena/cayuga_0014/scratch/nic4030/scripts/marson2025_scripts
echo "host      : $(hostname)"
echo "job       : ${SLURM_JOB_ID:-none}"
echo "condition : $COND"
echo "KD_GATE   : $KD_GATE"
echo "OUT_TAG   : $OUT_TAG"
echo "output    : $OUT"
echo "tiers     : N_HIGH=${N_HIGH:-125} N_MED=${N_MED:-100} N_LOW=${N_LOW:-25}"
echo "NTC_CAP   : ${NTC_CAP:-8000} per donor"
echo "MIN_CELLS : ${MIN_CELLS:-500} per perturbation"
echo "FLOOR     : ${MIN_CELLS_FLOOR:-100} HQ cells min per pert (PIE's own min_cells=30)"
echo "DROP_PERTS: ${DROP_PERTS:-ZZEF1}"
echo "REG_GENES : ${REG_GENES:-<default panel>}"
echo "started   : $(date)"
echo "----------------------------------------------------------------------"
CONDITION="$COND" KD_GATE="$KD_GATE" OUT_TAG="$OUT_TAG" \
  N_HIGH="${N_HIGH:-125}" N_MED="${N_MED:-100}" N_LOW="${N_LOW:-25}" \
  NTC_CAP="${NTC_CAP:-8000}" MIN_CELLS="${MIN_CELLS:-500}" \
  MIN_CELLS_FLOOR="${MIN_CELLS_FLOOR:-100}" \
  DROP_PERTS="${DROP_PERTS:-ZZEF1}" \
  REG_GENES="${REG_GENES:-LAG3,PDCD1,CTLA4,HAVCR2,TIGIT,TOX,LAYN,CXCL13}" \
  python -u filter_marson2025.py
echo "----------------------------------------------------------------------"
echo "done: $COND at $(date)"
