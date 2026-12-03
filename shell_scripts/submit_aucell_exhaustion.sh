#!/bin/bash
#SBATCH -J aucell
#SBATCH -p scu-cpu
#SBATCH -t 8:00:00
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH -a 0-7
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/aucell/aucell_%x_%A_%a.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/aucell/aucell_%x_%A_%a.err
#
# AUCell exhaustion scores for every cell in the 12 assigned_guide files.
#
# Replaces the binary k>=4 detection filter, which threw away most of the signal: a
# perturbation with 145 cells gave ~10 threshold-crossing events, where AUCell gives 145
# continuous per-cell values. Four signatures are scored in the same pass (core4, core6,
# full8, activation), so the activation covariate comes free -- no second read.
#
# ONE ARRAY TASK PER FILE. The scan is disk-bound (~1.9 GB of X/indices + X/data per 20k
# cells, uncompressed int64 indices), so running the 12 files in parallel turns ~8h serial
# into ~45 min wall. Each task writes its own CSV; merge_aucell below concatenates them.
#
# READ-ONLY on all inputs: opens the h5ad files with h5py mode "r" and writes only new
# CSVs under results/aucell/. Touches no existing h5ad, no scGPT-preprocessed file, and
# no file any other job is using.
set -euo pipefail

ROOT=/athena/cayuga_0014/scratch/nic4030
PY=$ROOT/envs/pertpy_env/bin/python
SCRIPT=$ROOT/scripts/marson2025_scripts/aucell_exhaustion.py

# Rest is excluded: >90% of its control cells score exactly 0 on the exhaustion panels.
FILES=(${FILELIST:-D1_Stim8hr D1_Stim48hr D2_Stim8hr D2_Stim48hr
       D3_Stim8hr D3_Stim48hr D4_Stim8hr D4_Stim48hr})
F=${FILES[${SLURM_ARRAY_TASK_ID:-0}]}

OUTDIR=${OUTDIR:-$ROOT/results/aucell/scored_loo}
MIN_CELLS=${MIN_CELLS:-50}
MAX_RANK_FRAC=${MAX_RANK_FRAC:-0.05}
mkdir -p "$OUTDIR" "$ROOT/logs"

OUT=$OUTDIR/aucell_${F}.csv
CELLS=$OUTDIR/aucell_cells_${F}.csv.gz

echo "host     : $(hostname)"
echo "job      : ${SLURM_ARRAY_JOB_ID:-none} task ${SLURM_ARRAY_TASK_ID:-0}"
echo "file     : $F"
echo "started  : $(date)"
echo "out      : $OUT"
echo "per-cell : $CELLS"
echo "----------------------------------------------------------------------"

ONLY_ARG=""
[ -n "${ONLY:-}" ] && ONLY_ARG="--only $ONLY"
srun "$PY" -u "$SCRIPT" --file "$F" --min-cells "$MIN_CELLS" \
     --max-rank-frac "$MAX_RANK_FRAC" $ONLY_ARG --out "$OUT" --cells-out "$CELLS"

echo "----------------------------------------------------------------------"
echo "finished : $(date)"
