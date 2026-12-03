#!/bin/bash
#SBATCH -J exhfrac
#SBATCH -p scu-cpu
#SBATCH -t 12:00:00
#SBATCH -c 4
#SBATCH --mem=96G
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/eval/exhfrac_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/eval/exhfrac_%x_%j.err
#
# For every perturbation in the 12 assigned_guide files, the fraction of its cells that are
# exhaustion-high (>= MIN_K of PDCD1/TIGIT/CTLA4/HAVCR2/ENTPD1/TOX detected), tested against
# the non-targeting baseline in the same donor x condition.
#
# This is the population form of "did perturbing this gene change exhaustion". A cell in a
# pooled screen is measured once -- control OR perturbed, never both -- so per-cell
# before/after does not exist; comparing fractions between populations does.
#
# ~1h wall on the previous identical-shaped scan (12 files, ~5 min each, disk-bound).
# 12h limit is slack. READ-ONLY: writes two CSVs under results/, touches nothing else.
set -euo pipefail

ROOT=/athena/cayuga_0014/scratch/nic4030
PY=$ROOT/envs/pertpy_env/bin/python
SCRIPT=$ROOT/scripts/marson2025_scripts/exhaustion_fraction_by_perturbation.py

MIN_K=${MIN_K:-4}
MIN_CELLS=${MIN_CELLS:-50}
OUT=${OUT:-$ROOT/results/exh_fraction_k${MIN_K}.csv}
mkdir -p "$(dirname "$OUT")" "$ROOT/logs"

echo "host     : $(hostname)"
echo "job      : ${SLURM_JOB_ID:-none}"
echo "started  : $(date)"
echo "min-k    : $MIN_K   min-cells: $MIN_CELLS"
echo "out      : $OUT"
echo "pooled   : ${OUT%.csv}_pooled.csv"
echo "----------------------------------------------------------------------"

srun "$PY" -u "$SCRIPT" --min-k "$MIN_K" --min-cells "$MIN_CELLS" --out "$OUT"

echo "----------------------------------------------------------------------"
echo "finished : $(date)"
