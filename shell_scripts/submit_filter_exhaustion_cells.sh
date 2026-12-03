#!/bin/bash
#SBATCH -J exhfilt
#SBATCH -p scu-cpu
#SBATCH -t 24:00:00
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/filter/exhfilt_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/filter/exhfilt_%x_%j.err
#
# Scan all 12 D*_<cond>.assigned_guide.h5ad files and count cells detecting >=MIN_K of the
# exhaustion panel (PDCD1, TIGIT, CTLA4, HAVCR2, ENTPD1, TOX), plus how many detect all 6.
#
# DISK-BOUND, NOT CPU-BOUND. Each file holds ~12.8 billion nonzeros, so its CSR index array
# alone is ~103 GB; the 12 files mean reading on the order of a terabyte. Hence 4 cores and
# a 24h wall limit -- more cores will not make it faster. Memory stays well under 64G
# because X is streamed in row blocks and never materialised.
#
# READ-ONLY by default. Writing filtered h5ads happens only if OUTDIR is set below, and the
# script writes one file per input under that directory; it never touches the inputs or any
# existing preprocessed file.
#
# The summary CSV is rewritten after EACH file, so a timeout or preemption still leaves the
# completed files' counts on disk.
set -euo pipefail

ROOT=/athena/cayuga_0014/scratch/nic4030
PY=$ROOT/envs/pertpy_env/bin/python
SCRIPT=$ROOT/scripts/marson2025_scripts/filter_exhaustion_cells.py

MIN_K=${MIN_K:-4}
SUMMARY=${SUMMARY:-$ROOT/results/exh_filter_summary_k${MIN_K}.csv}
OUTDIR=${OUTDIR:-}            # set to a path to also WRITE the filtered cells

mkdir -p "$(dirname "$SUMMARY")" "$ROOT/logs"

echo "host      : $(hostname)"
echo "job       : ${SLURM_JOB_ID:-none}"
echo "started   : $(date)"
echo "min-k     : $MIN_K"
echo "summary   : $SUMMARY"
echo "outdir    : ${OUTDIR:-<report only, nothing written>}"
echo "----------------------------------------------------------------------"

ARGS=(--min-k "$MIN_K" --summary-csv "$SUMMARY")
if [[ -n "$OUTDIR" ]]; then
  ARGS+=(--outdir "$OUTDIR")
else
  ARGS+=(--report)
fi

# -u so each per-file line reaches the .out immediately and `tail -f` is live
srun "$PY" -u "$SCRIPT" "${ARGS[@]}"

echo "----------------------------------------------------------------------"
echo "finished  : $(date)"
