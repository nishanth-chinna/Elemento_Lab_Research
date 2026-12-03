#!/bin/bash
#SBATCH -J preprocess
#SBATCH -p scu-cpu
#SBATCH -t 24:00:00
#SBATCH --mem-per-cpu=80GB
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/preprocess/preprocess_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/preprocess/preprocess_%x_%j.err
#
# Preprocessing only. Runs on scu-cpu because no stage here touches a GPU; the finetune and
# predict stages have their own GPU submit scripts (submit_job_marson2025.sh /
# submit_job_GSE119450.sh).
#
# Usage:
#   sbatch submit_preprocess.sh <dataset> [condition]
#
#     dataset    marson2025 | GSE119450
#     condition  marson2025 : rest | stim8hr | stim48hr   (required)
#                GSE119450  : full | stim | nostim        (optional; omit to do all three
#                             in one pass, which reads the raw matrix once instead of 3x)
#
#   sbatch -J pre-rest   submit_preprocess.sh marson2025 rest
#   sbatch -J pre-cd8    submit_preprocess.sh GSE119450
#   sbatch -J pre-nostim submit_preprocess.sh GSE119450 nostim
#
# All three CD4 conditions:
#   for c in rest stim8hr stim48hr; do
#     sbatch -J "pre-$c" submit_preprocess.sh marson2025 $c
#   done
#
# -J is set per submission so squeue is readable; SBATCH directives cannot see the script's
# own arguments, so the name has to come from the sbatch command line.

set -euo pipefail

DATASET=${1:?dataset required: marson2025 | GSE119450}
CONDITION=${2:-}

BASE=/athena/cayuga_0014/scratch/nic4030/scripts

case "$DATASET" in
  marson2025)
    # marson2025 preprocesses one condition per run, so this is not optional here.
    : "${CONDITION:?condition required for marson2025: rest | stim8hr | stim48hr}"
    case "$CONDITION" in
      rest|stim8hr|stim48hr) ;;
      *) echo "ERROR: unknown marson2025 condition '$CONDITION'" >&2; exit 2 ;;
    esac
    WORKDIR="$BASE/marson2025_scripts"
    SCRIPT=preprocess_marson2025.py
    ;;
  GSE119450)
    if [ -n "$CONDITION" ]; then
      case "$CONDITION" in
        full|stim|nostim) ;;
        *) echo "ERROR: unknown GSE119450 condition '$CONDITION'" >&2; exit 2 ;;
      esac
    fi
    WORKDIR="$BASE/GSE119450_scripts"
    SCRIPT=preprocess_GSE119450.py
    ;;
  *)
    echo "ERROR: unknown dataset '$DATASET' (expected marson2025 | GSE119450)" >&2
    exit 2
    ;;
esac

echo "=================================================="
echo " dataset    : $DATASET"
echo " condition  : ${CONDITION:-(all)}"
echo " script     : $SCRIPT"
echo " started    : $(date)"
echo "=================================================="

module load anaconda3
# ~/.bashrc line 18 invokes an alias as a command. Aliases are not expanded in a
# non-interactive shell, so it returns 127. Harmless in itself, and it has always printed
# that warning, but `set -e` promotes it to a fatal error and the job dies before doing any
# work. Suspend errexit across the source only; it is needed just to put conda on PATH.
set +e
source ~/.bashrc
set -e
conda activate /athena/cayuga_0014/scratch/nic4030/envs/scgpt_conda
echo "Activated conda environment"

# marson2025 resolves its data paths relative to the working directory; GSE119450 resolves
# them from __file__ and does not care. cd covers both.
cd "$WORKDIR"

if [ -n "$CONDITION" ]; then
  python3 "$SCRIPT" --condition "$CONDITION"
else
  python3 "$SCRIPT"
fi

echo "Finished at $(date)"
