#!/bin/bash
#SBATCH -J preprocess
#SBATCH -p scu-cpu
#SBATCH -t 24:00:00
#SBATCH --mem-per-cpu=80GB
#SBATCH -o ${PROJECT_ROOT}/logs/preprocess/preprocess_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/preprocess/preprocess_%x_%j.err
#
# Preprocessing only, on scu-cpu: no stage here touches a GPU. The finetune and predict
# stages have their own GPU submit scripts.
#
# Usage:
#   sbatch submit_preprocess.sh <dataset> [condition]
#
#     dataset    cd4_perturb | GSE119450
#     condition  cd4_perturb : rest | stim8hr | stim48hr   (required)
#                GSE119450  : full | stim | nostim        (optional; omit to do all three
#                             in one pass, which reads the raw matrix once instead of 3x)
#
#   sbatch -J pre-rest   submit_preprocess.sh cd4_perturb rest
#   sbatch -J pre-cd8    submit_preprocess.sh GSE119450
#   sbatch -J pre-nostim submit_preprocess.sh GSE119450 nostim
#

set -euo pipefail

DATASET=${1:?dataset required: cd4_perturb | GSE119450}
CONDITION=${2:-}

BASE=${PROJECT_ROOT}/scripts

case "$DATASET" in
  cd4_perturb)
    # cd4_perturb preprocesses one condition per run, so this is not optional here.
    : "${CONDITION:?condition required for cd4_perturb: rest | stim8hr | stim48hr}"
    case "$CONDITION" in
      rest|stim8hr|stim48hr) ;;
      *) echo "ERROR: unknown cd4_perturb condition '$CONDITION'" >&2; exit 2 ;;
    esac
    WORKDIR="$BASE/cd4_perturb_scripts/data_prep"
    SCRIPT=preprocess_cd4_perturb.py
    ;;
  *)
    echo "ERROR: unknown dataset '$DATASET' (expected cd4_perturb)" >&2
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
# ~/.bashrc invokes an alias, which returns 127 in a non-interactive shell and `set -e`
# then makes fatal. Suspend errexit across the source only; it just puts conda on PATH.
set +e
source ~/.bashrc
set -e
conda activate ${PROJECT_ROOT}/envs/scgpt_conda
echo "Activated conda environment"

# cd4_perturb resolves data paths from the working directory; GSE119450 from __file__.
cd "$WORKDIR"

if [ -n "$CONDITION" ]; then
  python3 "$SCRIPT" --condition "$CONDITION"
else
  python3 "$SCRIPT"
fi

echo "Finished at $(date)"
