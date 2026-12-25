#!/bin/bash
#SBATCH -J filterv2
#SBATCH -p scu-cpu
#SBATCH -t 48:00:00
#SBATCH -c 8
#SBATCH --mem=320G
#SBATCH -o ${PROJECT_ROOT}/logs/filter/filterv2_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/filter/filterv2_%x_%j.err
#
# Re-filter one CD4 screen condition. The curated priority arm is OFF by default, so the
# draw is an unbiased stratified subsample of the same gated pool PIE and STATE use in full.
#
#   sbatch submit_filter_arms.sh <rest|stim8hr|stim48hr>
#
# Writes data/cd4_perturb_data/<condition>_selected_perts_${OUT_TAG:-v2}.h5ad.
# The v1 outputs (<condition>_selected_perts.h5ad) are NOT touched, so the existing
# datasets and every trained model stay valid and comparable.
#
# Env overrides (all optional):
#   OUT_TAG=v2            output filename suffix
#   N_HIGH/N_MED/N_LOW    background tier sizes (default 125/100/25, same as v1)
#   PRI_GATE_KD=55        knockdown gate for the priority arm
#   PRI_GATE_BASEMEAN=25  expression gate for the priority arm
#   INCLUDE_PRIORITY=1    RE-ENABLE the curated priority arm (off by default)
#   DRY_RUN=1             print the selection and exit before reading any cell file
#
# CPU only: the slab reader never builds a full matrix, but it streams ~600 GB of
# assigned_guide files per condition, so this is I/O-bound rather than compute-bound.
set -e
COND="${1:?usage: sbatch submit_filter_arms.sh <rest|stim8hr|stim48hr>}"
case "$COND" in rest|stim8hr|stim48hr) ;; *) echo "bad condition: $COND"; exit 2 ;; esac

module load anaconda3
# ~/.bashrc line 18 invokes an alias as a command; aliases do not expand in a
# non-interactive shell, so it returns 127 and `set -e` would kill the job.
set +e
source ~/.bashrc
set -e
conda activate ${PROJECT_ROOT}/envs/scgpt_conda

cd ${PROJECT_ROOT}/scripts/cd4_perturb_scripts/data_prep
echo "host      : $(hostname)"
echo "condition : $COND"
echo "out tag   : ${OUT_TAG:-v2}"
echo "tiers     : ${N_HIGH:-125}/${N_MED:-100}/${N_LOW:-25}"
echo "pri gate  : kd>${PRI_GATE_KD:-55} baseMean>${PRI_GATE_BASEMEAN:-25}"
echo "dry run   : ${DRY_RUN:-0}"
python filter_cd4_perturb_arms.py "$COND"
echo "done: $COND"
