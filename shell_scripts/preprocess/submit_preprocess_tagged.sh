#!/bin/bash
#SBATCH -J prepv2
#SBATCH -p scu-cpu
#SBATCH -t 24:00:00
#SBATCH -c 8
#SBATCH --mem=400G
#SBATCH -o ${PROJECT_ROOT}/logs/preprocess/prepv2_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/preprocess/prepv2_%x_%j.err
#
# Preprocess a tagged filtered dataset into a GEARS dataset, without touching the untagged one.
#
#   DATA_TAG=v2 sbatch submit_preprocess_tagged.sh <rest|stim8hr|stim48hr>
#
# Reads  data/cd4_perturb_data/<cond>_selected_perts_v2.h5ad
# Writes data/cd4_perturb_data/cd4_perturb_<cond>_v2/           (GEARS dataset)
#        data/cd4_perturb_data/cd4_perturb_<cond>_v2_preprocessed.h5ad
#
# v1 paths (<cond>_selected_perts.h5ad, cd4_perturb_<cond>/) are untouched: they are only
# reached when DATA_TAG is empty, and the script refuses to overwrite an existing v2 GEARS
# dir unless OVERWRITE=1.
#
# CPU only: scanpy HVG + GEARS cell-graph construction. No GPU is used, so this does not
# consume one of the 4 GPU slots.
#
# AFTER this finishes, the split must be regenerated from the authoritative preprocessed
# data and installed, because filter_genes(min_cells=3) decides which perturbations survive:
#   cd scripts/cd4_perturb_scripts
#   python make_split_stratified.py \
#       --adata ../../data/cd4_perturb_data/cd4_perturb_<cond>_v2/perturb_processed.h5ad \
#       --condition <cond> \
#       --out-dir ../../data/cd4_perturb_data/cd4_perturb_<cond>_v2/splits
# Downstream finetune/predict call prepare_split again and load whatever pickle is there.
set -e
COND="${1:?usage: DATA_TAG=v2 sbatch submit_preprocess_tagged.sh <rest|stim8hr|stim48hr>}"
case "$COND" in rest|stim8hr|stim48hr) ;; *) echo "bad condition: $COND"; exit 2 ;; esac
# Defaults to the current generation. An EMPTY DATA_TAG would target the untagged GEARS
# dir that backs the original runs, so it is never allowed through.
: "${DATA_TAG:?refusing to run with an empty DATA_TAG -- that targets the v1 GEARS dir}"

module load anaconda3
set +e
source ~/.bashrc
set -e
conda activate ${PROJECT_ROOT}/envs/scgpt_conda

cd ${PROJECT_ROOT}/scripts/cd4_perturb_scripts/data_prep
echo "host      : $(hostname)"
echo "condition : $COND"
echo "DATA_TAG  : $DATA_TAG"
echo "input     : ../../data/cd4_perturb_data/${COND}_selected_perts_${DATA_TAG}.h5ad"
echo "output    : ../../data/cd4_perturb_data/cd4_perturb_${COND}_${DATA_TAG}/"
python preprocess_cd4_perturb.py --condition "$COND"
echo "done: $COND"
