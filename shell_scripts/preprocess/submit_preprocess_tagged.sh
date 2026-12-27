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
# v1 paths are untouched -- reached only when DATA_TAG is empty -- and an existing tagged
# GEARS dir is never overwritten unless OVERWRITE=1.
#
# CPU only (scanpy HVG + GEARS cell graphs), so it does not consume a GPU slot.
#
# AFTER this, regenerate the split: filter_genes(min_cells=3) decides which perturbations
# survive, so only perturb_processed.h5ad is authoritative. finetune/predict then load
# whatever pickle is on disk.
#   python make_split_stratified.py --condition <cond> \
#       --adata .../cd4_perturb_<cond>_v2/perturb_processed.h5ad \
#       --out-dir .../cd4_perturb_<cond>_v2/splits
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
