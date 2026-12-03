#!/bin/bash
#SBATCH -J prepv2
#SBATCH -p scu-cpu
#SBATCH -t 24:00:00
#SBATCH -c 8
#SBATCH --mem=400G
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/preprocess/prepv2_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/preprocess/prepv2_%x_%j.err
#
# Preprocess a v2 filtered dataset into a GEARS dataset, WITHOUT touching v1.
#
#   DATA_TAG=v2 sbatch submit_preprocess_v2.sh <rest|stim8hr|stim48hr>
#
# Reads  data/marson2025_data/<cond>_selected_perts_v2.h5ad
# Writes data/marson2025_data/marson2025_<cond>_v2/           (GEARS dataset)
#        data/marson2025_data/marson2025_<cond>_v2_preprocessed.h5ad
#
# v1 paths (<cond>_selected_perts.h5ad, marson2025_<cond>/) are untouched: they are only
# reached when DATA_TAG is empty, and the script refuses to overwrite an existing v2 GEARS
# dir unless OVERWRITE=1.
#
# CPU only: scanpy HVG + GEARS cell-graph construction. No GPU is used, so this does not
# consume one of the 4 GPU slots.
#
# AFTER this finishes, the split must be regenerated from the authoritative preprocessed
# data and installed, because filter_genes(min_cells=3) decides which perturbations survive:
#   cd scripts/marson2025_scripts
#   python make_split_v2.py \
#       --adata ../../data/marson2025_data/marson2025_<cond>_v2/perturb_processed.h5ad \
#       --condition <cond> \
#       --out-dir ../../data/marson2025_data/marson2025_<cond>_v2/splits
# Downstream finetune/predict call prepare_split again and load whatever pickle is there.
set -e
COND="${1:?usage: DATA_TAG=v2 sbatch submit_preprocess_v2.sh <rest|stim8hr|stim48hr>}"
case "$COND" in rest|stim8hr|stim48hr) ;; *) echo "bad condition: $COND"; exit 2 ;; esac
: "${DATA_TAG:?refusing to run with an empty DATA_TAG -- that targets the v1 GEARS dir}"

module load anaconda3
set +e
source ~/.bashrc
set -e
conda activate /athena/cayuga_0014/scratch/nic4030/envs/scgpt_conda

cd /athena/cayuga_0014/scratch/nic4030/scripts/marson2025_scripts
echo "host      : $(hostname)"
echo "condition : $COND"
echo "DATA_TAG  : $DATA_TAG"
echo "input     : ../../data/marson2025_data/${COND}_selected_perts_${DATA_TAG}.h5ad"
echo "output    : ../../data/marson2025_data/marson2025_${COND}_${DATA_TAG}/"
python preprocess_marson2025.py --condition "$COND"
echo "done: $COND"
