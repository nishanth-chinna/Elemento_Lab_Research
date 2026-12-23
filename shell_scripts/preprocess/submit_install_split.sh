#!/bin/bash
#SBATCH -J splitv2
#SBATCH -p scu-cpu
#SBATCH -t 02:00:00
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -o ${PROJECT_ROOT}/logs/preprocess/splitv2_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/preprocess/splitv2_%x_%j.err
#
# Regenerate the stratified split from the AUTHORITATIVE preprocessed data and install it
# into the GEARS splits/ folder, replacing the random placeholder that prepare_split drew
# during preprocessing.
#
#   DATA_TAG=v2 sbatch submit_install_split.sh <rest|stim8hr|stim48hr>
#
# The filename must be built from the GEARS dataset_name (cd4_perturb_<cond>_v2), NOT the
# condition -- pertdata.py:121 does dataset_name + '_' + split + '_' + seed + '_' +
# train_gene_set_size + '.pkl'. Getting that wrong writes a file GEARS never looks for, and
# it silently falls back to its own random split.
set -e
COND="${1:?usage: DATA_TAG=v2 sbatch submit_install_split.sh <rest|stim8hr|stim48hr>}"
: "${DATA_TAG:?DATA_TAG is required}"
module load anaconda3
set +e
source ~/.bashrc
set -e
conda activate ${PROJECT_ROOT}/envs/pertpy_env

DS="cd4_perturb_${COND}_${DATA_TAG}"
G="${PROJECT_ROOT}/data/cd4_perturb_data/${DS}"
cd ${PROJECT_ROOT}/scripts/cd4_perturb_scripts/data_prep
echo "dataset : $DS"
echo "gears   : $G"
# drop the placeholder GEARS drew, then write ours under the name GEARS will look for
rm -f "$G/splits/${DS}_simulation_1_0.75.pkl" "$G/splits/${DS}_simulation_1_0.75_subgroup.pkl"
python make_split_stratified.py --adata "$G/perturb_processed.h5ad" --condition "$COND" \
       --dataset-name "$DS" --out-dir "$G/splits"
echo "--- splits/ now contains ---"; ls -la "$G/splits/"
# verify a fresh PertData load actually picks it up
conda activate ${PROJECT_ROOT}/envs/scgpt_conda
python - <<PY
import warnings; warnings.filterwarnings("ignore")
from gears import PertData
p=PertData("${PROJECT_ROOT}/data/cd4_perturb_data")
p.load(data_path="$G"); p.prepare_split(split="simulation", seed=1)
s=p.set2conditions
print(f"VERIFY loaded split: train {len(s['train'])} val {len(s['val'])} test {len(s['test'])}")
arms=sorted(k for k,v in p.subgroup["test_subgroup"].items() if v and k.startswith("arm_"))
print(f"VERIFY per-arm subgroups: {arms}")
assert len(arms)>=4, "per-arm subgroups missing -- the placeholder is still in use"
print("VERIFY OK")
PY
echo "done: $COND"
