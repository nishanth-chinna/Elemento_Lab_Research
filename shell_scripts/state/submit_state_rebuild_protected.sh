#!/bin/bash
#SBATCH -J staterebuild
#SBATCH -p scu-cpu
#SBATCH -t 12:00:00
#SBATCH -c 16
#SBATCH --mem=700G
#SBATCH -o ${PROJECT_ROOT}/logs/pipeline/staterebuild_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/pipeline/staterebuild_%x_%j.err
#
# Rebuild the STATE gene space as HVG + perturbed + (PUB39 + REG8 + the three 25-gene LUAD
# panels). The old axis was HVG + perturbed + PUB39 only, which left STATE unable to score
# TOX2/ICA1/NMB/CHN1/PHACTR2 -- genes scGPT and PIE both have. Writes a NEW dataset dir;
# data/state_data/cd4_perturb_shared is left untouched.
set -euo pipefail
ROOT=${PROJECT_ROOT}
PY=$ROOT/envs/state_conda/bin/python
B=$ROOT/scripts/state_scripts/data_prep/build_state_wide.py
PROT=$ROOT/data/panels/state_protected_union.txt
GL=$ROOT/data/state_data/cd4_perturb_prot_gene_list.txt
OUT=$ROOT/data/state_data

STAGE=${1:?stage: genes | build}
if [ "$STAGE" = genes ]; then
  "$PY" "$B" --stage genes --protect-file "$PROT" --gene-list "$GL" --out-root "$OUT"
else
  COND=${2:?condition required}
  # --tag prot => data/state_data/cd4_perturb_wide_prot_<cond>/ ; NO --overwrite, so an
  # existing dataset can never be clobbered.
  "$PY" "$B" --stage build --condition "$COND" --gene-list "$GL" --out-root "$OUT" --tag prot
fi
echo "done $(date)"
