#!/bin/bash
#SBATCH -J fewshottoml
#SBATCH -p scu-cpu
#SBATCH -t 2:00:00
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -o ${PROJECT_ROOT}/logs/pipeline/fewshottoml_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/pipeline/fewshottoml_%j.err
#
# Alternative to the plain TOML stage: holds a DIFFERENT perturbation set out of each
# context. This is what produced cd4_perturb_wide_fs701515.toml, the split PIE and STATE
# share -- so changing FRAC or SEED here breaks that comparability.
set -euo pipefail
ROOT=${PROJECT_ROOT}
echo "host : $(hostname)   job: ${SLURM_JOB_ID:-none}"
"$ROOT/envs/scgpt_conda/bin/python" "$ROOT/scripts/state_scripts/data_prep/make_fewshot_toml.py" \
  ${FRAC:+--frac "$FRAC"} ${SEED:+--seed "$SEED"} ${DS_NAME:+--ds-name "$DS_NAME"}
echo "done $(date)"
