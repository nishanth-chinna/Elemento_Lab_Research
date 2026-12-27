#!/bin/bash
#SBATCH -J aucellpred
#SBATCH -p scu-gpu
#SBATCH -t 08:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=80GB
#SBATCH -o ${PROJECT_ROOT}/logs/eval/aucellpred_%x_%j.out
#SBATCH -e ${PROJECT_ROOT}/logs/eval/aucellpred_%x_%j.err
#
# AUCell scoring of scGPT perturbation predictions on the CD4 SCREEN ctrl pool.
#
# CD4 screen, NOT LUAD: scGPT emits the training profile for LUAD cells (99.7% of a LUAD
# delta is one shared constant), so LUAD AUCell would score one profile hundreds of times.
#
# AUCell is per cell and independent of the other perturbations in the run, unlike z / d.
#
# Writes ONE CSV to <run dir>/cd4_perturb_ctrl/aucell/, overwriting nothing.
#
# MAX_PERTS=<n> caps the loop for a smoke test.
# NOT `set -e`: ~/.bashrc calls an alias that returns 127 on the compute nodes, which would
# abort the job before python starts. The other predict submit scripts omit -e too.
set -uo pipefail
ROOT=${PROJECT_ROOT}
CONDITION=${CONDITION:-stim8hr}
LR=${LR:-5e-6}
mkdir -p "$ROOT/logs"
cd "$ROOT/scripts/scgpt_scripts/predict"

module load anaconda3
source ~/.bashrc || true          # see above: this returns non-zero on the nodes
conda activate "$ROOT/envs/scgpt_conda"

echo "host      : $(hostname)"
echo "job       : ${SLURM_JOB_ID:-none}"
echo "condition : $CONDITION   lr: $LR   MAX_PERTS: ${MAX_PERTS:-all}"
echo "started   : $(date)"
echo "-----------------------------------------------------------------------"
python3 -u aucell_predict_cd4_perturb.py --condition "$CONDITION" --lr "$LR"
echo "-----------------------------------------------------------------------"
echo "finished  : $(date)"
