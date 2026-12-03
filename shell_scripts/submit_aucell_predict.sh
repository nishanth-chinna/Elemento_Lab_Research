#!/bin/bash
#SBATCH -J aucellpred
#SBATCH -p scu-gpu
#SBATCH -t 08:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=80GB
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/eval/aucellpred_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/eval/aucellpred_%x_%j.err
#
# AUCell scoring of scGPT perturbation predictions on the MARSON ctrl pool.
#
# Marson, NOT LUAD: scGPT ignores the LUAD basal cells and emits the training profile
# (99.7% of a LUAD delta is a constant shared across perturbations), so AUCell over LUAD
# predictions would score essentially one profile several hundred times.
#
# Replaces z-scoring / Cohen's d with AUCell, which is computed per cell and independently
# of every other perturbation, so nothing is divided by a spread that can collapse and no
# score depends on which other perturbations were in the run.
#
# Writes ONE CSV to <run dir>/marson2025_ctrl/aucell/. It ADDS a directory to an existing
# results dir and overwrites nothing the original predict script produced.
#
# MAX_PERTS=<n> caps the loop for a smoke test.
# NOT `set -e`: ~/.bashrc line 18 calls `elementolab`, which does not exist on the compute
# nodes and returns 127. With -e that aborts the job two seconds in, before python starts.
# The existing predict submit scripts do not use -e for the same reason.
set -uo pipefail
ROOT=/athena/cayuga_0014/scratch/nic4030
CONDITION=${CONDITION:-stim8hr}
LR=${LR:-5e-6}
mkdir -p "$ROOT/logs"
cd "$ROOT/scripts/marson2025_scripts/perturbation_predict"

module load anaconda3
source ~/.bashrc || true          # see above: this returns non-zero on the nodes
conda activate "$ROOT/envs/scgpt_conda"

echo "host      : $(hostname)"
echo "job       : ${SLURM_JOB_ID:-none}"
echo "condition : $CONDITION   lr: $LR   MAX_PERTS: ${MAX_PERTS:-all}"
echo "started   : $(date)"
echo "-----------------------------------------------------------------------"
python3 -u aucell_predict_marson2025.py --condition "$CONDITION" --lr "$LR"
echo "-----------------------------------------------------------------------"
echo "finished  : $(date)"
