#!/bin/bash
#SBATCH -J ot_ctrl_luad
#SBATCH -p scu-cpu
#SBATCH -t 24:00:00
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/eval/ot_ctrl_luad_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/eval/ot_ctrl_luad_%x_%j.err
#
# Optimal-transport domain adaptation, Marson2025 control cells <-> CD4 LUAD.
# CPU only: POT and sklearn do all the work here, no model and no GPU.
#
# Runs in pertpy_env, NOT scgpt_conda -- POT ("import ot") is only installed there.
#
# Usage:
#   sbatch submit_ot.sh [args passed straight to ot_ctrl_to_luad.py]
#
# Defaults to --condition all, which pools the controls of rest/stim8hr/stim48hr into ONE
# source and fits a single map. Three separate fits are each free to park their cloud
# wherever LUAD density is highest, which can erase the differences between conditions;
# one function applied to three inputs cannot relocate them independently. That run also
# emits the condition-collapse diagnostic (pairwise AUC before vs after transport).
#
#   sbatch submit_ot.sh                                   # pooled fit, diagnostics only
#   sbatch -J ot-rest submit_ot.sh --condition rest       # one condition on its own
#   sbatch submit_ot.sh --condition all --transport-perturbed
#   sbatch submit_ot.sh --direction luad_to_ctrl
#
# -J is set per submission so squeue stays readable; SBATCH directives cannot see the
# script's own arguments, so the name has to come from the sbatch command line.
#
# Measured on job 3347998: peak RSS 16 GB, so 64G is ample. Runtime is dominated by the
# Sinkhorn solve, NOT loading: at --n-source/--n-target 6000 a log-domain batch runs the
# full 2000 iterations and takes ~42 min, so 30 batches overran a 12h wall at batch 16.
# Cost falls as n^2, so 2000-cell batches are ~9x cheaper; prefer more, smaller batches.
#
# Memory: the loader reads one ~3.5 GB condition file at a time and drops it before the
# next, so peak is roughly one condition + the 4 GB LUAD object + the dense HVG matrix.
# That is the 16 GB measured; 64G leaves headroom for --transport-perturbed.

set -euo pipefail

ROOT=/athena/cayuga_0014/scratch/nic4030
WORKDIR="$ROOT/scripts/ot_scripts"
ENV_PATH="$ROOT/envs/pertpy_env"

# Default to the pooled fit; anything on the command line replaces it entirely.
ARGS=("$@")
if [ ${#ARGS[@]} -eq 0 ]; then
  ARGS=(--condition all --solver unbalanced)
fi

echo "=================================================="
echo " script     : ot_ctrl_to_luad.py"
echo " args       : ${ARGS[*]}"
echo " env        : $ENV_PATH"
echo " node       : $(hostname)"
echo " started    : $(date)"
echo "=================================================="

module load anaconda3
# ~/.bashrc line 18 invokes an alias as a command. Aliases are not expanded in a
# non-interactive shell, so it returns 127 -- harmless on its own, but `set -e` promotes it
# to a fatal error and the job dies before doing any work. Suspend errexit across the
# source only; it is needed just to put conda on PATH.
set +e
source ~/.bashrc
set -e
conda activate "$ENV_PATH"
echo "Activated $(python3 -c 'import sys; print(sys.prefix)')"
python3 -c "import ot, anndata, scanpy, sklearn; print('POT', ot.__version__)"

# Keep BLAS threads in step with the cores actually requested; numpy otherwise grabs every
# core on the node and slows down under contention.
export OMP_NUM_THREADS=${SLURM_CPUS_PER_TASK:-4}
export OPENBLAS_NUM_THREADS=$OMP_NUM_THREADS
export MKL_NUM_THREADS=$OMP_NUM_THREADS

cd "$WORKDIR"
python3 ot_ctrl_to_luad.py "${ARGS[@]}"

echo "Finished at $(date)"
