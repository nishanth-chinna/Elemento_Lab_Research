#!/bin/bash
#SBATCH -J tp
#SBATCH -p scu-cpu
#SBATCH -t 8:00:00
#SBATCH -c 4
#SBATCH --mem=64G
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/eval/tp_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/eval/tp_%x_%j.err
#
# Transport one run's MARSON-SPACE predictions into LUAD space and rank them.
# This is the prediction-transport workflow: the model is applied where it is
# in-distribution (Marson control cells) and OT carries the predicted profiles across the
# domain gap, instead of applying the model directly to LUAD cells.
#
#   sbatch submit_transport_preds.sh <run_dir> <condition> <out_dir>
set -euo pipefail
RUN=$1; COND=$2; OUT=$3
module load anaconda3
set +e; source ~/.bashrc; set -e
conda activate /athena/cayuga_0014/scratch/nic4030/envs/pertpy_env
cd /athena/cayuga_0014/scratch/nic4030/scripts/ot_scripts
echo "run=$RUN cond=$COND out=$OUT  started $(date)"
python3 transport_predictions.py --run "$RUN" --condition "$COND" --out-dir "$OUT"
echo "finished $(date)"
