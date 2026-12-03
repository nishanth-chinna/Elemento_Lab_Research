#!/bin/bash
#SBATCH --job-name=scgpt_sweep
#SBATCH --array=0-23              # matches n_configs=24 in the script
#SBATCH --gres=gpu:1
#SBATCH --cpus-per-task=32
#SBATCH --mem=60G
#SBATCH --time=08:00:00           # 8h per config — adjust if needed
#SBATCH --output=logs/sweep_%A_%a.out
#SBATCH --error=logs/sweep_%A_%a.err
#SBATCH --mail-type=END,FAIL      # email on completion or failure
#SBATCH -J sweep
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/train/sweep_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/train/sweep_%x_%j.err

# ── Environment ──────────────────────────────────────────────────────────────
source /opt/ohpc/pub/software/anaconda3/2023.09-0/bin/activate
conda activate /athena/cayuga_0014/scratch/nic4030/scgpt_conda

mkdir -p logs

echo "=============================="
echo "Job ID:        $SLURM_JOB_ID"
echo "Array task:    $SLURM_ARRAY_TASK_ID"
echo "Node:          $SLURMD_NODENAME"
echo "GPU:           $CUDA_VISIBLE_DEVICES"
echo "Start time:    $(date)"
echo "=============================="

python perturbation_finetune_sweep.py \
    --config_idx $SLURM_ARRAY_TASK_ID \
    --n_configs 24 \
    --seed 42

echo "=============================="
echo "End time: $(date)"
echo "Exit code: $?"
echo "=============================="