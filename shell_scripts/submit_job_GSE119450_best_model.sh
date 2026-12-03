#!/bin/bash
#SBATCH -J cd8best
#SBATCH -p scu-gpu
#SBATCH -t 24:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=60GB
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/train/cd8best_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/train/cd8best_%x_%j.err

echo "Starting my SLURM job."

#cd /athena/cayuga_0014/scratch/nic4030/scripts/GSE119450_scripts/best_model
#cd /athena/cayuga_0014/scratch/nic4030/scripts/GSE119450_scripts/best_model_2
#cd /athena/cayuga_0014/scratch/nic4030/scripts/GSE119450_scripts/best_model_3
cd /athena/cayuga_0014/scratch/nic4030/scripts/GSE119450_scripts/best_model_4

echo "Located correct directory"

# Load necessary modules (e.g., CUDA, specific Python environments)
module load anaconda3 # Example: Load anaconda

echo "Loaded anaconda"

source ~/.bashrc

echo "Loaded bash"

# Activate your environment if needed
conda activate /athena/cayuga_0014/scratch/nic4030/envs/scgpt_conda

echo "Activated conda environment"

set -e  # Exit immediately if a command exits with a non-zero status

# Run the python script
python3 preprocess_GSE119450.py
python3 perturbation_finetune_GSE119450.py
python3 perturbation_predict_GSE119450.py
