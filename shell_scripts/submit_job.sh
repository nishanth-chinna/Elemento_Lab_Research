#!/bin/bash
#SBATCH -J scgptjob
#SBATCH -p scu-gpu
#SBATCH -t 18:00:00
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=80GB
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/train/scgptjob_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/train/scgptjob_%x_%j.err

echo "Starting my SLURM job."

cd /athena/cayuga_0014/scratch/nic4030

echo "Located correct directory"

# Load necessary modules (e.g., CUDA, specific Python environments)
module load anaconda3 # Example: Load anaconda

echo "Loaded anaconda"

source ~/.bashrc

echo "Loaded bash"

# Activate your environment if needed
conda activate /athena/cayuga_0014/scratch/nic4030/scgpt_conda

echo "Activated conda environment"

# Run the python script
#rm -rf GSE119450_perturbation_results
python3 perturbation_data_combo.py
