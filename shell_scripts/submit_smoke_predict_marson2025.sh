#!/bin/bash
#SBATCH -J marson_predict_smoke
#SBATCH -p scu-gpu
#SBATCH -t 01:30:00
#SBATCH --gres=gpu:1
#SBATCH --mem-per-gpu=80GB
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/eval/marson_predict_smoke_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/eval/marson_predict_smoke_%x_%j.err

# Smoke run of perturbation_predict_marson2025.py.
# Requires SMOKE_TEST = True in the script, which caps the perturbation list and
# redirects output to results/..._SMOKETEST so real results are untouched.

echo "Starting smoke predict job."

cd /athena/cayuga_0014/scratch/nic4030/scripts/marson2025_scripts/perturbation_predict

module load anaconda3
source ~/.bashrc
conda activate /athena/cayuga_0014/scratch/nic4030/envs/scgpt_conda

echo "Environment ready. Running..."

python3 perturbation_predict_marson2025.py

echo "Smoke predict job finished with exit code $?"
