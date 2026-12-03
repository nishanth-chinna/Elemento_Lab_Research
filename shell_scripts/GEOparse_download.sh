#!/bin/bash
#SBATCH --job-name=GEOparse_download
#SBATCH -p scu-cpu
#SBATCH --time=01:00:00
#SBATCH --mem=16G
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/setup/geoparse_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/setup/geoparse_%x_%j.err
#SBATCH -J geoparse

module load anaconda3
source ~/.bashrc
conda activate /athena/cayuga_0014/scratch/nic4030/envs/pertpy_env
cd /athena/cayuga_0014/scratch/nic4030/scripts/other_scripts
python3 GEOparse_download.py
