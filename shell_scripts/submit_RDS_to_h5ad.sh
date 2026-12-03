#!/bin/bash
#SBATCH --job-name=R_job_name      # Name of the job
#SBATCH --output=result.out        # Standard output file
#SBATCH --error=result.err         # Standard error file
#SBATCH --mem=4G                   # Memory request (e.g., 4GB)
#SBATCH --time=01:00:00            # Time limit (HH:MM:SS)
#SBATCH --ntasks=1                 # Number of tasks
#SBATCH -J rds2h5ad
#SBATCH -o /athena/cayuga_0014/scratch/nic4030/logs/setup/rds2h5ad_%x_%j.out
#SBATCH -e /athena/cayuga_0014/scratch/nic4030/logs/setup/rds2h5ad_%x_%j.err

# Load the R module (check available versions with 'module avail R')
module avail R
module load R/4.3.0

# Run the R script
Rscript RDS_to_h5ad.R
