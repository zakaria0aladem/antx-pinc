#!/bin/bash
#SBATCH --job-name=dec2026m
#SBATCH --account=acc-bemran
#SBATCH --partition=gpu
#SBATCH --qos=gpu-medium-bemran-001
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=12:00:00
#SBATCH --array=0-13
#SBATCH --output=logs/mass_%A_%a.log
# 14 tasks x 4 CPU cores (the QOS allows 15 jobs, one is the launcher), the mass-only run (results_mass/).
# Finished jobs are skipped, so the same command can be sent again if the 12 h limit cuts a task.
module load python/3.11
cd "$SLURM_SUBMIT_DIR"
export NCORES=$SLURM_CPUS_PER_TASK
python dec2026_mass.py full $SLURM_ARRAY_TASK_ID 14
