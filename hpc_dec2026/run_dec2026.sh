#!/bin/bash
#SBATCH --job-name=dec2026
#SBATCH --account=acc-bemran
#SBATCH --partition=gpu
#SBATCH --qos=gpu-medium-bemran-001
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=12:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/dec2026_%A_%a.log
# 15 tasks x 4 CPU cores; each runs 1/15 of the jobs, 4 at a time (the GPU is not used)
# Part = full (default: the whole study, 4630 jobs, ~420 core-hours) or seeds20 (matrix only). Resubmitting skips finished jobs.
PART=${1:-full}
module load python/3.11
cd "$SLURM_SUBMIT_DIR"
export NCORES=$SLURM_CPUS_PER_TASK
python dec2026_study.py $PART $SLURM_ARRAY_TASK_ID 15
