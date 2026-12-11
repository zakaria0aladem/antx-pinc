#!/bin/bash
#SBATCH --job-name=ideas2
#SBATCH --account=acc-bemran
#SBATCH --partition=gpu
#SBATCH --qos=gpu-medium-bemran-001
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=08:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/ideas2_%A_%a.log
# 15 tasks x 4 CPU cores; each runs 1/15 of the jobs, 4 at a time (the GPU is not used)
# Part = all (default), A (ideas 1, 2, 3, 5, 6, 6b), B (idea 4, delay x lag grid) or L (6b loss ladder only): sbatch --qos=gpu-medium-bemran-001 run_ideas2.sh A
PART=${1:-all}
module load python/3.11
cd "$SLURM_SUBMIT_DIR"
python ideas2_hpc.py $PART $SLURM_ARRAY_TASK_ID 15
