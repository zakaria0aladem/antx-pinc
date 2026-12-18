#!/bin/bash
#SBATCH --job-name=dec2026x
#SBATCH --account=acc-bemran
#SBATCH --partition=gpu
#SBATCH --qos=gpu-medium-bemran-001
#SBATCH --nodes=1
#SBATCH --cpus-per-task=4
#SBATCH --mem=14G
#SBATCH --time=12:00:00
#SBATCH --array=0-14
#SBATCH --output=logs/extra_%A_%a.log
# 15 tasks x 4 CPU cores. Each task first finishes its share of the 501 jobs left over from job 74136
# (finished jobs in results/ are skipped), then runs its share of the extra study (results_extra/).
module load python/3.11
cd "$SLURM_SUBMIT_DIR"
export NCORES=$SLURM_CPUS_PER_TASK
python dec2026_study.py full $SLURM_ARRAY_TASK_ID 15
python dec2026_extra.py full $SLURM_ARRAY_TASK_ID 15
