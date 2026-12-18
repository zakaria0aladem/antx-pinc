Dec 2026 study, second submit: the 501 jobs left over from job 74136 + the extra study (one submit)

New files (unzip into the existing dec2026 folder; do NOT delete it, its results/ folder tells the run what is done)
  dec2026_extra.py   the extra study (312 jobs):
     att_classical  1-DOF motors-on flights (steps, chirps, doublets) and 2-DOF attitude doublets, input = pitch setpoint:
                    A ANT-X block setpoint -> pitch; B indirect (our equation + controller from the logs, fitted in the loop);
                    C direct constants inside the loop; D direct, no loop (logged M in)
     pos_classical  2-DOF position steps / position chirp / velocity doublets, input = position setpoint:
                    PA ANT-X blocks; PB indirect; PC direct constants in the loop; PD direct chain, no loop
     loop_net       PINC (output-error constants), PINC (indirect constants), FNN (20 seeds) inside the identified loop
     validation     Fit %, RMSE, AIC, residual whiteness, Bode from the chirps: output error, PINC, FNN (20 seeds)
  run_extra.sh       Slurm array 15 x 4 cores, 12 h: leftovers first, then the extra study
  merge_extra.py     -> dec2026_results.csv (all 7501 jobs) and dec2026_extra_results.csv

Run (one line, from /shared/b00113342/projects/pinn_drone after uploading the zip):
  unzip -o dec2026_extra_hpc.zip && cd dec2026 && mkdir -p logs && sbatch --qos=gpu-medium-bemran-001 run_extra.sh
When done:  module load python/3.11 && python merge_extra.py   -> send both CSV files
If tasks hit the 12 h limit, send the same sbatch line again: finished jobs are skipped.
