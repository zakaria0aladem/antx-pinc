One submit, 5 seeds now (mass-only run + hidden-state run). Unzip INTO projects/pinn_drone (no rm). Replaces dec2026_mass_hpc.zip.
390 jobs, about 46 core-hours, 14 tasks x 4 cores = about 1-2 h.

  mass      265 jobs  added mass (item 13), constants with / without the 45 g, 1-DOF P-only controller test (item 9)
  hidden    125 jobs  2-DOF, pitch never measured: x only or x + gyro, input M or controller in the loop, sin(theta) in the x equation;
                      constants known (forward) or found from the same data (sys id): solver, PINC, PINC learns, FNN, inverse PINN;
                      1-DOF, pitch rate never measured, with the start loss

Submit:       cd dec2026 && mkdir -p logs && sbatch run_now.sh
Later, 20:    sbatch --export=ALL,NSEEDS=20 run_now.sh      (the 5 finished seeds are kept, only 15 more are trained)
Merge:        module load python/3.11 && python merge_now.py   -> dec2026_now_results.csv
