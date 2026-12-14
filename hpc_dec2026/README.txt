Dec 2026 rig flights: the full training study (one submit, 20 seeds)

Files
  dec2026_study.py   the whole study (flights, equations, output error, equation error, hand method, inverse PINN,
                     plain NN, PINC with output-error / inverse-PINN constants, PINC that learns its constants, scores)
  run_dec2026.sh     Slurm array, 15 tasks x 4 cores on the gpu partition, 12 h limit
  merge_results.py   joins results/*.jsonl into dec2026_results.csv
  make_clean.py      how data/clean was made from the converted logs (already run)
  data/clean/        the cut 250 Hz Dec 2026 flights: 1dof/ (A, B, C, H, V1-V4) and 2dof/ (D, E, F, G, V5-V7)
  data/clean_old/    the November flights (impulses, hover doublets, 2-DOF attitude doublets, position, velocity doublets)

What it runs (part full = 7501 jobs, about 660 core-hours, about 11 h if all 15 nodes run;
          main results first: ~5.5 h, Part 1 grid and items ~9 h, re-checks of earlier ideas last)
  Part 1  1-DOF pitch constants: output error, equation error, hand method (impulses), inverse PINN, PINC learns its constants
          x equation level (push only, + damping, + spring, + 20 ms delay, + 20 ms motor lag) x training input
          (A impulse, B steps, C chirp, H doublet, all mixed, hover mixed); data size 1, 1/2, 1/4, 1/8 at the full equation
  Part 2/3 train on one input type, test on all the others and on V1-V7, for 1-DOF pitch, 2-DOF pitch and 2-DOF cart:
          output error, inverse PINN (M4), plain NN, PINC (output-error constants), PINC (inverse-PINN constants) (M2),
          PINC (learns its constants) (M3), M1 ANT-X constants; free-run VAF and RMSE after 0.1 / 0.5 / 1 / 2 / 5 s
  Part 4  item 2-3 bad start guesses (x0.1, x10; output error from 30 random starts), 4 output error that estimates
          the start states, 7 gyro timing + rate term raw vs shifted, 8 motor lag 30 / 40 ms, 9 hidden pitch (x only),
          11 controller identified from the logs and subtracted (indirect approach), 12 accelerometer, 13 old vs new vs
          old + new flights, residual analysis on V flights, output-error constants of every single flight
  Earlier wins re-tested on the new flights: fewer data points (300 / 75 / 20 / 8 one-step examples: PINC (output-error
          constants), PINC (learns its constants), plain NN), long rollout (VAF_long: 5 s pitch windows, whole cart pieces),
          one PINC for the whole 2-DOF chain M -> pitch -> cart (2 s windows) vs plain NN and solver, no-spring hover equation
  Earlier ideas re-checked: masking jump points (inverse PINN), w_data 30 / 300 / 3000 / 30000, w_phys 0.1 / 1 / 10,
          cart ladder (linear, + friction, + offset, both), delay x lag grid 5 x 5, two-output vs separate inverse PINN
  Noise: extra measurement noise (5 % and 20 % of the signal spread, new draw each seed) on the all-mixed training data,
          1-DOF pitch and cart: output error, inverse PINN, PINC (output-error constants), plain NN, tested on clean flights
  New + old: every training type that has November flights (A, H, hover mixed, all mixed; D, E, G, all mixed) is also
          trained on new + old flights together, all models, tested on the new flights, V1-V7 and held-out old flights
Run (one line, from /shared/b00113342/projects/pinn_drone after uploading the zip):
  unzip -o dec2026_full_hpc.zip && cd dec2026 && mkdir -p logs && sbatch --qos=gpu-medium-bemran-001 run_dec2026.sh
When done:  module load python/3.11 && python merge_results.py   -> send dec2026_results.csv
If some tasks hit the 12 h limit, send the same sbatch line again: finished jobs are skipped.
