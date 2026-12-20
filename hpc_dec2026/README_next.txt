Fourth study (ideas list items 1, 2, 4, 7, 8, 14 + the gap check of 2026-12-20). Unzip INTO projects/pinn_drone (no rm):
adds dec2026_next.py, run_next.sh, merge_next.py and replaces dec2026_indirect.py (same results, adds options).

2357 jobs, about 1040 core-hours, 14 tasks x 4 cores = about 18.5 h (gpu nodes refuse 8 cores per task).
Main results run first (~14 h), the ratio sweep last. The 12 h limit cuts each task: send the same sbatch again
(2 submits); finished jobs are skipped. All networks 20 seeds.

  wide           400  PINC physics points over the system limits (pitch +-50 deg, rate +-600 deg/s, M +-0.65, x +-0.33 m,
                      v +-3.5 m/s); PINC indirect / output-error / learns its constants; in the loop
  wide_sparse    240  2-DOF all mixed, 300/75/20/8 pairs: PINC wide vs PINC data range vs FNN
  ind_ipinn      120  indirect inverse PINN (controller inside the physics loss), fixed 20 ms and learned delay -> solver + PINC
  ind_ipinn_few  120  indirect inverse PINN with 300/75/20/8 measured points, or 5 % / 20 % noise
  weights        560  one ratio list data:physics 0.01..10000 (7 values): PINC and inverse PINN (runs last)
  incomplete     488  equation missing spring / delay / friction: solver, PINC, PINC learns, inverse PINN; 2-DOF and 1-DOF
  bigstep        246  1-DOF pitch, model step 0.02 / 0.04 / 0.10 s: solver vs PINC vs FNN, accuracy + ms per 5 s rollout
  bigstep_cart   123  2-DOF x (measured pitch in), same steps
  delay_pinc      60  PINC learns the delay (and the constants)

Submit:  cd dec2026 && mkdir -p logs && sbatch run_next.sh
Merge:   module load python/3.11 && python merge_next.py   -> dec2026_next_results.csv
