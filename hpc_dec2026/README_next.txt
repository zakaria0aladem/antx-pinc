Fourth study (ideas list items 1, 2, 3, 4, 5, 13). Unzip INTO projects/pinn_drone (no rm): it adds
dec2026_next.py, run_next.sh, merge_next.py and replaces dec2026_indirect.py (same results, adds options).

1372 jobs, about 570 core-hours, 14 tasks x 4 cores = about 10 h (+ queue). 12 h limit per task:
if the log says a task was cut, send the same sbatch again; finished jobs are skipped.

  wide        260  PINC physics points over the system limits (pitch +-50 deg, rate +-600 deg/s, M +-0.65,
                   x +-0.33 m, v +-3.5 m/s) instead of the training data range; 2-DOF in the loop
  ind_ipinn   120  indirect inverse PINN (identified controller inside the physics loss) -> solver + PINC
  weights     560  one ratio list data:physics 0.01..10000 (7 values) for PINC and the inverse PINN
  incomplete  246  equation missing spring / delay / friction: solver vs PINC vs PINC learns
  bigstep     126  1-DOF model step 0.02 / 0.04 / 0.10 s: PINC vs solver, accuracy + ms per 5 s rollout
  delay_pinc   60  PINC learns the delay (and the constants)

Submit:  cd dec2026 && mkdir -p logs && sbatch run_next.sh
Merge:   module load python/3.11 && python merge_next.py   -> dec2026_next_results.csv
