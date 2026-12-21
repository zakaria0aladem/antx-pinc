Fifth study (ideas list items 16, 17, 10, 13; new 1-DOF flights of 2026-12-21, logs 61-70). Unzip INTO projects/pinn_drone
(no rm): adds dec2026_fifth.py, run_fifth.sh, merge_fifth.py, the 10 new cleaned flights (data/clean/1dof, data/ctrl/1dof)
and replaces dec2026_next.py (adds a fine-tuning option, same results).

1146 jobs, about 270-430 core-hours, 14 tasks x 4 cores = about 5-8 h, one submit (finished jobs are skipped if resent).
All networks 20 seeds.

  fair_sparse  400  item 16: same number of measured points (300/75/20/8) for every method, 2-DOF all mixed:
                    solver direct + indirect fitted on those points only, PINC wide on those constants, PINC learns, FNN
  hidden       122  item 17: 1-DOF pitch rate hidden; 2-DOF pitch + rate hidden (x, v only); solver (start state estimated),
                    PINC (those constants), PINC learns, FNN; multi-step training
  large        322  item 10: train on old flights or old + large; predict 30 deg steps, 15/20 deg chirps + old validation
  mass         302  item 13: constants with/without the 45 g battery; baseline models adapted with 0/300/75/20 points of the
                    mass flights, held-out test = second mass impulse (log 70)

Submit:  cd dec2026 && mkdir -p logs && sbatch run_fifth.sh
Merge:   module load python/3.11 && python merge_fifth.py   -> dec2026_fifth_results.csv
