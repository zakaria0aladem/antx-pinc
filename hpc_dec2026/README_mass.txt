Mass-only run (ideas list item 13, and item 9 in 1-DOF; flights 65, 70-77). Unzip INTO projects/pinn_drone (no rm): adds
dec2026_mass.py, run_mass.sh, merge_mass.py and the new cleaned flights. It replaces the mass rows of dec2026_fifth_results.csv.

1000 jobs, about 110-120 core-hours, 14 tasks x 4 cores = about 2-4 h, one submit (finished jobs are skipped if resent).
All networks and inverse PINNs 20 seeds.

  consts   198  constants of every impulse flight and of each group (with / without the 45 g): output error with and without
                Coulomb friction, inverse PINN with friction
  mass     600  models of the flights without the mass, then 300/75/20/8 points from two mass flights, tested on the third
                (71, 72, 73 in turn) and on log 70 (other mass position): solver, solver with only k refitted, PINC on both, PINC
                without friction, PINC wide, PINC learns, FNN, inverse PINN; networks adapted and from scratch
  ponly    202  models trained with the normal controller, flown in the loop with the P-only controller (logs 76, 77)

Left out: PINC on inverse-PINN constants with the mass, inverse PINN without friction, learned delay, 2-DOF with P-only (not flown).

Submit:  cd dec2026 && mkdir -p logs && sbatch run_mass.sh
Merge:   module load python/3.11 && python merge_mass.py   -> dec2026_mass_results.csv
