Ideas 1-6 on the ANT-X flights we already have (20 seeds for every network result)

Files
  ideas2_hpc.py      the whole study (data, equations, inverse PINN, PINC, plain NN, scores)
  run_ideas2.sh      Slurm array, 15 tasks x 4 cores on the gpu partition
  merge_results.py   joins results/*.jsonl into ideas2_results.csv
  data/clean/        the cleaned 1-DOF impulse and 2-DOF position / velocity-doublet flights

Items
  1  inverse PINN constants -> PINC (pipeline), compared with PINC on output-error constants and a plain NN
  2  error vs prediction horizon 0.1, 0.2, 0.5, 1, 2, 4, 5 s (test flight impulse_5 is 6 s long)
  3  strict one-change ladder: pitch (remove damping / spring / offset / delay, push + one term) and cart (linear, + friction, + offset, both)
  4  delay 0-40 ms x motor lag 0-40 ms grid (5 x 5; the lag-0 row is delay only, the delay-0 column is lag only)
  5  measured gyro rate added to the inverse-PINN data loss (motors-off pitch and closed-loop position)
  6  two-output inverse PINN t -> (theta, x) with both equations vs two separate inverse PINNs
  6b ladder of data losses x physics losses on the two-output network, one piece per rung:
     1 theta + P, 2 x + C (measured theta drives C), 3 x + P + C (theta hidden, kbar fixed), 4 theta + P + C (x hidden),
     5 theta + x + P + C, 6 + gyro q, 7 + cart speed v. Scored on constants, chain VAF (2 s windows) and VAF of the hidden signal.
  Every setting: output error, equation error, inverse PINN, PINC where relevant.

Size: 1039 jobs, about 226 core-hours, about 3.5 to 7 h on 15 nodes (4 vCPU may be only 2 real cores) (part A alone 92, part B alone 133, part L = 6b ladder alone 18).
Jobs already in results/ are skipped, so sending the same sbatch again only runs what is missing.
