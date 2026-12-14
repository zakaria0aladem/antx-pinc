Dec 2026 rig flights: train on one input type, test on all the others and on the validation flights V1-V7

Files
  dec2026_study.py   the whole study (flights, equations, output error, plain NN, PINC, scores)
  run_dec2026.sh     Slurm array, 15 tasks x 4 cores on the gpu partition, 4 h limit
  merge_results.py   joins results/*.jsonl into dec2026_results.csv
  make_clean.py      how data/clean was made from the converted logs (already run)
  data/clean/        the cut 250 Hz flights: 1dof/ (A, B, C, H, V1-V4) and 2dof/ (D, E, F, G, V5-V7)

What it runs
  1-DOF pitch (M -> theta), 2-DOF pitch (M -> theta), 2-DOF cart (measured theta -> x)
  train sets: each input type alone, all types mixed, and 1-DOF hover types mixed (V flights never used for training)
  models: output error, plain NN, PINC (output-error constants); M1 ANT-X constants on 1-DOF
  pitch equation: theta'' = -cd q - k theta + mu M(t - 20 ms) + b   (b = constant push; k free, hover finds ~0 spring)
  also: output-error constants of every single flight (spread between flights)
  scores: free-run VAF (pitch 1 s windows, cart 5 s windows) and RMSE after 0.1, 0.5, 1, 2, 5 s, per test group

Size: part seeds20 = 698 jobs (20 seeds), about 40 core-hours, about 1 h on 15 nodes.
Run (one line, from /shared/b00113342/projects/pinn_drone after uploading the zip):
  unzip -o dec2026_hpc.zip && cd dec2026 && mkdir -p logs && sbatch --qos=gpu-medium-bemran-001 run_dec2026.sh
When done:  module load python/3.11 && python merge_results.py   -> send dec2026_results.csv
