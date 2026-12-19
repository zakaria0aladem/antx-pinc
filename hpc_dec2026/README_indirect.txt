Indirect study (third run, Dec 2026)
------------------------------------
Unzip INTO the existing dec2026 folder (do not delete anything). Adds:
  dec2026_indirect.py   the study (needs dec2026_study.py, dec2026_extra.py and data/clean/ already there)
  data/ctrl/            controller on/off flag and velocity setpoint for every flight (same rows as data/clean/)
  run_indirect.sh       Slurm array, 15 tasks x 4 cores, 12 h
  merge_indirect.py     results_indirect/*.jsonl -> dec2026_indirect_results.csv

What it runs (1,167 jobs, 20 seeds for every network):
  classical  controller (code structure, gains fitted to the logged M) + indirect and output-error constants per training set
  net        PINC (indirect / output-error constants / learns its constants), FNN, inverse PINN (solver + PINC),
             ChainNet PINC and ChainNet FNN (2-DOF), each scored in the loop (setpoint in) and direct (logged M in)
  sparse     2-DOF, 300 / 75 / 20 / 8 one-step examples, PINC (indirect constants) vs FNN
  noise      2-DOF, +5 % / +20 % noise on the training flights
  delay      inverse PINN that learns the motor delay (1-DOF impulses, 1-DOF all mixed, 2-DOF all mixed)

Check after:  python merge_indirect.py
