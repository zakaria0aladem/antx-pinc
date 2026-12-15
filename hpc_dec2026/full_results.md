# Dec 2026 full study: results

6998 jobs, 69233 rows. Failed jobs: 0.

Scores: free-run VAF % (100 = perfect). Pitch 1 s windows, cart 5 s windows, each started from the measured state.
"other input types" = test groups of an input type the model was NOT trained on (new inputs).
"V flights" = validation flights V1-V7, never used for training. Networks: mean ± std over the 20 seeds.
Constants: mean (spread over seeds as % of the mean).

## 1. Main comparison: train on one input type, test on the others and on V1-V7

### 1-DOF pitch: VAF on other input types, per training input

| model | A impulse | B steps | C chirp | H doublet | all mixed | hover mixed |
|---|---|---|---|---|---|---|
| output error | 43 | 4 | 48 | 19 |  | 89 |
| equation error | 27 | 0 | 18 | 25 |  | 0 |
| M1 ANT-X constants |  |  |  |  |  |  |
| M4 inverse-PINN constants in the equation | 50 ± 3 | 12 ± 6 | 28 ± 1 | 11 ± 1 |  | 23 ± 34 |
| plain NN | 14 ± 9 | 14 ± 16 | 32 ± 15 | 9 ± 10 |  | 0 ± 0 |
| PINC (output-error constants) | 23 ± 9 | 21 ± 4 | 46 ± 4 | 28 ± 8 |  | 14 ± 11 |
| M2 PINC (inverse-PINN constants) | 24 ± 10 | 32 ± 5 | 46 ± 7 | 29 ± 2 |  | 0 ± 0 |
| M3 PINC (learns its constants) | 25 ± 9 | 29 ± 6 | 39 ± 8 | 32 ± 4 |  | 0 ± 0 |

### 1-DOF pitch: VAF on V flights, per training input

| model | A impulse | B steps | C chirp | H doublet | all mixed | hover mixed |
|---|---|---|---|---|---|---|
| output error | 32 | 30 | 43 | 12 | 53 | 53 |
| equation error | 24 | 5 | 16 | 15 | 13 | 13 |
| M1 ANT-X constants |  |  |  |  | 0 |  |
| M4 inverse-PINN constants in the equation | 34 ± 2 | 36 ± 4 | 10 ± 1 | 21 ± 0 | 27 ± 7 | 27 ± 7 |
| plain NN | 21 ± 3 | 27 ± 8 | 20 ± 11 | 13 ± 7 | 42 ± 7 | 27 ± 5 |
| PINC (output-error constants) | 27 ± 4 | 39 ± 2 | 46 ± 4 | 23 ± 7 | 40 ± 3 | 35 ± 4 |
| M2 PINC (inverse-PINN constants) | 30 ± 4 | 41 ± 2 | 37 ± 10 | 19 ± 3 | 30 ± 5 | 29 ± 4 |
| M3 PINC (learns its constants) | 27 ± 4 | 30 ± 6 | 41 ± 7 | 19 ± 3 | 31 ± 4 | 29 ± 4 |

### 1-DOF pitch: long rollout VAF (pitch 5 s windows, cart whole pieces), averaged over training inputs

| model | other input types | V flights |
|---|---|---|
| output error | 29 | 36 |
| equation error | 11 | 8 |
| M1 ANT-X constants |  | 0 |
| M4 inverse-PINN constants in the equation | 10 ± 0 | 19 ± 1 |
| plain NN | 5 ± 4 | 16 ± 3 |
| PINC (output-error constants) | 15 ± 4 | 26 ± 2 |
| M2 PINC (inverse-PINN constants) | 16 ± 5 | 24 ± 2 |
| M3 PINC (learns its constants) | 18 ± 3 | 27 ± 2 |

### 1-DOF pitch: RMSE (deg) after a horizon, V flights, trained on all mixed

| model | 0.1s | 0.5s | 1s | 2s | 5s |
|---|---|---|---|---|---|
| output error | 1.32 | 5.10 | 6.45 | 5.70 | 5.78 |
| equation error | 0.96 | 11.80 | 11.51 | 23.41 | 118.76 |
| M1 ANT-X constants | 3.05 | 20.22 | 22.53 | 14.28 | 18.02 |
| M4 inverse-PINN constants in the equation | 1.32 | 6.19 | 8.66 | 5.77 | 6.92 |
| plain NN | 1.04 | 6.63 | 6.45 | 6.43 | 6.15 |
| PINC (output-error constants) | 0.83 | 6.63 | 7.70 | 5.99 | 5.33 |
| M2 PINC (inverse-PINN constants) | 0.84 | 7.22 | 8.05 | 6.07 | 5.27 |
| M3 PINC (learns its constants) | 0.83 | 7.23 | 7.38 | 6.50 | 5.34 |

### 2-DOF pitch: VAF on other input types, per training input

| model | D attitude doublet | E position steps | F position chirp | G velocity doublet | all mixed |
|---|---|---|---|---|---|
| output error | 27 | 17 | 6 | 37 |  |
| equation error | 0 | 0 | 0 | 0 |  |
| M4 inverse-PINN constants in the equation | 21 ± 3 | 3 ± 6 | 0 ± 0 | 20 ± 10 |  |
| plain NN | 15 ± 14 | 15 ± 13 | 0 ± 0 | 19 ± 15 |  |
| PINC (output-error constants) | 43 ± 7 | 5 ± 3 | 0 ± 0 | 24 ± 6 |  |
| M2 PINC (inverse-PINN constants) | 40 ± 5 | 4 ± 7 | 0 ± 0 | 15 ± 9 |  |
| M3 PINC (learns its constants) | 42 ± 7 | 5 ± 8 | 0 ± 0 | 15 ± 7 |  |

### 2-DOF pitch: VAF on V flights, per training input

| model | D attitude doublet | E position steps | F position chirp | G velocity doublet | all mixed |
|---|---|---|---|---|---|
| output error | 37 | 46 | 39 | 56 | 54 |
| equation error | 19 | 0 | 33 | 14 | 12 |
| M4 inverse-PINN constants in the equation | 37 ± 4 | 30 ± 8 | 20 ± 0 | 46 ± 2 | 40 ± 1 |
| plain NN | 16 ± 15 | 33 ± 13 | 10 ± 3 | 42 ± 14 | 34 ± 10 |
| PINC (output-error constants) | 54 ± 8 | 30 ± 5 | 14 ± 1 | 56 ± 4 | 46 ± 6 |
| M2 PINC (inverse-PINN constants) | 53 ± 5 | 33 ± 16 | 14 ± 1 | 48 ± 9 | 46 ± 5 |
| M3 PINC (learns its constants) | 61 ± 6 | 38 ± 16 | 13 ± 1 | 53 ± 9 | 42 ± 7 |

### 2-DOF pitch: long rollout VAF (pitch 5 s windows, cart whole pieces), averaged over training inputs

| model | other input types | V flights |
|---|---|---|
| output error | 6 | 13 |
| equation error | 0 | 0 |
| M4 inverse-PINN constants in the equation | 1 ± 1 | 7 ± 1 |
| plain NN | 4 ± 5 | 8 ± 5 |
| PINC (output-error constants) | 3 ± 2 | 5 ± 2 |
| M2 PINC (inverse-PINN constants) | 4 ± 2 | 8 ± 3 |
| M3 PINC (learns its constants) | 4 ± 3 | 8 ± 3 |

### 2-DOF pitch: RMSE (deg) after a horizon, V flights, trained on all mixed

| model | 0.1s | 0.5s | 1s | 2s | 5s |
|---|---|---|---|---|---|
| output error | 0.96 | 4.32 | 4.66 | 4.86 | 5.29 |
| equation error | 0.74 | 8.23 | 12.12 | 36.20 | 799.03 |
| M4 inverse-PINN constants in the equation | 1.26 | 4.52 | 6.15 | 6.42 | 6.77 |
| plain NN | 0.36 | 4.09 | 7.50 | 18.18 | 88.68 |
| PINC (output-error constants) | 0.54 | 3.94 | 5.29 | 6.18 | 7.07 |
| M2 PINC (inverse-PINN constants) | 0.64 | 4.05 | 5.38 | 6.64 | 8.76 |
| M3 PINC (learns its constants) | 0.46 | 4.54 | 6.48 | 7.30 | 9.91 |

### 2-DOF cart: VAF on other input types, per training input

| model | D attitude doublet | E position steps | F position chirp | G velocity doublet | all mixed |
|---|---|---|---|---|---|
| output error | 54 | 61 | 83 | 57 |  |
| equation error | 55 | 70 | 82 | 43 |  |
| M4 inverse-PINN constants in the equation | 38 ± 2 | 63 ± 0 | 52 ± 2 | 45 ± 4 |  |
| plain NN | 31 ± 11 | 23 ± 19 | 47 ± 22 | 1 ± 2 |  |
| PINC (output-error constants) | 55 ± 5 | 53 ± 2 | 46 ± 30 | 54 ± 14 |  |
| M2 PINC (inverse-PINN constants) | 53 ± 7 | 56 ± 2 | 12 ± 20 | 54 ± 14 |  |
| M3 PINC (learns its constants) | 63 ± 5 | 52 ± 2 | 34 ± 31 | 48 ± 14 |  |

### 2-DOF cart: VAF on V flights, per training input

| model | D attitude doublet | E position steps | F position chirp | G velocity doublet | all mixed |
|---|---|---|---|---|---|
| output error | 57 | 53 | 60 | 54 | 56 |
| equation error | 51 | 54 | 55 | 46 | 54 |
| M4 inverse-PINN constants in the equation | 53 ± 1 | 57 ± 0 | 43 ± 1 | 45 ± 1 | 57 ± 0 |
| plain NN | 32 ± 14 | 44 ± 11 | 30 ± 12 | 1 ± 4 | 54 ± 3 |
| PINC (output-error constants) | 58 ± 0 | 52 ± 1 | 35 ± 17 | 52 ± 10 | 56 ± 1 |
| M2 PINC (inverse-PINN constants) | 57 ± 0 | 54 ± 2 | 13 ± 14 | 51 ± 13 | 57 ± 1 |
| M3 PINC (learns its constants) | 58 ± 0 | 54 ± 1 | 26 ± 19 | 49 ± 12 | 57 ± 1 |

### 2-DOF cart: long rollout VAF (pitch 5 s windows, cart whole pieces), averaged over training inputs

| model | other input types | V flights |
|---|---|---|
| output error | 31 | 40 |
| equation error | 25 | 54 |
| M4 inverse-PINN constants in the equation | 21 ± 0 | 48 ± 1 |
| plain NN | 10 ± 4 | 24 ± 4 |
| PINC (output-error constants) | 19 ± 5 | 45 ± 4 |
| M2 PINC (inverse-PINN constants) | 18 ± 4 | 45 ± 4 |
| M3 PINC (learns its constants) | 17 ± 6 | 46 ± 5 |

### 2-DOF cart: RMSE (cm) after a horizon, V flights, trained on all mixed

| model | 0.1s | 0.5s | 1s | 2s | 5s |
|---|---|---|---|---|---|
| output error | 0.14 | 0.92 | 1.97 | 4.11 | 9.88 |
| equation error | 0.14 | 0.85 | 1.82 | 3.84 | 6.46 |
| M4 inverse-PINN constants in the equation | 0.14 | 0.92 | 1.91 | 3.61 | 7.99 |
| plain NN | 0.13 | 0.84 | 1.92 | 4.29 | 8.74 |
| PINC (output-error constants) | 0.14 | 0.83 | 1.75 | 3.72 | 7.84 |
| M2 PINC (inverse-PINN constants) | 0.14 | 0.82 | 1.70 | 3.51 | 6.82 |
| M3 PINC (learns its constants) | 0.14 | 0.82 | 1.70 | 3.53 | 6.49 |

![main](figures_full/main_new_inputs.png)

### Constants found from the all-mixed flights

| dof | part | model | k | cd | mu | b | kbar | cbar | Fc | thb |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | cart | inverse PINN (equation) |  |  |  |  | 3.22 (0%) | 0.234 (2%) | 0.157 (1%) | -0.00111 (9%) |
| 2 | cart | PINC (inverse-PINN constants) |  |  |  |  |  |  |  |  |
| 2 | pitch | inverse PINN (equation) | 21.8 (3%) | 0.0723 (208%) | 53.9 (5%) | -0.351 (13%) |  |  |  |  |
| 2 | pitch | PINC (inverse-PINN constants) |  |  |  |  |  |  |  |  |
| 1 | pitch | inverse PINN (equation) | 9.46 (12%) | 2.47 (96%) | 127 (9%) | 0.385 (12%) |  |  |  |  |
| 1 | pitch | PINC (inverse-PINN constants) |  |  |  |  |  |  |  |  |
| 2 | pitch | PINC (learns its constants) | 15.9 (5%) | 1.08 (47%) | 113 (4%) | 0.135 (182%) |  |  |  |  |
| 2 | cart | PINC (learns its constants) |  |  |  |  | 3.19 (3%) | 0.774 (2%) | 0.0477 (8%) | 0.00342 (18%) |
| 1 | pitch | PINC (learns its constants) | 15.5 (7%) | 0.964 (24%) | 124 (1%) | 0.176 (100%) |  |  |  |  |
| 1 | pitch | PINC (output-error constants) |  |  |  |  |  |  |  |  |
| 1 | pitch | plain NN |  |  |  |  |  |  |  |  |
| 2 | pitch | PINC (output-error constants) |  |  |  |  |  |  |  |  |
| 2 | cart | PINC (output-error constants) |  |  |  |  |  |  |  |  |
| 2 | pitch | plain NN |  |  |  |  |  |  |  |  |
| 2 | cart | plain NN |  |  |  |  |  |  |  |  |
| 2 | pitch | output error | 31.2 | 5.66 | 59.6 | 0.148 |  |  |  |  |
| 2 | pitch | equation error | 16.9 | -2.18 | 140 | 0.0949 |  |  |  |  |
| 2 | cart | output error |  |  |  |  | 3.23 | 0.121 | 0.161 | 0.00591 |
| 2 | cart | equation error |  |  |  |  | 2.98 | 0.685 | 0.0441 | -0.000422 |
| 1 | pitch | output error | 16.7 | 5.67 | 129 | 0.152 |  |  |  |  |
| 1 | pitch | equation error | 17.1 | -0.922 | 158 | 0.123 |  |  |  |  |
| 1 | pitch | M1 ANT-X constants | 11.8 | 0.575 | 358 | 0 |  |  |  |  |

## 2. Part 1 (1-DOF): equation levels x training input x method

### VAF on V flights

| level | model | A impulse | B steps | C chirp | H doublet | all mixed | hover mixed |
|---|---|---|---|---|---|---|---|
| 1 push only | PINC (learns its constants) | 15 ± 8 | 25 ± 5 | 29 ± 14 | 9 ± 7 | 20 ± 1 | 20 ± 1 |
| 1 push only | equation error | 0 | 0 | 0 | 0 | 0 | 0 |
| 1 push only | inverse PINN (equation) | 3 ± 0 | 2 ± 1 | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |
| 1 push only | output error | 1 | 4 | 0 | 1 | 0 | 0 |
| 1 push only | transient-response analysis (hand) | 28 |  |  |  |  |  |
| 2 + damping | PINC (learns its constants) | 14 ± 4 | 24 ± 4 | 31 ± 15 | 8 ± 8 | 20 ± 1 | 20 ± 1 |
| 2 + damping | equation error | 0 | 0 | 0 | 0 | 0 | 0 |
| 2 + damping | inverse PINN (equation) | 14 ± 0 | 30 ± 2 | 0 ± 0 | 0 ± 0 | 2 ± 5 | 2 ± 5 |
| 2 + damping | output error | 33 | 27 | 31 | 31 | 32 | 29 |
| 2 + damping | transient-response analysis (hand) | 28 |  |  |  |  |  |
| 3 + spring | PINC (learns its constants) | 26 ± 3 | 24 ± 5 | 36 ± 10 | 15 ± 4 | 21 ± 3 | 21 ± 2 |
| 3 + spring | equation error | 20 | 0 | 0 | 0 | 0 | 0 |
| 3 + spring | inverse PINN (equation) | 34 ± 1 | 36 ± 3 | 8 ± 1 | 20 ± 0 | 26 ± 6 | 26 ± 6 |
| 3 + spring | output error | 31 | 31 | 25 | 12 | 42 | 42 |
| 3 + spring | transient-response analysis (hand) | 28 |  |  |  |  |  |
| 4 + 20 ms delay | PINC (learns its constants) | 27 ± 4 | 30 ± 6 | 41 ± 7 | 19 ± 3 | 31 ± 4 | 29 ± 4 |
| 4 + 20 ms delay | equation error | 24 | 5 | 16 | 15 | 13 | 13 |
| 4 + 20 ms delay | inverse PINN (equation) | 34 ± 2 | 36 ± 4 | 10 ± 1 | 21 ± 0 | 27 ± 7 | 27 ± 7 |
| 4 + 20 ms delay | output error | 32 | 30 | 43 | 12 | 53 | 53 |
| 4 + 20 ms delay | transient-response analysis (hand) | 28 |  |  |  |  |  |
| 4b no spring + 20 ms delay | PINC (learns its constants) | 20 ± 4 | 23 ± 1 | 23 ± 8 | 15 ± 6 | 25 ± 3 | 23 ± 2 |
| 4b no spring + 20 ms delay | equation error | 4 | 0 | 0 | 0 | 0 | 0 |
| 4b no spring + 20 ms delay | inverse PINN (equation) | 16 ± 0 | 31 ± 2 | 0 ± 0 | 0 ± 0 | 4 ± 5 | 4 ± 5 |
| 4b no spring + 20 ms delay | output error | 34 | 27 | 14 | 32 | 34 | 32 |
| 4b no spring + 20 ms delay | transient-response analysis (hand) | 28 |  |  |  |  |  |
| 5 + 20 ms motor lag | PINC (learns its constants) | 32 ± 3 | 47 ± 7 | 51 ± 5 | 17 ± 5 | 24 ± 5 | 22 ± 4 |
| 5 + 20 ms motor lag | equation error | 27 | 36 | 21 | 23 | 22 | 23 |
| 5 + 20 ms motor lag | inverse PINN (equation) | 35 ± 0 | 31 ± 9 | 15 ± 1 | 20 ± 0 | 23 ± 3 | 23 ± 3 |
| 5 + 20 ms motor lag | output error | 32 | 29 | 42 | 12 | 49 | 49 |
| 5 + 20 ms motor lag | transient-response analysis (hand) | 27 |  |  |  |  |  |
| 5b + 30 ms motor lag | equation error |  |  |  |  | 24 | 23 |
| 5b + 30 ms motor lag | inverse PINN (equation) |  |  |  |  | 23 ± 2 | 23 ± 2 |
| 5b + 30 ms motor lag | output error |  |  |  |  | 46 | 47 |
| 5c + 40 ms motor lag | equation error |  |  |  |  | 29 | 28 |
| 5c + 40 ms motor lag | inverse PINN (equation) |  |  |  |  | 22 ± 1 | 22 ± 1 |
| 5c + 40 ms motor lag | output error |  |  |  |  | 44 | 45 |

### VAF on other input types

| level | model | A impulse | B steps | C chirp | H doublet | all mixed | hover mixed |
|---|---|---|---|---|---|---|---|
| 1 push only | PINC (learns its constants) | 1 ± 4 | 8 ± 8 | 30 ± 16 | 10 ± 11 |  | 0 ± 0 |
| 1 push only | equation error | 0 | 0 | 0 | 0 |  | 0 |
| 1 push only | inverse PINN (equation) | 0 ± 0 | 0 ± 0 | 0 ± 0 | 0 ± 0 |  | 0 ± 0 |
| 1 push only | output error | 0 | 0 | 0 | 0 |  | 0 |
| 1 push only | transient-response analysis (hand) | 36 |  |  |  |  |  |
| 2 + damping | PINC (learns its constants) | 0 ± 0 | 6 ± 8 | 32 ± 16 | 18 ± 10 |  | 0 ± 0 |
| 2 + damping | equation error | 0 | 0 | 0 | 0 |  | 0 |
| 2 + damping | inverse PINN (equation) | 0 ± 0 | 5 ± 3 | 0 ± 0 | 0 ± 0 |  | 3 ± 13 |
| 2 + damping | output error | 23 | 0 | 44 | 39 |  | 10 |
| 2 + damping | transient-response analysis (hand) | 36 |  |  |  |  |  |
| 3 + spring | PINC (learns its constants) | 25 ± 7 | 14 ± 10 | 37 ± 10 | 28 ± 4 |  | 0 ± 0 |
| 3 + spring | equation error | 19 | 0 | 0 | 0 |  | 0 |
| 3 + spring | inverse PINN (equation) | 46 ± 1 | 13 ± 6 | 24 ± 0 | 2 ± 1 |  | 25 ± 35 |
| 3 + spring | output error | 37 | 5 | 43 | 18 |  | 87 |
| 3 + spring | transient-response analysis (hand) | 36 |  |  |  |  |  |
| 4 + 20 ms delay | PINC (learns its constants) | 25 ± 9 | 29 ± 6 | 39 ± 8 | 32 ± 4 |  | 0 ± 0 |
| 4 + 20 ms delay | equation error | 27 | 0 | 18 | 25 |  | 0 |
| 4 + 20 ms delay | inverse PINN (equation) | 50 ± 3 | 12 ± 6 | 28 ± 1 | 11 ± 1 |  | 23 ± 34 |
| 4 + 20 ms delay | output error | 43 | 4 | 48 | 19 |  | 89 |
| 4 + 20 ms delay | transient-response analysis (hand) | 38 |  |  |  |  |  |
| 4b no spring + 20 ms delay | PINC (learns its constants) | 1 ± 2 | 7 ± 8 | 18 ± 10 | 23 ± 7 |  | 0 ± 0 |
| 4b no spring + 20 ms delay | equation error | 0 | 0 | 0 | 0 |  | 0 |
| 4b no spring + 20 ms delay | inverse PINN (equation) | 3 ± 1 | 5 ± 3 | 0 ± 0 | 0 ± 0 |  | 2 ± 6 |
| 4b no spring + 20 ms delay | output error | 23 | 0 | 22 | 40 |  | 23 |
| 4b no spring + 20 ms delay | transient-response analysis (hand) | 38 |  |  |  |  |  |
| 5 + 20 ms motor lag | PINC (learns its constants) | 27 ± 9 | 44 ± 8 | 50 ± 5 | 29 ± 7 |  | 5 ± 8 |
| 5 + 20 ms motor lag | equation error | 34 | 39 | 10 | 22 |  | 2 |
| 5 + 20 ms motor lag | inverse PINN (equation) | 53 ± 0 | 12 ± 11 | 38 ± 2 | 6 ± 2 |  | 11 ± 22 |
| 5 + 20 ms motor lag | output error | 44 | 2 | 53 | 20 |  | 89 |
| 5 + 20 ms motor lag | transient-response analysis (hand) | 35 |  |  |  |  |  |
| 5b + 30 ms motor lag | equation error |  |  |  |  |  | 38 |
| 5b + 30 ms motor lag | inverse PINN (equation) |  |  |  |  |  | 12 ± 21 |
| 5b + 30 ms motor lag | output error |  |  |  |  |  | 88 |
| 5c + 40 ms motor lag | equation error |  |  |  |  |  | 51 |
| 5c + 40 ms motor lag | inverse PINN (equation) |  |  |  |  |  | 4 ± 13 |
| 5c + 40 ms motor lag | output error |  |  |  |  |  | 87 |

### Constants per level (all mixed)

| setting | model | k | cd | mu | b |
|---|---|---|---|---|---|
| 4 + 20 ms delay | inverse PINN (equation) | 9.46 (12%) | 2.47 (96%) | 127 (9%) | 0.385 (12%) |
| 4b no spring + 20 ms delay | inverse PINN (equation) | 0 | 3.9 (71%) | 151 (4%) | 0.799 (26%) |
| 4 + 20 ms delay | PINC (learns its constants) | 15.5 (7%) | 0.964 (24%) | 124 (1%) | 0.176 (100%) |
| 4b no spring + 20 ms delay | PINC (learns its constants) | 0 | 0.997 (22%) | 123 (1%) | 0.183 (94%) |
| 1 push only | inverse PINN (equation) | 0 | 0 | 148 (2%) | 0.84 (12%) |
| 2 + damping | inverse PINN (equation) | 0 | 2.62 (103%) | 147 (4%) | 0.797 (27%) |
| 3 + spring | inverse PINN (equation) | 9.64 (13%) | 1.89 (109%) | 122 (10%) | 0.354 (14%) |
| 5 + 20 ms motor lag | inverse PINN (equation) | 9.87 (8%) | 1.92 (84%) | 141 (6%) | 0.518 (14%) |
| 5b + 30 ms motor lag | inverse PINN (equation) | 9.65 (8%) | 2.06 (79%) | 146 (6%) | 0.516 (10%) |
| 5c + 40 ms motor lag | inverse PINN (equation) | 9.67 (6%) | 1.73 (66%) | 151 (4%) | 0.507 (9%) |
| 1 push only | PINC (learns its constants) | 0 | 0 | 118 (1%) | 0.15 (150%) |
| 2 + damping | PINC (learns its constants) | 0 | 0.613 (26%) | 118 (1%) | 0.219 (100%) |
| 3 + spring | PINC (learns its constants) | 17 (5%) | 0.599 (26%) | 118 (1%) | 0.188 (106%) |
| 5 + 20 ms motor lag | PINC (learns its constants) | 16.8 (5%) | 1.79 (50%) | 127 (2%) | -0.107 (124%) |
| 2 + damping | output error | 0 | 31.1 | 73.3 | 0.38 |
| 2 + damping | equation error | 0 | -4.02 | 133 | 0.0865 |
| 5b + 30 ms motor lag | output error | 17.9 | 6.84 | 137 | 0.166 |
| 5b + 30 ms motor lag | equation error | 18.3 | 4.63 | 211 | 0.171 |
| 5c + 40 ms motor lag | output error | 18.7 | 7.46 | 144 | 0.174 |
| 5c + 40 ms motor lag | equation error | 19.7 | 5.89 | 231 | 0.189 |
| 3 + spring | output error | 16.8 | 5.92 | 125 | 0.157 |
| 3 + spring | equation error | 19.4 | -3.94 | 129 | 0.0986 |
| 4 + 20 ms delay | output error | 16.7 | 5.67 | 129 | 0.152 |
| 4 + 20 ms delay | equation error | 17.1 | -0.922 | 158 | 0.123 |
| 1 push only | output error | 0 | 0 | 47.1 | 0.106 |
| 1 push only | equation error | 0 | 0 | 118 | 0.0811 |
| 5 + 20 ms motor lag | output error | 17.2 | 6.27 | 131 | 0.158 |
| 5 + 20 ms motor lag | equation error | 17.2 | 2.98 | 191 | 0.154 |
| 4b no spring + 20 ms delay | output error | 0 | 27.4 | 88.9 | 0.355 |
| 4b no spring + 20 ms delay | equation error | 0 | -0.923 | 162 | 0.113 |

### Constants per training input (full equation): does the input type change the constants?

| train | model | k | cd | mu | b |
|---|---|---|---|---|---|
| A impulse | inverse PINN (equation) | 19.2 (2%) | 3.98 (7%) | 75.8 (8%) | 0.379 (0%) |
| B steps | inverse PINN (equation) | 2.76 (47%) | 10.7 (32%) | 31.2 (43%) | 0.0141 (314%) |
| C chirp | inverse PINN (equation) | 28.1 (1%) | 0.307 (10%) | 57.1 (7%) | 0.23 (9%) |
| H doublet | inverse PINN (equation) | 7.49 (1%) | 0.565 (2%) | 121 (1%) | 0.389 (4%) |
| all mixed | inverse PINN (equation) | 9.46 (12%) | 2.47 (96%) | 127 (9%) | 0.385 (12%) |
| hover mixed | inverse PINN (equation) | 9.46 (12%) | 2.47 (96%) | 127 (9%) | 0.385 (12%) |
| A impulse | PINC (learns its constants) | 15.9 (1%) | 1.7 (2%) | 87.3 (1%) | -0.316 (13%) |
| B steps | PINC (learns its constants) | 12.7 (4%) | 1.57 (17%) | 115 (1%) | 0.123 (124%) |
| C chirp | PINC (learns its constants) | 19.3 (6%) | 1.59 (7%) | 181 (2%) | 1.02 (12%) |
| H doublet | PINC (learns its constants) | 11.9 (5%) | 0.994 (64%) | 106 (3%) | -0.127 (252%) |
| all mixed | PINC (learns its constants) | 15.5 (7%) | 0.964 (24%) | 124 (1%) | 0.176 (100%) |
| hover mixed | PINC (learns its constants) | 15.2 (5%) | 0.949 (23%) | 124 (1%) | 0.231 (73%) |
| A impulse | output error | 16.7 | 2.32 | 77.5 | 0.421 |
| A impulse | equation error | 17 | 1.29 | 69 | 0.443 |
| A impulse | transient-response analysis (hand) | 18.6 | 2.05 | 61.2 | 0 |
| B steps | output error | 2.8 | 22.5 | 21.9 | 0.0198 |
| B steps | equation error | 12.5 | -1.72 | 117 | 0.0702 |
| C chirp | output error | 26.1 | 2.65 | 137 | 0.631 |
| C chirp | equation error | 16.5 | -1.18 | 181 | 0.624 |
| H doublet | output error | 17.7 | 1.77 | 19.2 | -0.00257 |
| H doublet | equation error | 14.2 | -0.647 | 137 | -0.0899 |
| all mixed | output error | 16.7 | 5.67 | 129 | 0.152 |
| all mixed | equation error | 17.1 | -0.922 | 158 | 0.123 |
| hover mixed | output error | 16.8 | 5.73 | 130 | 0.149 |
| hover mixed | equation error | 17 | -1.08 | 160 | 0.128 |

## 3. Data size (1-DOF, full equation): every k-th sample

### VAF on V flights vs data size

| train | model | 1/1 | 1/2 | 1/4 | 1/8 |
|---|---|---|---|---|---|
| A impulse | inverse PINN (equation) | 34 ± 2 | 34 ± 2 | 34 ± 1 | 34 ± 1 |
| A impulse | PINC (inverse-PINN constants) | 30 ± 4 |  |  |  |
| B steps | inverse PINN (equation) | 36 ± 4 | 35 ± 4 | 36 ± 4 | 35 ± 4 |
| B steps | PINC (inverse-PINN constants) | 41 ± 2 |  |  |  |
| C chirp | inverse PINN (equation) | 10 ± 1 | 10 ± 1 | 10 ± 1 | 11 ± 0 |
| C chirp | PINC (inverse-PINN constants) | 37 ± 10 |  |  |  |
| H doublet | inverse PINN (equation) | 21 ± 0 | 21 ± 0 | 21 ± 0 | 22 ± 0 |
| H doublet | PINC (inverse-PINN constants) | 19 ± 3 |  |  |  |
| all mixed | inverse PINN (equation) | 27 ± 7 | 29 ± 8 | 29 ± 8 | 28 ± 8 |
| all mixed | PINC (inverse-PINN constants) | 30 ± 5 |  |  |  |
| hover mixed | inverse PINN (equation) | 27 ± 7 | 29 ± 8 | 29 ± 8 | 28 ± 8 |
| hover mixed | PINC (inverse-PINN constants) | 29 ± 4 |  |  |  |
| A impulse | PINC (learns its constants) | 27 ± 4 | 23 ± 4 | 23 ± 5 | 25 ± 4 |
| B steps | PINC (learns its constants) | 30 ± 6 | 29 ± 6 | 34 ± 8 | 25 ± 8 |
| C chirp | PINC (learns its constants) | 41 ± 7 | 36 ± 9 | 37 ± 6 | 37 ± 9 |
| H doublet | PINC (learns its constants) | 19 ± 3 | 19 ± 2 | 17 ± 2 | 24 ± 6 |
| all mixed | PINC (learns its constants) | 31 ± 4 | 26 ± 5 | 31 ± 5 | 23 ± 5 |
| hover mixed | PINC (learns its constants) | 29 ± 4 | 24 ± 5 | 20 ± 3 | 22 ± 5 |
| A impulse | output error | 32 | 32 | 32 | 32 |
| A impulse | equation error | 24 | 25 | 26 | 25 |
| hover mixed | output error | 53 | 53 | 53 | 53 |
| hover mixed | equation error | 13 | 13 | 11 | 12 |
| A impulse | transient-response analysis (hand) | 28 |  |  |  |
| B steps | output error | 30 | 29 | 31 | 32 |
| B steps | equation error | 5 | 0 | 0 | 37 |
| C chirp | output error | 43 | 44 | 43 | 43 |
| C chirp | equation error | 16 | 15 | 15 | 14 |
| H doublet | output error | 12 | 12 | 12 | 12 |
| H doublet | equation error | 15 | 16 | 15 | 9 |
| all mixed | output error | 53 | 53 | 53 | 53 |
| all mixed | equation error | 13 | 14 | 12 | 13 |
| all mixed | M1 ANT-X constants | 0 |  |  |  |

## 4. Few data points: networks trained on 300 / 75 / 20 / 8 one-step examples

### 1-DOF pitch: VAF (all mixed: on V flights; single type: on other input types)

| train | model | 300 | 75 | 20 | 8 |
|---|---|---|---|---|---|
| A impulse | PINC (output-error constants) | 24 ± 10 | 24 ± 9 | 11 ± 13 | 12 ± 14 |
| A impulse | plain NN | 11 ± 7 | 8 ± 9 | 13 ± 12 | 18 ± 12 |
| A impulse | PINC (learns its constants) | 23 ± 10 | 20 ± 11 | 8 ± 13 | 13 ± 14 |
| C chirp | PINC (output-error constants) | 44 ± 9 | 43 ± 13 | 29 ± 20 | 23 ± 15 |
| C chirp | plain NN | 20 ± 18 | 12 ± 17 | 11 ± 15 | 14 ± 15 |
| C chirp | PINC (learns its constants) | 34 ± 11 | 35 ± 15 | 15 ± 17 | 15 ± 15 |
| all mixed | PINC (output-error constants) | 40 ± 9 | 35 ± 7 | 31 ± 9 | 24 ± 11 |
| all mixed | plain NN | 16 ± 12 | 8 ± 10 | 12 ± 12 | 16 ± 11 |
| all mixed | PINC (learns its constants) | 27 ± 7 | 24 ± 9 | 23 ± 12 | 19 ± 9 |

### 2-DOF pitch: VAF (all mixed: on V flights; single type: on other input types)

| train | model | 300 | 75 | 20 | 8 |
|---|---|---|---|---|---|
| all mixed | PINC (output-error constants) | 24 ± 12 | 20 ± 12 | 11 ± 11 | 10 ± 10 |
| all mixed | plain NN | 2 ± 5 | 1 ± 4 | 0 ± 0 | 3 ± 7 |
| all mixed | PINC (learns its constants) | 19 ± 6 | 6 ± 8 | 4 ± 6 | 7 ± 11 |

### 2-DOF cart: VAF (all mixed: on V flights; single type: on other input types)

| train | model | 300 | 75 | 20 | 8 |
|---|---|---|---|---|---|
| all mixed | PINC (output-error constants) | 54 ± 3 | 44 ± 12 | 36 ± 14 | 23 ± 18 |
| all mixed | plain NN | 33 ± 15 | 20 ± 18 | 21 ± 15 | 24 ± 15 |
| all mixed | PINC (learns its constants) | 56 ± 3 | 43 ± 15 | 30 ± 17 | 26 ± 17 |

![sparse](figures_full/sparse.png)

## 5. Whole 2-DOF chain M -> pitch -> cart (2 s windows): cart x VAF and pitch VAF

### cart x VAF (mixed sets: V flights; single type: other input types)

| model | D attitude doublet | E position steps | F position chirp | G velocity doublet | all mixed | all mixed, new + old |
|---|---|---|---|---|---|---|
| chain PINC (output-error constants) | 56 ± 5 | 53 ± 3 | 38 ± 19 | 43 ± 14 | 62 ± 5 | 53 ± 8 |
| chain plain NN | 52 ± 5 | 53 ± 12 | 67 ± 5 | 45 ± 5 | 45 ± 6 | 47 ± 8 |
| chain solver (output-error constants) | 65 | 61 | 86 | 45 | 58 | 54 |
| separate inverse PINNs (chain solver) |  |  |  |  | 58 ± 2 |  |
| two-output inverse PINN (chain solver) |  |  |  |  | 37 ± 11 |  |

### pitch VAF (mixed sets: V flights; single type: other input types)

| model | D attitude doublet | E position steps | F position chirp | G velocity doublet | all mixed | all mixed, new + old |
|---|---|---|---|---|---|---|
| chain PINC (output-error constants) | 13 ± 8 | 0 ± 0 | 0 ± 0 | 3 ± 5 | 19 ± 10 | 10 ± 5 |
| chain plain NN | 0 ± 0 | 2 ± 4 | 0 ± 0 | 0 ± 0 | 1 ± 3 | 18 ± 13 |
| chain solver (output-error constants) | 17 | 9 | 4 | 14 | 38 | 33 |
| separate inverse PINNs (chain solver) |  |  |  |  | 19 ± 2 |  |
| two-output inverse PINN (chain solver) |  |  |  |  | 24 ± 5 |  |

## 6. November (old) flights: old only vs new vs old + new

### 1-DOF pitch

| train | model | other input types | V flights | old held-out |
|---|---|---|---|---|
| A impulse | inverse PINN (equation) | 50 ± 3 | 34 ± 1 | 71 ± 2 |
| A impulse | PINC (inverse-PINN constants) | 24 ± 10 | 30 ± 4 | 69 ± 15 |
| all mixed | inverse PINN (equation) |  | 28 ± 7 | 38 ± 18 |
| all mixed | PINC (inverse-PINN constants) |  | 30 ± 5 | 51 ± 7 |
| A impulse, new + old | inverse PINN (equation) | 47 ± 2 | 33 ± 1 | 79 ± 1 |
| A impulse, new + old | PINC (inverse-PINN constants) | 22 ± 9 | 33 ± 3 | 87 ± 6 |
| H doublet, new + old | inverse PINN (equation) | 11 ± 1 | 21 ± 0 | 0 ± 1 |
| H doublet, new + old | PINC (inverse-PINN constants) | 30 ± 2 | 18 ± 2 | 47 ± 1 |
| hover mixed, new + old | inverse PINN (equation) | 23 ± 34 | 27 ± 7 | 35 ± 17 |
| hover mixed, new + old | PINC (inverse-PINN constants) | 0 ± 0 | 28 ± 4 | 47 ± 1 |
| all mixed, new + old | inverse PINN (equation) |  | 27 ± 7 | 35 ± 17 |
| all mixed, new + old | PINC (inverse-PINN constants) |  | 30 ± 5 | 58 ± 12 |
| A impulse | PINC (learns its constants) | 23 ± 6 | 25 ± 4 | 70 ± 9 |
| all mixed | PINC (learns its constants) |  | 28 ± 3 | 52 ± 4 |
| A impulse, new + old | PINC (learns its constants) | 26 ± 5 | 30 ± 3 | 89 ± 5 |
| H doublet, new + old | PINC (learns its constants) | 31 ± 3 | 17 ± 2 | 47 ± 1 |
| hover mixed, new + old | PINC (learns its constants) | 0 ± 0 | 28 ± 4 | 48 ± 1 |
| all mixed, new + old | PINC (learns its constants) |  | 32 ± 7 | 68 ± 8 |
| all mixed | PINC (output-error constants) |  | 40 ± 3 |  |
| A impulse, new + old | plain NN | 12 ± 7 | 25 ± 5 | 81 ± 13 |
| A impulse, new + old | PINC (output-error constants) | 24 ± 8 | 33 ± 3 | 89 ± 5 |
| H doublet, new + old | plain NN | 15 ± 13 | 11 ± 11 | 51 ± 10 |
| H doublet, new + old | PINC (output-error constants) | 31 ± 7 | 20 ± 7 | 64 ± 12 |
| hover mixed, new + old | PINC (output-error constants) | 3 ± 7 | 32 ± 3 | 56 ± 5 |
| hover mixed, new + old | plain NN | 1 ± 5 | 29 ± 7 | 57 ± 11 |
| all mixed, new + old | PINC (output-error constants) |  | 43 ± 3 | 82 ± 3 |
| all mixed, new + old | plain NN |  | 36 ± 7 | 97 ± 1 |
| old impulse | plain NN | 31 ± 5 | 29 ± 5 | 82 ± 13 |
| old impulse | PINC (output-error constants) | 42 ± 3 | 34 ± 2 | 92 ± 4 |
| A impulse | plain NN | 14 ± 9 | 21 ± 3 | 54 ± 10 |
| A impulse | PINC (output-error constants) | 23 ± 9 | 27 ± 4 | 66 ± 11 |
| old + new impulse | PINC (output-error constants) | 24 ± 8 | 33 ± 3 | 89 ± 5 |
| old + new impulse | plain NN | 12 ± 7 | 25 ± 5 | 81 ± 13 |
| A impulse | output error | 43 | 32 | 78 |
| A impulse | equation error | 29 | 25 | 78 |
| all mixed | plain NN |  | 42 ± 7 |  |
| H doublet, new + old | output error | 29 | 17 | 55 |
| H doublet, new + old | equation error | 25 | 17 | 42 |
| old impulse | output error | 52 | 32 | 81 |
| old impulse | equation error | 44 | 25 | 80 |
| old impulse | transient-response analysis (hand) | 43 | 25 | 72 |
| A impulse | transient-response analysis (hand) | 38 | 28 | 76 |
| old + new impulse | output error | 43 | 33 | 81 |
| old + new impulse | equation error | 28 | 25 | 80 |
| old + new impulse | transient-response analysis (hand) | 30 | 26 | 73 |
| A impulse, new + old | output error | 43 | 33 | 81 |
| A impulse, new + old | equation error | 28 | 25 | 80 |
| A impulse, new + old | transient-response analysis (hand) | 30 | 26 | 73 |
| all mixed | output error |  | 53 | 80 |
| all mixed | equation error |  | 13 | 26 |
| all mixed | M1 ANT-X constants |  | 0 | 0 |
| all mixed, new + old | output error |  | 52 | 80 |
| all mixed, new + old | equation error |  | 15 | 40 |
| hover mixed, new + old | output error | 89 | 53 | 80 |
| hover mixed, new + old | equation error | 0 | 14 | 32 |

### 2-DOF pitch

| train | model | other input types | V flights | old held-out |
|---|---|---|---|---|
| D attitude doublet, new + old | inverse PINN (equation) | 13 ± 6 | 15 ± 8 | 31 ± 2 |
| D attitude doublet, new + old | PINC (inverse-PINN constants) | 31 ± 9 | 28 ± 9 | 38 ± 15 |
| E position steps, new + old | inverse PINN (equation) | 31 ± 3 | 48 ± 4 | 37 ± 6 |
| E position steps, new + old | PINC (inverse-PINN constants) | 32 ± 11 | 55 ± 13 | 4 ± 6 |
| G velocity doublet, new + old | inverse PINN (equation) | 0 ± 0 | 7 ± 6 | 19 ± 12 |
| G velocity doublet, new + old | PINC (inverse-PINN constants) | 31 ± 8 | 51 ± 5 | 32 ± 8 |
| all mixed, new + old | inverse PINN (equation) |  | 10 ± 7 | 15 ± 13 |
| all mixed, new + old | PINC (inverse-PINN constants) |  | 44 ± 9 | 36 ± 21 |
| all mixed | inverse PINN (equation) |  | 40 ± 1 | 13 ± 3 |
| all mixed | PINC (inverse-PINN constants) |  | 46 ± 5 | 2 ± 5 |
| all mixed | PINC (learns its constants) |  | 42 ± 7 | 0 ± 0 |
| D attitude doublet, new + old | PINC (learns its constants) | 42 ± 14 | 50 ± 15 | 52 ± 16 |
| E position steps, new + old | PINC (learns its constants) | 38 ± 13 | 64 ± 10 | 0 ± 0 |
| G velocity doublet, new + old | PINC (learns its constants) | 35 ± 6 | 63 ± 2 | 19 ± 10 |
| all mixed, new + old | PINC (learns its constants) |  | 48 ± 10 | 36 ± 21 |
| D attitude doublet, new + old | PINC (output-error constants) | 35 ± 9 | 44 ± 12 | 22 ± 13 |
| D attitude doublet, new + old | plain NN | 20 ± 17 | 33 ± 18 | 33 ± 15 |
| E position steps, new + old | output error | 17 | 45 | 38 |
| E position steps, new + old | equation error | 0 | 18 | 0 |
| E position steps, new + old | PINC (output-error constants) | 10 ± 5 | 39 ± 6 | 26 ± 10 |
| E position steps, new + old | plain NN | 51 ± 7 | 60 ± 13 | 41 ± 25 |
| G velocity doublet, new + old | plain NN | 41 ± 6 | 55 ± 5 | 79 ± 6 |
| G velocity doublet, new + old | PINC (output-error constants) | 34 ± 4 | 48 ± 4 | 49 ± 6 |
| all mixed, new + old | plain NN |  | 52 ± 12 | 55 ± 11 |
| all mixed, new + old | PINC (output-error constants) |  | 51 ± 11 | 18 ± 19 |
| all mixed | PINC (output-error constants) |  | 46 ± 6 |  |
| all mixed | plain NN |  | 34 ± 10 |  |
| D attitude doublet, new + old | output error | 23 | 30 | 30 |
| D attitude doublet, new + old | equation error | 0 | 0 | 0 |
| all mixed | output error |  | 54 | 39 |
| all mixed | equation error |  | 12 | 0 |
| all mixed, new + old | output error |  | 47 | 36 |
| all mixed, new + old | equation error |  | 7 | 0 |
| G velocity doublet, new + old | output error | 35 | 48 | 42 |
| G velocity doublet, new + old | equation error | 0 | 0 | 0 |

### 2-DOF cart

| train | model | other input types | V flights | old held-out |
|---|---|---|---|---|
| all mixed | inverse PINN (equation) |  | 57 ± 0 | 92 ± 0 |
| all mixed | PINC (inverse-PINN constants) |  | 57 ± 1 | 90 ± 1 |
| D attitude doublet, new + old | inverse PINN (equation) | 42 ± 1 | 55 ± 1 | 91 ± 1 |
| D attitude doublet, new + old | PINC (inverse-PINN constants) | 58 ± 6 | 56 ± 6 | 92 ± 11 |
| E position steps, new + old | inverse PINN (equation) | 64 ± 0 | 57 ± 0 | 93 ± 0 |
| E position steps, new + old | PINC (inverse-PINN constants) | 56 ± 5 | 56 ± 1 | 76 ± 6 |
| G velocity doublet, new + old | inverse PINN (equation) | 50 ± 1 | 57 ± 0 | 93 ± 1 |
| G velocity doublet, new + old | PINC (inverse-PINN constants) | 56 ± 3 | 60 ± 1 | 93 ± 2 |
| all mixed, new + old | inverse PINN (equation) |  | 57 ± 0 | 93 ± 0 |
| all mixed, new + old | PINC (inverse-PINN constants) |  | 58 ± 0 | 93 ± 1 |
| all mixed | PINC (learns its constants) |  | 57 ± 1 | 89 ± 1 |
| D attitude doublet, new + old | PINC (learns its constants) | 61 ± 3 | 58 ± 1 | 93 ± 2 |
| E position steps, new + old | PINC (learns its constants) | 50 ± 4 | 55 ± 1 | 72 ± 6 |
| G velocity doublet, new + old | PINC (learns its constants) | 56 ± 4 | 59 ± 1 | 90 ± 3 |
| all mixed, new + old | PINC (learns its constants) |  | 59 ± 0 | 93 ± 1 |
| D attitude doublet, new + old | plain NN | 37 ± 11 | 53 ± 7 | 69 ± 18 |
| D attitude doublet, new + old | PINC (output-error constants) | 59 ± 2 | 57 ± 1 | 93 ± 4 |
| E position steps, new + old | PINC (output-error constants) | 57 ± 5 | 56 ± 1 | 77 ± 5 |
| E position steps, new + old | plain NN | 32 ± 15 | 49 ± 9 | 60 ± 19 |
| G velocity doublet, new + old | PINC (output-error constants) | 56 ± 3 | 60 ± 1 | 91 ± 2 |
| G velocity doublet, new + old | plain NN | 4 ± 6 | 6 ± 7 | 41 ± 21 |
| all mixed, new + old | PINC (output-error constants) |  | 58 ± 0 | 93 ± 1 |
| all mixed, new + old | plain NN |  | 58 ± 1 | 91 ± 3 |
| old cart | plain NN | 14 ± 16 | 11 ± 13 | 52 ± 16 |
| old cart | PINC (output-error constants) | 63 ± 6 | 60 ± 0 | 93 ± 1 |
| all mixed | plain NN |  | 54 ± 3 | 84 ± 5 |
| all mixed | PINC (output-error constants) |  | 56 ± 1 | 88 ± 1 |
| old + new (all mixed) | PINC (output-error constants) |  | 58 ± 0 | 93 ± 1 |
| old + new (all mixed) | plain NN |  | 57 ± 1 | 89 ± 4 |
| D attitude doublet, new + old | output error | 54 | 57 | 95 |
| D attitude doublet, new + old | equation error | 48 | 49 | 84 |
| old cart | output error | 70 | 57 | 91 |
| old cart | equation error | 47 | 51 | 83 |
| all mixed | output error |  | 56 | 87 |
| all mixed | equation error |  | 54 | 85 |
| all mixed, new + old | output error |  | 57 | 90 |
| all mixed, new + old | equation error |  | 53 | 85 |
| old + new (all mixed) | output error |  | 57 | 90 |
| old + new (all mixed) | equation error |  | 53 | 85 |
| G velocity doublet, new + old | output error | 60 | 57 | 87 |
| G velocity doublet, new + old | equation error | 39 | 47 | 79 |
| E position steps, new + old | output error | 62 | 56 | 85 |
| E position steps, new + old | equation error | 71 | 53 | 86 |

## 7. Extra measurement noise on the training data (all mixed; tested on clean flights)

### 1-DOF pitch: VAF on V flights

| model | noise 0 % | noise 5 % | noise 20 % |
|---|---|---|---|
| inverse PINN (equation) | 27 ± 7 | 28 ± 8 | 26 ± 6 |
| PINC (output-error constants) | 40 ± 3 | 44 ± 4 | 52 ± 4 |
| plain NN | 42 ± 7 | 48 ± 8 | 36 ± 6 |
| output error | 53 | 53 ± 0 | 53 ± 1 |

### 1-DOF pitch: constants vs noise

| setting | model | k | cd | mu | b |
|---|---|---|---|---|---|
| noise 0 % | inverse PINN (equation) | 9.46 (12%) | 2.47 (96%) | 127 (9%) | 0.385 (12%) |
| noise 0 % | output error | 16.7 | 5.67 | 129 | 0.152 |
| noise 5 % | output error | 16.8 (0%) | 5.67 (1%) | 129 (0%) | 0.153 (2%) |
| noise 5 % | inverse PINN (equation) | 9.4 (13%) | 2.8 (90%) | 125 (9%) | 0.387 (13%) |
| noise 20 % | output error | 17.2 (2%) | 5.77 (3%) | 131 (2%) | 0.156 (7%) |
| noise 20 % | inverse PINN (equation) | 9.46 (12%) | 2.41 (89%) | 127 (9%) | 0.394 (18%) |

### 2-DOF cart: VAF on V flights

| model | noise 0 % | noise 5 % | noise 20 % |
|---|---|---|---|
| inverse PINN (equation) | 57 ± 0 | 57 ± 0 | 43 ± 13 |
| PINC (output-error constants) | 56 ± 1 | 51 ± 10 | 42 ± 11 |
| plain NN | 54 ± 3 | 54 ± 7 | 38 ± 11 |
| output error | 56 | 56 ± 0 | 56 ± 1 |

### 2-DOF cart: constants vs noise

| setting | model | kbar | cbar | Fc | thb |
|---|---|---|---|---|---|
| noise 0 % | inverse PINN (equation) | 3.22 (0%) | 0.234 (2%) | 0.157 (1%) | -0.00111 (9%) |
| noise 0 % | output error | 3.23 | 0.121 | 0.161 | 0.00591 |
| noise 5 % | output error | 3.23 (1%) | 0.123 (35%) | 0.161 (2%) | 0.00598 (6%) |
| noise 5 % | inverse PINN (equation) | 3.19 (2%) | 0.272 (24%) | 0.144 (16%) | -0.00032 (1005%) |
| noise 20 % | output error | 3.28 (5%) | 0.192 (87%) | 0.156 (9%) | 0.00605 (22%) |
| noise 20 % | inverse PINN (equation) | 2.96 (12%) | 0.453 (23%) | 0.0505 (65%) | 0.00405 (123%) |

## 8. Items and re-checks (all mixed unless said)

### Item 2: inverse PINN from bad start guesses

| dof | part | train | setting | model | other input types | V flights | k | cd | mu | b |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | pitch | all mixed | start x0.1 | inverse PINN (equation) |  | 22 ± 0 | 10.3 (5%) | 0.914 (86%) | 135 (4%) | 0.42 (13%) |
| 1 | pitch | all mixed | start x10 | inverse PINN (equation) |  | 20 ± 8 | 149 (104%) | 30.2 (72%) | 103 (17%) | -0.156 (298%) |

### Item 1/2: PINC learns its constants from bad start guesses

| dof | part | train | setting | model | other input types | V flights | k | cd | mu | b |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | pitch | all mixed | start x0.1 | PINC (learns its constants) |  | 30 ± 7 | 7.4 (25%) | 0.073 (58%) | 24.1 (9%) | 0.0754 (506%) |
| 1 | pitch | all mixed | start x10 | PINC (learns its constants) |  | 10 ± 10 | 63.1 (8%) | 12.5 (18%) | 682 (1%) | 1.25 (12%) |

### Item 3: output error from 30 random starts

| dof | part | train | setting | model | other input types | V flights | k | cd | mu | b | kbar | cbar | Fc | thb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | pitch | all mixed | 30 random starts | output error, random start |  |  | 16.7 | 5.67 | 129 | 0.152 |  |  |  |  |
| 2 | pitch | all mixed | 30 random starts | output error, random start |  |  | 31.2 | 5.66 | 59.6 | 0.148 |  |  |  |  |
| 2 | cart | all mixed | 30 random starts | output error, random start |  |  |  |  |  |  | 3.23 | 0.121 | 0.161 | 0.00591 |

### Item 4: output error that also estimates the start states

| dof | part | train | setting | model | other input types | V flights | k | cd | mu | b | kbar | cbar | Fc | thb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | pitch | all mixed | start state estimated | output error, start state estimated |  | 29 | 10.2 | 1.85 | 84.9 | 0.0407 |  |  |  |  |
| 2 | pitch | all mixed | start state estimated | output error, start state estimated |  | 13 | 8.06 | 0.605 | 35.2 | -0.0019 |  |  |  |  |
| 2 | cart | all mixed | start state estimated | output error, start state estimated |  | 55 |  |  |  |  | 3.14 | 0 | 0.143 | 0.00427 |

### Item 7: inverse PINN with the gyro rate term, raw vs time-shifted

| dof | part | train | setting | model | other input types | V flights | gyro_lag_ms | k | cd | mu | b |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | pitch | all mixed | as logged | inverse PINN + gyro rate (as logged) |  | 29 ± 9 | -4 | 10.6 (17%) | 2.98 (111%) | 154 (12%) | 0.673 (15%) |
| 1 | pitch | all mixed | shifted | inverse PINN + gyro rate (shifted by -4 ms) |  | 29 ± 9 | -4 | 10.6 (17%) | 2.98 (111%) | 154 (12%) | 0.673 (15%) |
| 2 | pitch | all mixed | as logged | inverse PINN + gyro rate (as logged) |  | 45 ± 0 | -4 | 18.8 (1%) | 0.000225 (52%) | 106 (1%) | -0.333 (7%) |
| 2 | pitch | all mixed | shifted | inverse PINN + gyro rate (shifted by -4 ms) |  | 45 ± 0 | -4 | 18.8 (1%) | 0.000225 (52%) | 106 (1%) | -0.333 (7%) |

### Item 9: hidden pitch (cart x only)

| dof | part | train | setting | model | other input types | V flights | VAF_hidden_theta | kbar_fixed | k | cd | mu | b | cbar | Fc | thb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 2 | chain | all mixed | 10 s windows, 60k steps | hidden pitch, x only (10 s windows, 60k steps) |  |  | 27.7 | 3.23 | 3.86 (34%) | 16.6 (178%) | 0.00365 (110%) | -0.0294 (399%) | 0.00629 (102%) | 0 | 0.0197 (188%) |
| 2 | chain | all mixed | 5 s windows | hidden pitch, x only (5 s windows) |  |  | 14.8 | 3.23 | 51.4 (61%) | 26.5 (67%) | 2.73 (13%) | 0.0158 (220%) | 0.0101 (83%) | 0.00106 (217%) | 0.0107 (180%) |
| 2 | chain | all mixed | 5 s windows, smoothed x | hidden pitch, x only (5 s windows, smoothed x) |  |  | 14.8 | 3.23 | 49.3 (60%) | 27.2 (65%) | 2.75 (13%) | 0.0171 (188%) | 0.0106 (78%) | 0.00105 (225%) | 0.0118 (165%) |

### Item 11: controller identified from the logs (indirect approach)

| dof | part | train | setting | model | other input types | V flights | Kp | Kd | Ki | M0 | VAF_closed_loop | k | cd | mu | b |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | pitch | hover mixed | indirect | indirect (controller in the loop) |  |  | 0.336 | 0.0536 | 0.167 | -0.000902 | 77.5 | 16.4 | 0 | 734 | 1.24 |
| 1 | pitch | hover mixed | indirect | direct output error (input M) |  |  | 0.336 | 0.0536 | 0.167 | -0.000902 | 48 | 16.8 | 5.73 | 130 | 0.149 |

### Item 12: accelerometer in the inverse PINN (cart)

| dof | part | train | setting | model | other input types | V flights | kbar | cbar | Fc | thb |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | cart | all mixed | x + accelerometer | inverse PINN + accelerometer |  | 57 ± 0 | 3.95 (0%) | 0.69 (0%) | 0.118 (0%) | 0.00328 (1%) |

### Item 12: accelerometer in output error (cart)

| dof | part | train | setting | model | other input types | V flights | kbar | cbar | Fc | thb |
|---|---|---|---|---|---|---|---|---|---|---|
| 2 | cart | all mixed | x + accelerometer | output error, x + accelerometer |  | 56 | 3.24 | 0.131 | 0.16 | 0.00591 |

### PINC on the no-spring (hover) equation

| dof | part | train | setting | model | other input types | V flights | k | cd | mu | b |
|---|---|---|---|---|---|---|---|---|---|---|
| 1 | pitch | A impulse | 4b no spring + 20 ms delay | PINC (output-error constants) [4b no spring + 20 ms delay] | 6 ± 10 | 23 ± 6 | 0 | 15.7 (0%) | 164 (0%) | -0.342 (0%) |
| 1 | pitch | B steps | 4b no spring + 20 ms delay | PINC (output-error constants) [4b no spring + 20 ms delay] | 16 ± 8 | 35 ± 6 | 0 | 27.1 (0%) | 0 | 0.026 (0%) |
| 1 | pitch | C chirp | 4b no spring + 20 ms delay | PINC (output-error constants) [4b no spring + 20 ms delay] | 35 ± 13 | 32 ± 12 | 0 | 10.9 (0%) | 181 (0%) | 0.828 (0%) |
| 1 | pitch | H doublet | 4b no spring + 20 ms delay | PINC (output-error constants) [4b no spring + 20 ms delay] | 35 ± 11 | 29 ± 8 | 0 | 60 (0%) | 162 (0%) | -0.18 (0%) |
| 1 | pitch | all mixed | 4b no spring + 20 ms delay | PINC (output-error constants) [4b no spring + 20 ms delay] |  | 34 ± 10 | 0 | 27.4 (0%) | 88.9 (0%) | 0.355 (0%) |
| 1 | pitch | hover mixed | 4b no spring + 20 ms delay | PINC (output-error constants) [4b no spring + 20 ms delay] | 49 ± 16 | 35 ± 8 | 0 | 33.3 (0%) | 71.6 (0%) | 0.374 (0%) |

### Re-check: masking jumps, w_data 30 / 300 / 30000 (3000 = default)

| dof | part | train | setting | model | other input types | V flights | k | cd | mu | b | kbar | cbar | Fc | thb |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| 1 | pitch | all mixed | mask | inverse PINN (mask on) |  | 30 ± 1 | 7.49 (2%) | 5.68 (12%) | 9.83 (34%) | 0.18 (8%) |  |  |  |  |
| 1 | pitch | C chirp | mask | inverse PINN (mask on) | 28 ± 0 | 10 ± 1 | 28.1 (1%) | 0.294 (11%) | 57.1 (8%) | 0.225 (10%) |  |  |  |  |
| 1 | pitch | hover mixed | mask | inverse PINN (mask on) | 32 ± 5 | 30 ± 1 | 7.49 (2%) | 5.68 (12%) | 9.83 (34%) | 0.18 (8%) |  |  |  |  |
| 2 | cart | all mixed | mask | inverse PINN (mask on) |  | 52 ± 0 |  |  |  |  | 2.29 (1%) | 0.114 (5%) | 0.152 (1%) | 0.00475 (8%) |
| 1 | pitch | all mixed | w_data 30 | inverse PINN (w_data 30) |  | 20 ± 2 | 8.78 (3%) | 0.565 (6%) | 29.5 (23%) | -0.0764 (124%) |  |  |  |  |
| 1 | pitch | all mixed | w_data 300 | inverse PINN (w_data 300) |  | 21 ± 7 | 9.57 (4%) | 0.937 (128%) | 80.6 (4%) | 0.0207 (314%) |  |  |  |  |
| 1 | pitch | all mixed | w_data 30000 | inverse PINN (w_data 30000) |  | 30 ± 8 | 9.29 (18%) | 4.15 (66%) | 140 (13%) | 0.522 (20%) |  |  |  |  |
| 1 | pitch | C chirp | w_data 30 | inverse PINN (w_data 30) | 11 ± 2 | 0 ± 0 | 33.5 (4%) | 0.197 (19%) | 8.18 (13%) | 0.0761 (48%) |  |  |  |  |
| 1 | pitch | C chirp | w_data 300 | inverse PINN (w_data 300) | 22 ± 4 | 5 ± 2 | 30.6 (7%) | 0.352 (51%) | 32.4 (21%) | 0.172 (27%) |  |  |  |  |
| 1 | pitch | C chirp | w_data 30000 | inverse PINN (w_data 30000) | 28 ± 0 | 10 ± 0 | 27.9 (1%) | 0.254 (5%) | 56.2 (3%) | 0.189 (4%) |  |  |  |  |

### Re-check: delay x lag grid (1-DOF, all mixed)

| setting | model | V flights |
|---|---|---|
| grid delay 0 ms, lag 0 ms | inverse PINN (equation) | 26 ± 7 |
| grid delay 0 ms, lag 5 ms | inverse PINN (equation) | 24 ± 5 |
| grid delay 0 ms, lag 10 ms | inverse PINN (equation) | 24 ± 4 |
| grid delay 0 ms, lag 20 ms | inverse PINN (equation) | 22 ± 1 |
| grid delay 0 ms, lag 40 ms | inverse PINN (equation) | 21 ± 1 |
| grid delay 10 ms, lag 0 ms | inverse PINN (equation) | 22 ± 0 |
| grid delay 10 ms, lag 5 ms | inverse PINN (equation) | 22 ± 0 |
| grid delay 10 ms, lag 10 ms | inverse PINN (equation) | 22 ± 0 |
| grid delay 10 ms, lag 20 ms | inverse PINN (equation) | 22 ± 0 |
| grid delay 10 ms, lag 40 ms | inverse PINN (equation) | 22 ± 1 |
| grid delay 20 ms, lag 0 ms | inverse PINN (equation) | 27 ± 7 |
| grid delay 20 ms, lag 5 ms | inverse PINN (equation) | 26 ± 7 |
| grid delay 20 ms, lag 10 ms | inverse PINN (equation) | 24 ± 4 |
| grid delay 20 ms, lag 20 ms | inverse PINN (equation) | 25 ± 5 |
| grid delay 20 ms, lag 40 ms | inverse PINN (equation) | 22 ± 0 |
| grid delay 30 ms, lag 0 ms | inverse PINN (equation) | 22 ± 0 |
| grid delay 30 ms, lag 5 ms | inverse PINN (equation) | 23 ± 0 |
| grid delay 30 ms, lag 10 ms | inverse PINN (equation) | 23 |

### Item 7: gyro timing (ms the gyro lags the slope of the angle; per flight)

A_impulse_M005: -4.0, A_impulse_M015: -4.0, B_steps: -4.0, C_chirp_5deg: -4.0, C_chirp_10deg: -4.0, H_doublet_A003: -1.4, H_doublet_A007: -4.0, H_doublet_T02: -4.0, H_doublet_T05: -4.0, V1_impulse_M010_T03: -4.0, V1_impulse_M012: 0.0, V2_steps: -4.0, V3_chirp_long: -4.0, V4_step_chirp: -3.5, D_attdoublet_5deg_T10: -4.0, D_attdoublet_10deg_T06: -4.0, D_attdoublet_10deg_T08: -4.0, D_attdoublet_15deg_T06: -4.0, D_attdoublet_20deg_T05: -4.0, E_possteps_1: -3.7, E_possteps_2: -4.0, E_possteps_3: -4.0, F_poschirp: -4.0, G_veldoublet_015_T2: -4.0, G_veldoublet_035_T15: -4.0, V5_attdoublet_12p5deg_T07: -4.0, V6_possteps: -4.0, V7_poschirp_long: -4.0

### Residual analysis (output error, all mixed; share inside the 95 % band ~ 95 % means white)

| case | test | residual_rms | crosscorr_inside_band_pct |
|---|---|---|---|
| 1-DOF pitch | V1 impulse | 0.000314 | 33.3 |
| 1-DOF pitch | V2 steps | 0.000746 | 9.52 |
| 1-DOF pitch | V3 long chirp | 0.00302 | 4.76 |
| 1-DOF pitch | V4 step + chirp | 0.00167 | 9.52 |
| 2-DOF pitch | V5 attitude doublet | 0.00139 | 61.9 |
| 2-DOF pitch | V6 position steps | 0.00147 | 66.7 |
| 2-DOF pitch | V7 long position chirp | 0.000858 | 4.76 |
| 2-DOF cart | V5 attitude doublet | 0.000306 | 23.8 |
| 2-DOF cart | V6 position steps | 0.000226 | 23.8 |
| 2-DOF cart | V7 long position chirp | 0.00027 | 0 |

### Output-error constants of every single flight, 1-DOF pitch

| flight | fit VAF | k | cd | mu | b |
|---|---|---|---|---|---|
| H_doublet_T05 | 3 | 189 | 60 | 18.3 | 0.132 |
| V1_impulse_M010_T03 | 98 | 16.8 | 2.31 | 75 | -1.06 |
| V1_impulse_M012 | 100 | 18.8 | 3.47 | 102 | -1.59 |
| V2_steps | 94 | 11.4 | 3.15 | 152 | 0.447 |
| V3_chirp_long | 72 | 28.6 | 3.88 | 170 | 0.639 |
| V4_step_chirp | 69 | 27.7 | 3.19 | 160 | 4.72 |
| A_impulse_M005 | 97 | 19.4 | 5.35 | 80.1 | 0.388 |
| A_impulse_M015 | 98 | 16.4 | 1.9 | 75.3 | 0.631 |
| B_steps | 100 | 2.8 | 22.5 | 21.9 | 0.0198 |
| C_chirp_5deg | 57 | 48.5 | 5.18 | 141 | 0.82 |
| C_chirp_10deg | 83 | 18.8 | 1.96 | 153 | 0.444 |
| H_doublet_A003 | 47 | 25.2 | 0.468 | 25.8 | 0.0103 |
| H_doublet_A007 | 64 | 15.4 | 1.56 | 10.9 | 0.0826 |
| H_doublet_T02 | 40 | 29.8 | 1 | 48.8 | -0.0322 |

### Output-error constants of every single flight, 2-DOF pitch

| flight | fit VAF | k | cd | mu | b |
|---|---|---|---|---|---|
| G_veldoublet_015_T2 | 33 | 15.2 | 1.22 | 63 | -0.165 |
| G_veldoublet_035_T15 | 70 | 20.7 | 2.78 | 133 | -0.627 |
| V5_attdoublet_12p5deg_T07 | 79 | 19 | 0 | 102 | -0.0653 |
| V6_possteps | 93 | 39.1 | 10 | 66.7 | -0.392 |
| V7_poschirp_long | 66 | 16.9 | 0.364 | 94.1 | 0.136 |
| D_attdoublet_5deg_T10 | 56 | 21.3 | 5.76 | 39.2 | 0.227 |
| D_attdoublet_10deg_T06 | 43 | 23.9 | 0.636 | 69.6 | 0.248 |
| D_attdoublet_10deg_T08 | 62 | 16 | 5.59 | 82.2 | -0.251 |
| D_attdoublet_15deg_T06 | 67 | 20.6 | 0 | 46.7 | -0.307 |
| D_attdoublet_20deg_T05 | 55 | 16.8 | 1.06 | 74.7 | -0.383 |
| E_possteps_1 | 92 | 34.2 | 9.02 | 88.2 | 0.673 |
| E_possteps_2 | 93 | 39.5 | 10.6 | 63.9 | 0.648 |
| E_possteps_3 | 90 | 54.5 | 17.5 | 24.2 | 0.486 |
| F_poschirp | 74 | 17.3 | 0.101 | 47.1 | -0.196 |

### Output-error constants of every single flight, 2-DOF cart

| flight | fit VAF | kbar | cbar | Fc | thb |
|---|---|---|---|---|---|
| G_veldoublet_035_T15 | 100 | 3.34 | 0 | 0.163 | -0.012 |
| V5_attdoublet_12p5deg_T07 | 73 | 2.92 | 0 | 0.0938 | -0.00919 |
| V6_possteps | 98 | 2.93 | 0.491 | 0.107 | -0.00521 |
| V7_poschirp_long | 21 | 2.68 | 1.46 | 0.0117 | 0.00355 |
| D_attdoublet_5deg_T10 | 100 | 3.43 | 0.362 | 0.126 | -0.00546 |
| D_attdoublet_10deg_T06 | 100 | 3.48 | 0.00508 | 0.235 | -0.00371 |
| D_attdoublet_10deg_T08 | 100 | 3.38 | 0.0493 | 0.157 | 0.00201 |
| D_attdoublet_15deg_T06 | 96 | 2.66 | 0 | 0.0949 | 0.00563 |
| D_attdoublet_20deg_T05 | 100 | 3.09 | 0.206 | 0.116 | 0.00072 |
| E_possteps_1 | 98 | 2.83 | 0.013 | 0.176 | 0.0135 |
| E_possteps_2 | 98 | 3.27 | 0.0173 | 0.157 | 0.0165 |
| E_possteps_3 | 99 | 3.18 | 0.0911 | 0.126 | 0.00779 |
| F_poschirp | 65 | 2.82 | 1.5 | 0.0135 | 0.00188 |
| G_veldoublet_015_T2 | 98 | 2.99 | 0 | 0.125 | 0.00678 |
