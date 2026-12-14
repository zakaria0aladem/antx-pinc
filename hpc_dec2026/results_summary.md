# Dec 2026 flights: train on one input type, test on the others

Free-run VAF % (pitch: 1 s windows from the measured state; cart: 5 s windows). Networks: mean ± spread (std) over seeds.
**bold** = trained on this group (training data, not a fair test). V groups are never trained on.

## 1-DOF pitch

seeds done per train set (plain NN): {'A impulse': 5, 'B steps': 5, 'C chirp': 5, 'H doublet': 5, 'all mixed': 5, 'hover mixed': 5}

### output error

| trained on | A impulse | B steps | C chirp | H doublet | V1 impulse | V2 steps | V3 long chirp | V4 step + chirp | mean of the other types + V |
|---|---|---|---|---|---|---|---|---|---|
| A impulse | **94** | 68 | 31 | 31 | 75 | 53 | 0 | 0 | 37 |
| B steps | 12 | **100** | 0 | 0 | 45 | 76 | 0 | 0 | 19 |
| C chirp | 71 | 70 | **69** | 4 | 59 | 55 | 60 | 0 | 46 |
| H doublet | 55 | 3 | 0 | **56** | 48 | 0 | 0 | 0 | 15 |
| all mixed | **89** | **94** | **49** | **21** | 84 | 83 | 43 | 0 | 53 |
| hover mixed | 89 | **94** | **49** | **21** | 84 | 83 | 45 | 0 | 60 |

### plain NN

| trained on | A impulse | B steps | C chirp | H doublet | V1 impulse | V2 steps | V3 long chirp | V4 step + chirp | mean of the other types + V |
|---|---|---|---|---|---|---|---|---|---|
| A impulse | **100 ± 0** | 18 ± 27 | 0 ± 0 | 28 ± 15 | 79 ± 3 | 7 ± 11 | 0 ± 0 | 0 ± 0 | 19 |
| B steps | 14 ± 31 | **98 ± 1** | 3 ± 4 | 12 ± 14 | 16 ± 35 | 90 ± 5 | 0 ± 0 | 0 ± 0 | 19 |
| C chirp | 27 ± 32 | 73 ± 18 | **78 ± 2** | 0 ± 0 | 21 ± 30 | 39 ± 36 | 0 ± 0 | 0 ± 0 | 23 |
| H doublet | 0 ± 0 | 17 ± 23 | 0 ± 0 | **0 ± 0** | 0 ± 0 | 53 ± 30 | 0 ± 0 | 0 ± 0 | 10 |
| all mixed | **74 ± 10** | **96 ± 1** | **76 ± 2** | **0 ± 0** | 52 ± 12 | 86 ± 5 | 39 ± 16 | 0 ± 0 | 44 |
| hover mixed | 0 ± 0 | **98 ± 1** | **77 ± 1** | **6 ± 13** | 1 ± 3 | 91 ± 5 | 17 ± 17 | 0 ± 0 | 22 |

### PINC (output-error constants)

| trained on | A impulse | B steps | C chirp | H doublet | V1 impulse | V2 steps | V3 long chirp | V4 step + chirp | mean of the other types + V |
|---|---|---|---|---|---|---|---|---|---|
| A impulse | **98 ± 0** | 39 ± 36 | 0 ± 0 | 30 ± 6 | 78 ± 1 | 25 ± 19 | 0 ± 0 | 0 ± 0 | 24 |
| B steps | 54 ± 13 | **99 ± 0** | 0 ± 0 | 6 ± 4 | 75 ± 9 | 80 ± 2 | 0 ± 0 | 0 ± 0 | 31 |
| C chirp | 56 ± 6 | 84 ± 4 | **72 ± 4** | 0 ± 0 | 48 ± 16 | 73 ± 7 | 56 ± 15 | 0 ± 0 | 45 |
| H doublet | 16 ± 16 | 66 ± 8 | 0 ± 0 | **0 ± 0** | 19 ± 21 | 73 ± 9 | 0 ± 0 | 0 ± 0 | 25 |
| all mixed | **35 ± 5** | **85 ± 2** | **67 ± 2** | **0 ± 0** | 26 ± 4 | 78 ± 4 | 62 ± 5 | 0 ± 0 | 42 |
| hover mixed | 13 ± 9 | **85 ± 3** | **67 ± 2** | **0 ± 0** | 9 ± 10 | 77 ± 6 | 58 ± 5 | 0 ± 0 | 31 |

RMSE vs horizon on the V flights (trained on all mixed, mean over V groups and seeds):

| model | 0.1s | 0.5s | 1s | 2s | 5s |
|---|---|---|---|---|---|
| output error | 1.32 | 5.10 | 6.45 | 5.70 | 5.78 |
| plain NN | 1.06 | 6.68 | 6.32 | 6.72 | 6.12 |
| PINC (output-error constants) | 0.83 | 6.56 | 7.61 | 5.90 | 5.26 |
| M1 ANT-X constants | 3.05 | 20.22 | 22.53 | 14.28 | 18.02 |

## 2-DOF pitch

seeds done per train set (plain NN): {'D attitude doublet': 5, 'E position steps': 5, 'F position chirp': 5, 'G velocity doublet': 5, 'all mixed': 5}

### output error

| trained on | D attitude doublet | E position steps | F position chirp | G velocity doublet | V5 attitude doublet | V6 position steps | V7 long position chirp | mean of the other types + V |
|---|---|---|---|---|---|---|---|---|
| D attitude doublet | **39** | 0 | 59 | 21 | 57 | 1 | 53 | 32 |
| E position steps | 15 | **91** | 12 | 25 | 25 | 92 | 21 | 32 |
| F position chirp | 19 | 0 | **74** | 0 | 71 | 0 | 47 | 23 |
| G velocity doublet | 20 | 65 | 25 | **40** | 49 | 75 | 43 | 46 |
| all mixed | **29** | **83** | **30** | **31** | 39 | 86 | 37 | 54 |

### plain NN

| trained on | D attitude doublet | E position steps | F position chirp | G velocity doublet | V5 attitude doublet | V6 position steps | V7 long position chirp | mean of the other types + V |
|---|---|---|---|---|---|---|---|---|
| D attitude doublet | **38 ± 35** | 16 ± 25 | 0 ± 0 | 18 ± 24 | 58 ± 19 | 13 ± 30 | 0 ± 0 | 18 |
| E position steps | 3 ± 5 | **53 ± 30** | 0 ± 0 | 16 ± 23 | 25 ± 28 | 57 ± 17 | 5 ± 11 | 18 |
| F position chirp | 0 ± 0 | 0 ± 0 | **6 ± 9** | 0 ± 0 | 0 ± 0 | 0 ± 0 | 26 ± 6 | 4 |
| G velocity doublet | 40 ± 12 | 43 ± 20 | 4 ± 9 | **73 ± 12** | 77 ± 11 | 59 ± 17 | 14 ± 16 | 40 |
| all mixed | **2 ± 3** | **2 ± 4** | **41 ± 10** | **32 ± 21** | 14 ± 17 | 40 ± 24 | 32 ± 15 | 29 |

### PINC (output-error constants)

| trained on | D attitude doublet | E position steps | F position chirp | G velocity doublet | V5 attitude doublet | V6 position steps | V7 long position chirp | mean of the other types + V |
|---|---|---|---|---|---|---|---|---|
| D attitude doublet | **41 ± 10** | 63 ± 8 | 31 ± 9 | 48 ± 10 | 69 ± 6 | 54 ± 14 | 53 ± 5 | 53 |
| E position steps | 0 ± 0 | **75 ± 10** | 13 ± 3 | 8 ± 9 | 2 ± 5 | 74 ± 9 | 22 ± 5 | 20 |
| F position chirp | 0 ± 0 | 0 ± 0 | **0 ± 0** | 0 ± 0 | 0 ± 0 | 0 ± 0 | 41 ± 4 | 7 |
| G velocity doublet | 0 ± 1 | 38 ± 23 | 22 ± 6 | **38 ± 12** | 49 ± 10 | 68 ± 13 | 43 ± 4 | 37 |
| all mixed | **0 ± 0** | **32 ± 2** | **38 ± 4** | **1 ± 2** | 41 ± 14 | 27 ± 6 | 61 ± 2 | 43 |

RMSE vs horizon on the V flights (trained on all mixed, mean over V groups and seeds):

| model | 0.1s | 0.5s | 1s | 2s | 5s |
|---|---|---|---|---|---|
| output error | 0.96 | 4.32 | 4.66 | 4.86 | 5.29 |
| plain NN | 0.35 | 4.04 | 7.17 | 24.41 | 157.74 |
| PINC (output-error constants) | 0.55 | 4.10 | 5.37 | 6.28 | 7.15 |

## 2-DOF cart

seeds done per train set (plain NN): {'D attitude doublet': 5, 'E position steps': 5, 'F position chirp': 5, 'G velocity doublet': 5, 'all mixed': 5}

### output error

| trained on | D attitude doublet | E position steps | F position chirp | G velocity doublet | V5 attitude doublet | V6 position steps | V7 long position chirp | mean of the other types + V |
|---|---|---|---|---|---|---|---|---|
| D attitude doublet | **99** | 73 | 0 | 87 | 74 | 97 | 0 | 55 |
| E position steps | 95 | **98** | 0 | 87 | 69 | 90 | 0 | 57 |
| F position chirp | 87 | 88 | **65** | 75 | 65 | 96 | 20 | 72 |
| G velocity doublet | 96 | 75 | 0 | **98** | 75 | 86 | 0 | 55 |
| all mixed | **97** | **97** | **0** | **93** | 73 | 96 | 0 | 56 |

### plain NN

| trained on | D attitude doublet | E position steps | F position chirp | G velocity doublet | V5 attitude doublet | V6 position steps | V7 long position chirp | mean of the other types + V |
|---|---|---|---|---|---|---|---|---|
| D attitude doublet | **94 ± 2** | 17 ± 24 | 0 ± 0 | 64 ± 36 | 18 ± 22 | 49 ± 32 | 0 ± 0 | 24 |
| E position steps | 26 ± 36 | **98 ± 1** | 0 ± 0 | 52 ± 24 | 64 ± 12 | 80 ± 10 | 0 ± 0 | 37 |
| F position chirp | 30 ± 37 | 64 ± 19 | **0 ± 0** | 39 ± 36 | 3 ± 7 | 65 ± 22 | 0 ± 0 | 33 |
| G velocity doublet | 6 ± 10 | 0 ± 0 | 0 ± 0 | **62 ± 8** | 0 ± 0 | 0 ± 0 | 0 ± 0 | 1 |
| all mixed | **96 ± 1** | **84 ± 7** | **2 ± 4** | **97 ± 1** | 79 ± 2 | 80 ± 16 | 0 ± 0 | 53 |

### PINC (output-error constants)

| trained on | D attitude doublet | E position steps | F position chirp | G velocity doublet | V5 attitude doublet | V6 position steps | V7 long position chirp | mean of the other types + V |
|---|---|---|---|---|---|---|---|---|
| D attitude doublet | **99 ± 0** | 56 ± 8 | 18 ± 6 | 91 ± 2 | 74 ± 1 | 98 ± 0 | 0 ± 0 | 56 |
| E position steps | 73 ± 6 | **90 ± 4** | 0 ± 0 | 83 ± 3 | 75 ± 2 | 81 ± 3 | 0 ± 0 | 52 |
| F position chirp | 39 ± 39 | 48 ± 44 | **46 ± 7** | 49 ± 45 | 57 ± 32 | 54 ± 49 | 0 ± 0 | 41 |
| G velocity doublet | 88 ± 3 | 67 ± 14 | 39 ± 10 | **97 ± 1** | 76 ± 2 | 96 ± 2 | 0 ± 0 | 61 |
| all mixed | **96 ± 1** | **84 ± 4** | **16 ± 6** | **96 ± 0** | 77 ± 1 | 90 ± 3 | 0 ± 0 | 56 |

RMSE vs horizon on the V flights (trained on all mixed, mean over V groups and seeds):

| model | 0.1s | 0.5s | 1s | 2s | 5s |
|---|---|---|---|---|---|
| output error | 0.14 | 0.92 | 1.97 | 4.11 | 9.88 |
| plain NN | 0.13 | 0.85 | 1.96 | 4.36 | 8.76 |
| PINC (output-error constants) | 0.14 | 0.81 | 1.71 | 3.63 | 7.53 |

## Output-error constants of every single flight, 1-DOF pitch

| flight | fit VAF | k | cd | mu | b |
|---|---|---|---|---|---|
| A_impulse_M005 | 97 | 19.4 | 5.35 | 80.1 | 0.388 |
| A_impulse_M015 | 98 | 16.4 | 1.9 | 75.3 | 0.631 |
| B_steps | 100 | 2.8 | 22.5 | 21.9 | 0.0198 |
| C_chirp_5deg | 57 | 48.5 | 5.18 | 141 | 0.82 |
| C_chirp_10deg | 83 | 18.8 | 1.96 | 153 | 0.444 |
| H_doublet_A003 | 47 | 25.2 | 0.468 | 25.8 | 0.0103 |
| H_doublet_A007 | 64 | 15.4 | 1.56 | 10.9 | 0.0826 |
| H_doublet_T02 | 40 | 29.8 | 1 | 48.8 | -0.0322 |
| H_doublet_T05 | 3 | 189 | 60 | 18.3 | 0.132 |
| V1_impulse_M010_T03 | 98 | 16.8 | 2.31 | 75 | -1.06 |
| V1_impulse_M012 | 100 | 18.8 | 3.47 | 102 | -1.59 |
| V2_steps | 94 | 11.4 | 3.15 | 152 | 0.447 |
| V3_chirp_long | 72 | 28.6 | 3.88 | 170 | 0.639 |
| V4_step_chirp | 69 | 27.7 | 3.19 | 160 | 4.72 |

Output-error constants per training set:

| trained on | k | cd | mu | b |
|---|---|---|---|---|
| A impulse | 16.7 | 2.32 | 77.5 | 0.421 |
| B steps | 2.8 | 22.5 | 21.9 | 0.0198 |
| C chirp | 26.1 | 2.65 | 137 | 0.631 |
| H doublet | 17.7 | 1.77 | 19.2 | -0.00257 |
| all mixed | 16.7 | 5.67 | 129 | 0.152 |
| hover mixed | 16.8 | 5.73 | 130 | 0.149 |

## Output-error constants of every single flight, 2-DOF pitch

| flight | fit VAF | k | cd | mu | b |
|---|---|---|---|---|---|
| D_attdoublet_5deg_T10 | 56 | 21.3 | 5.76 | 39.2 | 0.227 |
| D_attdoublet_10deg_T06 | 43 | 23.9 | 0.636 | 69.6 | 0.248 |
| D_attdoublet_10deg_T08 | 62 | 16 | 5.59 | 82.2 | -0.251 |
| D_attdoublet_15deg_T06 | 67 | 20.6 | 0 | 46.7 | -0.307 |
| D_attdoublet_20deg_T05 | 55 | 16.8 | 1.06 | 74.7 | -0.383 |
| E_possteps_1 | 92 | 34.2 | 9.02 | 88.2 | 0.673 |
| E_possteps_2 | 93 | 39.5 | 10.6 | 63.9 | 0.648 |
| E_possteps_3 | 90 | 54.5 | 17.5 | 24.2 | 0.486 |
| F_poschirp | 74 | 17.3 | 0.101 | 47.1 | -0.196 |
| G_veldoublet_015_T2 | 33 | 15.2 | 1.22 | 63 | -0.165 |
| G_veldoublet_035_T15 | 70 | 20.7 | 2.78 | 133 | -0.627 |
| V5_attdoublet_12p5deg_T07 | 79 | 19 | 0 | 102 | -0.0653 |
| V6_possteps | 93 | 39.1 | 10 | 66.7 | -0.392 |
| V7_poschirp_long | 66 | 16.9 | 0.364 | 94.1 | 0.136 |

Output-error constants per training set:

| trained on | k | cd | mu | b |
|---|---|---|---|---|
| D attitude doublet | 20.8 | 2.11 | 46.3 | 0.0429 |
| E position steps | 41.4 | 12.1 | 60.7 | 0.659 |
| F position chirp | 17.3 | 0.101 | 47.1 | -0.196 |
| G velocity doublet | 23.1 | 3.35 | 103 | -0.367 |
| all mixed | 31.2 | 5.66 | 59.6 | 0.148 |

## Output-error constants of every single flight, 2-DOF cart

| flight | fit VAF | kbar | cbar | Fc | thb |
|---|---|---|---|---|---|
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
| G_veldoublet_035_T15 | 100 | 3.34 | 0 | 0.163 | -0.012 |
| V5_attdoublet_12p5deg_T07 | 73 | 2.92 | 0 | 0.0938 | -0.00919 |
| V6_possteps | 98 | 2.93 | 0.491 | 0.107 | -0.00521 |
| V7_poschirp_long | 21 | 2.68 | 1.46 | 0.0117 | 0.00355 |

Output-error constants per training set:

| trained on | kbar | cbar | Fc | thb |
|---|---|---|---|---|
| D attitude doublet | 3 | 0.177 | 0.124 | -0.00342 |
| E position steps | 2.88 | 0.0611 | 0.161 | 0.0133 |
| F position chirp | 2.82 | 1.5 | 0.0135 | 0.00188 |
| G velocity doublet | 3.4 | 0 | 0.138 | 0.00427 |
| all mixed | 3.23 | 0.121 | 0.161 | 0.00591 |
