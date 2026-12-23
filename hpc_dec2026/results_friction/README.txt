Slow-speed friction, 2-DOF flights of 23 December (logs 78, 79, 80, 82, 83; log 82 is the refly of the damaged 81).
- Stops are real: in the 0.025 m/s ramp the raw laser and the onboard x stop at the same moments (about 17, 24, 29 and 44 s).
- Friction against speed: about 0.02-0.09 m/s^2 against the motion from 1 to 5 cm/s, 0.12-0.13 above, scatter about 0.06.
  Less in the +x direction than in -x (level offset of each flight is not separated from it).
- Controller in the loop, setpoint in, friction fitted on four flights and scored on the fifth, x RMSE in mm
  (staircase / doublets 0.05 / ramp 0.025 / ramp 0.0125 / doublets 0.10, mean; kbar and cbar fixed at the fast-flight values;
  one level offset fitted per flight, also on the scored one):
    no dry friction                 9.8 / 9.3 / 14.2 / 11.0 / 13.6   11.6
    smooth, fast-flight Fc 0.103    8.4 / 9.1 / 11.0 / 10.6 /  6.4    9.1   <- present equation, nothing refitted
    smooth, Fc fitted               8.6 / 8.9 / 11.3 / 10.5 /  6.4    9.1
    steep tanh, Fc fitted (0.08)    8.7 / 7.1 / 11.4 / 10.5 /  6.2    8.8
    stiction, Fs > Fc fitted        8.8 / 7.0 / 11.4 / 10.5 /  6.4    8.8
- Dry friction is needed (better on all five flights). Its shape near v = 0 hardly matters: steep and stiction gain only on the
  0.05 m/s doublets. The stiction fit takes the smallest extra breakaway force of the search (0.03), so it is the steep model again.
- With only the first three flights stiction looked worse (10.6 against 9.5); that difference did not hold.
- The exact stop times are not predicted by any model.
