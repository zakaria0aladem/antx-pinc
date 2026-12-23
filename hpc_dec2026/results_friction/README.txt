Slow-speed friction, 2-DOF flights of 23 December (logs 78, 79, 80; log 81 waits for an undamaged copy).
- Stops are real: in the 0.025 m/s ramp the raw laser and the onboard x stop at the same moments (about 17, 24, 29 and 44 s).
- Friction against speed: about 0.05-0.10 m/s^2 against the motion from 1 to 5 cm/s, scatter about 0.06. Same size as the value of the fast flights (0.103).
- Controller in the loop, setpoint in, friction fitted on two flights and scored on the third, x RMSE in mm
  (staircase / velocity doublets / ramp, mean; kbar and cbar fixed at the fast-flight values; one level offset fitted per flight, also on the scored one):
    no dry friction                 9.8 /  9.3 / 14.2   11.1
    smooth, fast-flight Fc 0.103    8.4 /  9.1 / 11.0    9.5   <- present equation, nothing refitted
    smooth, Fc fitted               8.6 / 10.6 / 11.8   10.3
    steep tanh, Fc fitted           8.7 /  8.7 / 11.8    9.7
    stiction, Fs > Fc fitted        8.8 / 10.8 / 12.1   10.6
- From the measured pitch (no controller) these flights cannot tell the models apart: 1 s error 5.5-5.8 mm for all, 5 s error 26-34 mm.
- The exact stop times are not predicted by any model.
