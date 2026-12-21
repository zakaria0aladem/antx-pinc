# Convert the Dec 21 2026 ANT-X .ulg logs (large angles, added mass) -> 250 Hz csv, one file per flight, named by test.
# Run:  python scripts/convert_dec2026_logs.py <folder with the .ulg files> data/dec2026/raw
# Columns: t, theta, q, x, v, ax (cart acceleration from the accelerometer, world x), dist (laser),
#          M (front - back motor), T (mean motor), m_inj, openloop, theta_sp, x_sp, v_sp
# Also writes flights.csv (one line per flight) and params.csv (controller and filter parameters of every log).
import sys, os, numpy as np, pandas as pd
from pyulog import ULog

src, out = sys.argv[1], sys.argv[2]
os.makedirs(out, exist_ok=True)

# test name -> (log file, DOF, keep from s, keep to s, gaps to drop [(from, to)])  (from the log sheet; full names because of number clashes)
LOGS = {
    'L_steps_30':            ('log_61_2026-12-21_L_steps_30.ulg', 1, None, None, []),
    'L_chirp_15':            ('log_62_2026-12-21_L_chirp_15.ulg', 1, None, None, []),
    'L_chirp_20':            ('log_63_2026-12-21_L_chirp_20.ulg', 1, None, None, []),
    'M0_chirp_5deg':         ('log_64_2026-12-21_C_chirp_5deg_9Voff_baseline.ulg', 1, None, None, []),
    'M0_impulse_M005':       ('log_65_2026-12-21_A_impulse_M005_9Voff_baseline.ulg', 1, None, None, []),
    'M0_steps':              ('log_66_2026-12-21_B_steps_9Voff_baseline.ulg', 1, None, None, []),
    'M1_steps':              ('log_67_2026-12-21_B_steps_9Von.ulg', 1, None, None, []),
    'M1_chirp_5deg':         ('log_68_2026-12-21_C_chirp_5deg_9Von.ulg', 1, None, None, []),
    'M1_impulse_M005':       ('log_69_2026-12-21_A_impulse_M005_9Von.ulg', 1, None, None, []),
    'M1_impulse_M005_rep2':  ('log_70_2026-12-21_A_impulse_M005_9Von_rep2.ulg', 1, None, None, []),
}
PARAMS = ['IMU_GYRO_CUTOFF', 'IMU_ACCEL_CUTOFF', 'IMU_DGYRO_CUTOFF', 'FC_CUSTOM_CTRL', 'FC_M_MAX', 'FC_FZ_MAX',
          'MC_PITCH_P', 'MC_PITCHRATE_P', 'MC_PITCHRATE_I', 'MC_PITCHRATE_D', 'MPC_XY_P', 'MPC_XY_VEL_P_ACC',
          'MPC_XY_VEL_I_ACC', 'MPC_XY_VEL_D_ACC'] + [f'FC_PARAM_{i:02d}' for i in range(1, 21)]

pitch = lambda a, b, c, d: np.arcsin(np.clip(2 * (a * c - d * b), -1, 1))
rows, prow = [], []
for name, (fn, dof, t_from, t_to, gaps) in LOGS.items():
    log = ULog(os.path.join(src, fn))
    D = {d.name: d.data for d in log.data_list if d.multi_id == 0}
    att = D['vehicle_attitude']
    t0 = float(att['timestamp'][0])
    tg = np.arange(0, (float(att['timestamp'][-1]) - t0) / 1e6, 0.004)
    T_ = lambda ts: (ts.astype(np.float64) - t0) / 1e6
    I = lambda ts, v: np.interp(tg, T_(ts), v)                                                     # measured signals: linear
    Z = lambda ts, v: v[np.clip(np.searchsorted(T_(ts), tg, side='right') - 1, 0, len(v) - 1)]    # commands: zero-order hold
    th = pitch(*[att[f'q[{i}]'] for i in range(4)])
    av, ac, lp, va = D['vehicle_angular_velocity'], D['actuator_controls_0'], D['vehicle_local_position'], D['vehicle_acceleration']
    df = pd.DataFrame({'t': tg, 'theta': I(att['timestamp'], th), 'q': I(av['timestamp'], av['xyz[1]']),
                       'x': I(lp['timestamp'], lp['x']), 'v': I(lp['timestamp'], lp['vx'])})
    # accelerometer (bias-corrected, 20 Hz filtered, body frame, gravity removed by PX4? no: specific force) -> world x
    fx, fz = I(va['timestamp'], va['xyz[0]']), I(va['timestamp'], va['xyz[2]'])
    df['ax'] = np.cos(df.theta) * fx + np.sin(df.theta) * fz
    ds = D.get('distance_sensor')
    df['dist'] = Z(ds['timestamp'], ds['current_distance']) if ds is not None else np.nan
    front, back = Z(ac['timestamp'], ac['control[0]']), Z(ac['timestamp'], ac['control[1]'])
    df['M'], df['T'] = front - back, (front + back) / 2
    L = D.get('lmnf_injection')
    df['m_inj'] = Z(L['timestamp'], L['m']) if L is not None else 0.0
    df['openloop'] = Z(L['timestamp'], L['type_openloop'].astype(float)) if L is not None else 0.0
    fs = D['flight_controller_setpoint']
    df['theta_sp'] = Z(fs['timestamp'], pitch(*[fs[f'q_r[{i}]'] for i in range(4)]))
    df['x_sp'], df['v_sp'] = Z(fs['timestamp'], fs['p_r[0]']), Z(fs['timestamp'], fs['v_r[0]'])
    # SD-card write gaps: biggest time step between attitude samples
    gap = float(np.diff(T_(att['timestamp'])).max())
    keep = np.ones(len(df), bool)
    if t_from is not None: keep &= df.t >= t_from
    if t_to is not None: keep &= df.t <= t_to
    for a, b in gaps:
        keep &= ~((df.t >= a) & (df.t <= b))
    ta = T_(att['timestamp'])
    for k in np.nonzero(np.diff(ta) > 0.05)[0]:                                                      # SD write gaps > 50 ms: drop them
        keep &= ~((df.t >= ta[k]) & (df.t <= ta[k + 1]))
    df['gap'] = (~keep).astype(int)                                                                  # 1 = drop this sample
    df.to_csv(os.path.join(out, name + '.csv'), index=False, float_format='%.6g')
    fly = df['T'] > 0.2
    rows.append(dict(name=name, log=fn, dof=dof, duration_s=round(tg[-1], 1), flying_s=round(fly.sum() * 0.004, 1),
                     biggest_gap_s=round(gap, 3), theta_deg=f'{np.degrees(df.theta.min()):.1f}..{np.degrees(df.theta.max()):.1f}',
                     x_m=f'{df.x.min():.2f}..{df.x.max():.2f}', M_range=f'{df.M.min():.3f}..{df.M.max():.3f}',
                     m_inj_max=round(df.m_inj.abs().max(), 3), T_hover=round(df['T'][fly].mean(), 3) if fly.any() else 0))
    p = log.initial_parameters
    prow.append(dict(name=name, **{k: p.get(k) for k in PARAMS}))
    print(rows[-1], flush=True)
pd.DataFrame(rows).to_csv(os.path.join(out, 'flights.csv'), index=False)
pd.DataFrame(prow).to_csv(os.path.join(out, 'params.csv'), index=False)
