# Clean the flights for the mass-only / P-only run -> data/clean/1dof + data/ctrl/1dof (250 Hz)
# Run:  python clean_dec22.py <raw csv 12-21> <raw csv 12-22>   (output of scripts/convert_dec21_logs.py / convert_dec22_logs.py)
# Impulses: from 0.1 s before the controller lets go (about 0.4 s before the kick, the drone already moves then) to 5 s after
# the kick; angle measured from the flight's own rest angle (mean 10-12 s after the kick); logged motor moment M as input.
# P-only flights: motors on, 1 s after take-off to 1 s before landing; M minus its median. No angle offset is removed: without the
# integral term the drone really stops short of the setpoint.
import sys, numpy as np, pandas as pd
IMP = {'mass_off_65': (1, 'M0_impulse_M005'), 'mass_off_74': (2, 'M0_impulse_day2_rep1'), 'mass_off_75': (2, 'M0_impulse_day2_rep2'),
       'mass_on_70': (1, 'M1_impulse_M005_rep2'), 'mass_on_71': (2, 'M1_impulse_day2_rep1'), 'mass_on_72': (2, 'M1_impulse_day2_rep2'),
       'mass_on_73': (2, 'M1_impulse_day2_rep3')}
rows = []


def save(name, f, th0, M0):
    f = f[f.gap == 0].copy()
    f['seg'] = np.cumsum(np.r_[0, np.diff(f.index.values) > 1])
    f['theta'] -= th0; f['theta_sp'] -= th0; f['M'] -= M0
    f[['t', 'seg', 'theta', 'q', 'x', 'v', 'ax', 'M', 'T', 'theta_sp', 'x_sp']].to_csv(f'data/clean/1dof/{name}.csv', index=False, float_format='%.6g')
    pd.DataFrame(dict(t=f.t, ol=int('mass' in name), v_sp=0.0)).to_csv(f'data/ctrl/1dof/{name}.csv', index=False, float_format='%.6g')
    rows.append(dict(name=name, dof=1, seconds=round(len(f) * .004, 1), pieces=f.seg.nunique(), theta_offset_deg=round(np.degrees(th0), 2), M_trim=round(M0, 4)))


for name, (day, fn) in IMP.items():
    d = pd.read_csv(f'{sys.argv[day]}/{fn}.csv')
    t_free = d.t[np.nonzero(d.openloop.values)[0][0]]
    t_kick = d.t[np.nonzero(d.m_inj.values)[0][0]]
    rest = d.theta[(d.t > t_kick + 10) & (d.t < t_kick + 12)].mean()
    save(name, d[(d.t >= t_free - 0.1) & (d.t < t_kick + 5.0)], rest, 0.0)
for name, fn in {'P_steps': 'P_steps', 'P_chirp_5deg': 'P_chirp_5deg'}.items():
    d = pd.read_csv(f'{sys.argv[2]}/{fn}.csv')
    fly = np.nonzero(d['T'].values > 0.2)[0]
    f = d[(d.t >= d.t[fly[0]] + 1) & (d.t <= d.t[fly[-1]] - 1)]
    save(name, f, 0.0, f.M.median())
S = pd.read_csv('data/clean/clean_summary.csv')
S = pd.concat([S[~S.name.isin([r['name'] for r in rows])], pd.DataFrame(rows)])
S.to_csv('data/clean/clean_summary.csv', index=False)
print(pd.DataFrame(rows).to_string())
