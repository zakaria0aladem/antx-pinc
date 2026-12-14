# Cut the converted Dec 2026 flights to the parts we model -> data/clean/{1dof,2dof}/<name>.csv (250 Hz)
# Rules: impulse = 0.1 s before the kick to 5 s after; hover flights = motors at flight thrust, 1 s after take-off
# to 1 s before landing, stop where |pitch| > 28 deg (end stop / tip-over); SD-card gaps split a flight into pieces (seg).
# Offsets: 1-DOF hover = median tracking error and median M; 2-DOF = pitch and M of the first 1 s of hover; impulses = rest pitch.
import sys, os, numpy as np, pandas as pd
src, out = sys.argv[1], sys.argv[2]
F = pd.read_csv(os.path.join(src, 'flights.csv'))
CUT_END = {'C_chirp_10deg': 36.0}                 # after 36 s the drone hits the end stop (not part of the chirp)
rows = []
for _, r in F.iterrows():
    d = pd.read_csv(os.path.join(src, r['name'] + '.csv'))
    if 'impulse' in r['name']:
        t_kick = d.t[np.nonzero(d.m_inj.values)[0][0]]
        keep = (d.t >= t_kick - 0.1) & (d.t < t_kick + 5.0)
        th0, M0 = d.theta[(d.t >= t_kick - 0.6) & (d.t < t_kick - 0.1)].mean(), 0.0
    else:
        fly = np.nonzero(d['T'].values > 0.2)[0]
        t_on, t_off = d.t[fly[0]] + 1.0, d.t[fly[-1]] - 1.0
        keep = (d.t >= t_on) & (d.t <= t_off)
        big = np.nonzero(keep.values & (np.abs(d.theta.values) > np.radians(28)))[0]
        if len(big): t_off = min(t_off, d.t[big[0]] - 0.3)
        if r['name'] in CUT_END: t_off = min(t_off, CUT_END[r['name']])
        keep = (d.t >= t_on) & (d.t <= t_off)
        if r.dof == 1:   # 1-DOF hover: level offset = median tracking error, trim = median M (some flights start at a held 10 deg step)
            th0, M0 = (d.theta - d.theta_sp)[keep].median(), d.M[keep].median()
        else:
            first = (d.t >= t_on) & (d.t < t_on + 1.0)
            th0, M0 = d.theta[first].mean(), d.M[first].mean()
    keep = keep & (d.gap == 0)
    f = d[keep].copy()
    f['seg'] = np.cumsum(np.r_[0, np.diff(f.index.values) > 1])     # new piece after every gap
    f['theta'] -= th0
    f['theta_sp'] -= th0
    f['M'] -= M0
    if r.dof == 2:
        still = np.abs(f.v) < 0.01                                   # 2-DOF level offset as in the report: median pitch while the cart stands still
        extra = f.theta[still].median() if still.any() else 0.0
        f['theta'] -= extra
        f['theta_sp'] -= extra
        th0 += extra
    f = f[['t', 'seg', 'theta', 'q', 'x', 'v', 'ax', 'M', 'T', 'theta_sp', 'x_sp']]
    os.makedirs(os.path.join(out, f'{r.dof}dof'), exist_ok=True)
    f.to_csv(os.path.join(out, f'{r.dof}dof', r['name'] + '.csv'), index=False, float_format='%.6g')
    rows.append(dict(name=r['name'], dof=r.dof, seconds=round(len(f) * 0.004, 1), pieces=f.seg.nunique(),
                     theta_offset_deg=round(np.degrees(th0), 2), M_trim=round(M0, 4)))
S = pd.DataFrame(rows)
S.to_csv(os.path.join(out, 'clean_summary.csv'), index=False)
print(S.to_string())
