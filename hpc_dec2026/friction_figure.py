# Figure for idea 12: slow position ramp (raw laser, onboard x, model in the loop) and friction against speed
import json, sys
import numpy as np, pandas as pd, matplotlib; matplotlib.use('Agg'); import matplotlib.pyplot as plt
import friction_slow as S
d = S.load('W_posramp_slow'); r = d[d.new]
R = [q for q in json.load(open('results_friction/friction_loop.json')) if q['test'] == S.N['W_posramp_slow']]
f, ax = plt.subplots(1, 2, figsize=(12, 4.2))
ax[0].plot(r.t, 100 * r.laser, '.', ms=3, color='0.7', label='raw laser'); ax[0].plot(d.t, 100 * d.x, 'k', lw=1.4, label='onboard x'); ax[0].plot(d.t, 100 * d.x_sp, 'k--', lw=.8, label='setpoint')
for q, c, l in ((R[3], 'tab:blue', 'model, friction of the fast flights'), (R[0], 'tab:red', 'model, fitted stiction')):
    for i, k in enumerate(q['traces']): ax[0].plot(k['t'], 100 * np.array(k['model']), c, lw=1.3, label=l if i == 0 else None)
ax[0].set(xlabel='time [s]', ylabel='x [cm]', title='Position ramp, 0.025 m/s'); ax[0].legend(frameon=False, fontsize=8)
F = pd.read_csv('results_friction/friction_points.csv'); b = np.array([-.05, -.03, -.02, -.01, -.005, .005, .01, .02, .03, .05])
g = F.groupby(pd.cut(F.v, b), observed=True).agg(v=('v', 'mean'), m=('friction', 'mean'), s=('friction', 'std'))
v = np.linspace(-.05, .05, 400)
ax[1].errorbar(100 * g.v, g.m, g.s, fmt='ko', capsize=3, label='measured (mean, standard deviation)')
ax[1].plot(100 * v, S.CBAR * v + S.FC * np.tanh(v / .01), 'tab:blue', label='present equation'); ax[1].axhline(0, color='0.8', lw=.6)
ax[1].set(xlabel='speed [cm/s]', ylabel='friction [m/s²]', title='Friction at slow speed'); ax[1].legend(frameon=False, fontsize=8)
for a in ax: a.spines[['top', 'right']].set_visible(False)
f.tight_layout(); f.savefig('results_friction/friction_slow.png', dpi=170)
