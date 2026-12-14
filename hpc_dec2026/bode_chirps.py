# Frequency response M -> pitch from the 1-DOF chirp flights (closed loop, so the pitch setpoint is used as the
# outside signal: H = S(setpoint, pitch) / S(setpoint, M)); only frequencies where M follows the setpoint (coherence > 0.8)
# Compared with the equation theta'' = -cd q - k theta + mu M(t - 20 ms) for output-error constants of three training sets.
import sys
sys.argv = ['x', 'core']
import numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy import signal
import dec2026_study as S

fig, (a1, a2) = plt.subplots(2, 1, figsize=(8, 6.5), sharex=True)
for n, mk in [('C_chirp_5deg', 'o'), ('C_chirp_10deg', 's'), ('V3_chirp_long', '^')]:
    f = pd.read_csv(f'data/clean/1dof/{n}.csv')
    g = max((g for _, g in f.groupby('seg')), key=len)
    M, th, r = [g[c].values - g[c].mean() for c in ('M', 'theta', 'theta_sp')]
    kw = dict(fs=250, nperseg=1024)
    fr, Prm = signal.csd(r, M, **kw); _, Prt = signal.csd(r, th, **kw)
    _, Prr = signal.welch(r, **kw); _, Pmm = signal.welch(M, **kw)
    H, coh = Prt / Prm, np.abs(Prm)**2 / (Prr * Pmm)
    ok = (coh > 0.8) & (fr > 0.2) & (fr < 6)
    a1.semilogx(fr[ok], 20 * np.log10(np.abs(H[ok])), mk, ms=4, mfc='none', color='k', label=f'measured, {n}')
    a2.semilogx(fr[ok], np.degrees(np.unwrap(np.angle(H[ok]))) % 360 - 360, mk, ms=4, mfc='none', color='k')
fq = np.logspace(np.log10(0.2), np.log10(6), 300)
s = 2j * np.pi * fq
rows = []
for train, col in [('A impulse', 'tab:blue'), ('C chirp', 'tab:orange'), ('all mixed', 'tab:green')]:
    c = S.output_error(1, 'pitch', train)
    Hm = c['mu'] * np.exp(-s * S.TAU) / (s**2 + c['cd'] * s + c['k'])
    a1.semilogx(fq, 20 * np.log10(np.abs(Hm)), color=col, label=f'equation, output error on {train}')
    a2.semilogx(fq, np.degrees(np.unwrap(np.angle(Hm))), color=col)
    rows.append(dict(train=train, **{k: round(v, 3) for k, v in c.items()}))
a1.set_ylabel('gain (dB, rad per unit M)'); a2.set_ylabel('phase (deg)'); a2.set_xlabel('frequency (Hz)')
a1.legend(fontsize=7); a1.grid(True, which='both', alpha=.3); a2.grid(True, which='both', alpha=.3)
a1.set_title('1-DOF hover: M to pitch, measured from the chirps vs the equation')
plt.tight_layout(); plt.savefig('figures/bode_1dof_chirps.png', dpi=150)
print(pd.DataFrame(rows).to_string())
