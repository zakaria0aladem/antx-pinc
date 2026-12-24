# Why is the direct motor gain mu low? The 18 December direct fit (output error on pitch, 1 s windows, 50 Hz, M felt 20 ms later, one push b)
# repeated exactly, then changed one thing at a time: pitch friction, one push per flight, pitch rate in the error, 0.5 s windows.
# Run:  python gain_bias_check.py
import json, sys
sys.argv = [sys.argv[0]]
import numpy as np, pandas as pd
from multiprocessing import Pool
from numba import njit
from scipy.optimize import least_squares
import dec2026_extra as E
S = E.S
SETS = {'1-DOF doublets, controller off': (1, 'H doublet'), '1-DOF doublets, all windows': (1, 'H doublet'), '1-DOF steps': (1, 'B steps'), '1-DOF chirps': (1, 'C chirp'),
        '2-DOF attitude doublets': (2, 'D attitude doublet'), '2-DOF position steps': (2, 'E position steps'),
        '2-DOF position chirp': (2, 'F position chirp'), '2-DOF velocity doublets': (2, 'G velocity doublet')}
#        friction, push per flight, rate in the error, window (steps of 0.02 s)
CASES = {'report': (0, 0, 0, 50), '+ friction': (1, 0, 0, 50), '+ push per flight': (0, 1, 0, 50), '+ friction + push per flight': (1, 1, 0, 50),
         '+ rate': (0, 0, 1, 50), '+ friction + push + rate': (1, 1, 1, 50), 'all, 0.5 s windows': (1, 1, 1, 25)}


@njit(cache=True)
def sim(k, cd, mu, Fp, b, th0, q0, U):
    TH, Q = np.empty_like(U), np.empty_like(U); h = 0.005
    acc = lambda z, v, u, b_: -cd * v - k * z + mu * u + b_ - Fp * np.tanh(v / 0.1)
    for j in range(U.shape[0]):
        z, v = th0[j], q0[j]
        for i in range(U.shape[1]):
            TH[j, i], Q[j, i] = z, v; u = U[j, i]
            for _ in range(4):
                a1 = acc(z, v, u, b[j]); a2 = acc(z + h / 2 * v, v + h / 2 * a1, u, b[j])
                a3 = acc(z + h / 2 * (v + h / 2 * a1), v + h / 2 * a2, u, b[j]); a4 = acc(z + h * (v + h / 2 * a2), v + h * a3, u, b[j])
                z, v = z + h * (v + h / 6 * (a1 + a2 + a3)), v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
    return TH, Q


def data(name, L):                                                         # g = flight number
    dof, grp = SETS[name]; W, g = [], []
    for i, n in enumerate(S.GROUPS[dof][grp]):
        P = [p.copy() for p in E.flight(dof, n)]
        if 'controller off' in name:                                       # keep only the parts where M is injected and the controller is off
            f, c = pd.read_csv(f'{S.DATA}{dof}dof/{n}.csv'), pd.read_csv(f'data/ctrl/{dof}dof/{n}.csv')
            ol = np.interp(f.t, c.t, c.ol); G = [k for _, k in f.assign(ol=ol).groupby('seg') if len(k) >= 250]
            P = [q[m] for p, k in zip(P, G) for o in [k.ol.values[:len(k) // 5 * 5:5] > .99] for r in [np.cumsum(np.r_[0, np.diff(o.astype(int)) != 0])]
                 for m in [(r == j) & o for j in np.unique(r)] for q in [p] if m.sum() >= 50]
        w = [p.iloc[j:j + L] for p in P for j in range(0, len(p) - L + 1, L)]; W += w; g += [i] * len(w)
    return [E.col(W, c) for c in ('th', 'q', 'Md')] + [np.unique(g, return_inverse=True)[1]]


def fit(D, fric, own, rate, fixed_mu=None, starts=((16, 1, 150, 0.1), (20, 6, 220, .5), (10, 3, 60, .1))):
    TH, Q, U, g = D; nb = g.max() + 1 if own else 1; g = g if own else 0 * g
    s = np.r_[10, 3, 100, 1, np.ones(nb)]
    lo, hi = np.r_[0, 0, 0, 0, -50 * np.ones(nb)] / s, np.r_[400, 60, 3000, 20 if fric else 1e-9, 50 * np.ones(nb)] / s
    if fixed_mu: lo[2], hi[2] = fixed_mu / 100 - 1e-9, fixed_mu / 100 + 1e-9
    def res(y):
        p = y * s; A, B = sim(p[0], p[1], p[2], p[3], p[4:][g], TH[:, 0], Q[:, 0], U)
        r = ((A - TH) / TH.std()).ravel()
        return np.r_[r, ((B - Q) / Q.std()).ravel()] if rate else r
    r = min((least_squares(res, np.clip(np.r_[a, np.zeros(nb)] / s, lo + 1e-12, hi - 1e-12), bounds=(lo, hi)) for a in starts), key=lambda r: r.cost)
    p = r.x * s; A, _ = sim(p[0], p[1], p[2], p[3], p[4:][g], TH[:, 0], Q[:, 0], U)
    return dict(k=p[0], cd=p[1], mu=p[2], Fp=p[3], cost=2 * r.cost / res(r.x).size, rmse_deg=float(np.degrees(np.sqrt(np.mean((A - TH) ** 2)))),
                vaf=float(100 * (1 - np.var(A - TH) / np.var(TH))), mu_sd=float(100 * np.sqrt(np.linalg.pinv(r.jac.T @ r.jac)[2, 2] * 2 * r.cost / r.fun.size)))


def job(a):
    kind, name, case = a
    if kind == 'direct':
        f, o, q, L = CASES[case]; r = fit(data(name, L), f, o, q)
    elif kind == 'profile':                                                # best error for a given mu (friction, push per flight)
        r = fit(data(name, 50), 1, 1, 0, fixed_mu=case, starts=((16, 1, 150, .1), (30, 6, 150, .5)))
    else:                                                                  # indirect fit of the report, with friction added to the pitch equation
        dof, grp = SETS[name]; tabs = E.tables(dof, [grp]); ws = E.wins(tabs); y = np.concatenate([w.th.values for w in ws]); g, _ = E.fit_controller(tabs, 'att')
        acc = lambda z, v, u, k, cd, mu, b, Fp: -cd * v - k * z + mu * u + b - Fp * np.tanh(v / 0.1)
        fr = case == '+ friction'
        s = np.array([10, 3, 100, 1, 1.]); hi = np.array([400, 60, 3000, 50, 20 if fr else 1e-9]); lo = np.array([0, 0, 0, -50, 0.])
        def res(p):
            c = dict(zip(('k', 'cd', 'mu', 'b', 'Fp'), p * s)); return E.play(E.run_loop, ws, 'att', g, lambda z, v, u, ub: S.solver_step(z, v, u, acc, c))[0].ravel() - y
        o = least_squares(res, np.array([16, 1, 150, 0, .2 if fr else 5e-10]) / s, bounds=(lo / s, hi / s), max_nfev=40); p = o.x * s
        r = dict(k=p[0], cd=p[1], mu=p[2], Fp=p[4], vaf=float(100 * (1 - np.var(o.fun) / np.var(y))))
    return dict(kind=kind, set=name, case=case, **{k: float(v) for k, v in r.items()})


if __name__ == '__main__':
    J = [('direct', n, c) for n in SETS for c in CASES] + [('profile', n, m) for n in ('2-DOF position chirp', '2-DOF attitude doublets') for m in (25, 50, 100, 150, 200, 250)]
    J += [('indirect', n, c) for n in ('1-DOF steps', '1-DOF chirps', '2-DOF attitude doublets') for c in ('report', '+ friction')]
    with Pool(4) as p, open('results_gain_bias/results_gain_bias.jsonl', 'w') as f:
        for r in p.imap(job, J, chunksize=1):
            f.write(json.dumps(r) + '\n'); f.flush()
            print(f"{r['kind']:8s} {r['set']:31s} {str(r['case']):30s}", ' '.join(f'{k} {v:.3g}' for k, v in r.items() if k not in ('kind', 'set', 'case')), flush=True)
