# Item 18: pitch constants refitted on band-passed signals. A linear equation holds for the filtered signals too, so M, pitch and
# rate go through the same zero-phase band-pass; the slow part, where the controller ties M to the motion, is removed.
# Output error on windows up to 5 s, start states estimated (b = 0: the filter removes constants). Scores: the constants on the
# unfiltered flights, in the loop and direct. The band is chosen WITHOUT the validation flights (leave-one-type-out).
import json, os, sys, time
from multiprocessing import Pool
sys.argv = [sys.argv[0], 'full']
import numpy as np
from scipy.linalg import expm
from scipy.optimize import minimize
from scipy.signal import butter, lfilter, sosfiltfilt
import dec2026_indirect as I
S = I.S
FS, DT = 50.0, S.DT
IND_C = dict(kbar=3.4387, cbar=0.3721, Fc=0.10287, thb=0.004125)
TYPES = ['attitude doublets', 'position steps', 'position chirp', 'velocity doublets']
VAL = [t for t in I.TESTS[2] if t.startswith('validation')]
BANDS = [(None, None)] + [(lo, hi) for lo in (0.3, 0.5, 1.0, 2.0, 3.0, 5.0) for hi in (4.0, 8.0, 12.0, 20.0) if hi >= 2 * lo]


def filt(p, band, cols=('th', 'q', 'Md')):
    lo, hi = band
    sos = butter(3, [lo, hi], btype='bandpass', fs=FS, output='sos')
    return {c: sosfiltfilt(sos, p[c].values) for c in cols}


def fit(tests, band, dof=2, tau=0.02, L=250):
    # output error with the start state of every window estimated. For given (k, cd) the output is linear in mu, b and the start
    # states, so these are solved by linear least squares and only (k, cd) are searched (variable projection)
    Zs, Us = [], []
    for t in tests:
        for p in I.test_tables(dof, t):
            u = p.Md.values if tau == 0.02 else np.interp(p.t.values - (tau - 0.02), p.t.values, p.Md.values)
            z = p.th.values
            if band[0] is not None:
                if len(p) < 100:
                    continue
                d = filt(p.assign(Md=u), band); z, u = d['th'], d['Md']
            for i in range(0, len(z), L):
                if len(z) - i >= 100:
                    Zs.append(z[i:i + L]), Us.append(u[i:i + L])
    n_b = 1 if band[0] is None else 0
    tot = sum(np.sum((z - (z.mean() if n_b else 0)) ** 2) for z in Zs)

    def project(a):
        k, cd = np.exp(a)
        A = np.array([[0, 1, 0], [-k, -cd, 1], [0, 0, 0]])
        E = expm(A * DT); Ad, Bd = E[:2, :2], E[:2, 2]
        den = np.array([1, -np.trace(Ad), np.linalg.det(Ad)])
        # impulse response of pitch to a unit acceleration held over one step -> filter coefficients
        h1, h2 = Bd[0], (Ad @ Bd)[0]
        num = np.array([0, h1, h2 + den[1] * h1])
        G, g, cc = np.zeros((1 + n_b, 1 + n_b)), np.zeros(1 + n_b), 0.0
        Nmax = max(map(len, Zs)); F_ = np.zeros((Nmax, 2)); s = np.eye(2)
        for i in range(Nmax):
            F_[i] = s[0]; s = Ad @ s
        for z, u in zip(Zs, Us):
            X = np.column_stack([lfilter(num, den, u)] + ([lfilter(num, den, np.ones(len(u)))] if n_b else []))
            Q, _ = np.linalg.qr(F_[:len(z)])
            X, y = X - Q @ (Q.T @ X), z - Q @ (Q.T @ z)
            G += X.T @ X; g += X.T @ y; cc += y @ y
        m = np.linalg.solve(G, g)
        if m[0] < 0:
            m[0] = 0.0
        return m, cc - 2 * m @ g + m @ G @ m

    best = None
    for k0 in (5.0, 30.0, 150.0):
        for c0 in (1.0, 6.0):
            r = minimize(lambda a: project(np.clip(a, -6, 6.5))[1] / tot, np.log([k0, c0]), method='Nelder-Mead', options=dict(xatol=1e-3, fatol=1e-7))
            if best is None or r.fun < best.fun:
                best = r
    k, cd = np.exp(np.clip(best.x, -6, 6.5)); m, _ = project(np.log([k, cd]))
    return dict(k=float(k), cd=float(cd), mu=float(m[0]), b=float(m[1]) if n_b else 0.0), float(100 * (1 - best.fun))


def loop_score(c, tests):
    rows = [r for r in I.evaluate(2, I.series_solver(c, IND_C), '', tests)]
    L = [r for r in rows if r['setup'].startswith('in')]
    return dict(loop=float(np.mean([r['VAF_pitch'] for r in L])), loop_05=float(np.mean([r['rmse_pitch_deg_0.5s'] for r in L])),
                direct_05=float(np.mean([r['rmse_pitch_deg_0.5s'] for r in rows if r['setup'].startswith('dir')])))


def job(a):
    band, train, tau = a
    c, own = fit(TYPES if train == 'all mixed' else [train], band, tau=tau)
    others = TYPES if train == 'all mixed' else [t for t in TYPES if t != train]
    return dict(band=band, train=train, tau_ms=round(1000 * tau), own=own, **c, val=loop_score(c, VAL), other_types=loop_score(c, others))


if __name__ == '__main__':
    J = [(b, t, 0.02) for t in ['all mixed'] + TYPES for b in BANDS] + [((3.0, 12.0), t, tau) for t in ['all mixed'] + TYPES for tau in (0.0, 0.01, 0.03, 0.04)]
    fn = 'results_items_18_19/results_bandpass.jsonl'
    done = {(tuple(r['band']), r['train'], r['tau_ms']) for r in map(json.loads, open(fn))} if os.path.exists(fn) else set()
    J = [j for j in J if (j[0], j[1], round(1000 * j[2])) not in done]
    with Pool(4) as p, open(fn, 'a') as f:
        for r in p.imap_unordered(job, J):
            f.write(json.dumps(r) + '\n'); f.flush()
    print('ALLDONE', len(J))
