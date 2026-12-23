# Idea 12: slow-speed friction from the Dec 23 2-DOF flights (staircase of 2 cm steps, slow and very slow position ramps, 0.05 m/s doublets)
# Run:  python friction_slow.py <raw csv 12-23>   (output of scripts/convert_dec23_logs.py)
# 1. is the stop-and-go motion in the raw laser too, or only in the onboard x estimate
# 2. friction acceleration against speed:  F(v) = -(v' + kbar (theta - th_b)),  v and v' from the laser itself
# 3. friction models fitted with output error on x (measured pitch in, 5 s windows), scored on the flight left out
import json, sys
from numba import njit
import numpy as np, pandas as pd
from multiprocessing import Pool
from scipy.optimize import least_squares
RAW = sys.argv[1]
N = {'W_stepstair': 'staircase, 2 cm steps', 'W_veldoublet_005': 'velocity doublets, 0.05 m/s', 'W_posramp_slow': 'position ramp, 0.025 m/s',
     }                                         # W_posramp_vslow (log 81) left out: the uploaded file is damaged
KBAR, CBAR, FC = 3.4387, 0.3721, 0.10287       # all mixed, earlier fast flights
DT = 0.004


def load(n):
    d = pd.read_csv(f'{RAW}/{n}.csv')
    fly = np.nonzero(d['T'].values > 0.2)[0]
    d = d[(d.t >= d.t[fly[0]] + 1) & (d.t <= d.t[fly[-1]] - 1)].copy()
    new = np.r_[True, np.diff(d.dist.values) != 0]                       # new laser reading (about 17 per second)
    d['laser'] = d.dist - np.median(d.dist - d.x)
    d['new'] = new & (d.gap == 0)
    d['theta'] -= d.theta[np.abs(d.v) < 0.01].median()                   # level offset, same rule as the other 2-DOF flights
    d['seg'] = np.cumsum(np.r_[0, np.diff(d.gap.values) != 0])
    return d[d.gap == 0].reset_index(drop=True)


def local_fit(t, y, tc, half, deg=2):                                     # value, speed, acceleration from a local polynomial
    out = np.full((len(tc), 3), np.nan)
    for i, c in enumerate(tc):
        m = np.abs(t - c) <= half
        if m.sum() >= 8:
            p = np.polyfit(t[m] - c, y[m], deg)
            out[i] = p[-1], p[-2], 2 * p[-3]
    return out


def windows(d, L=1250):
    W = []
    for _, p in d.groupby('seg'):
        for i in range(0, len(p) - L + 1, L):
            W.append(p.iloc[i:i + L])
    return W


MODELS = {'no dry friction': ['kbar', 'cbar', 'thb'], 'smooth (now), Fc tanh(v/0.01)': ['kbar', 'cbar', 'thb', 'Fc'],
          'steep, Fc tanh(v/0.002)': ['kbar', 'cbar', 'thb', 'Fc'], 'stiction, Fs > Fc': ['kbar', 'cbar', 'thb', 'Fc', 'dF', 'vs']}
P0 = dict(kbar=3.4, cbar=0.4, thb=0.0, Fc=0.1, dF=0.05, vs=0.02)
LB = dict(kbar=0, cbar=0, thb=-0.1, Fc=0, dF=0, vs=0.003); UB = dict(kbar=20, cbar=10, thb=0.1, Fc=1, dF=1, vs=0.2)


@njit(cache=True)
def sim(kbar, cbar, thb, Fc, dF, vs, v0, th, x0, vi):
    X = np.empty_like(th)
    for j in range(th.shape[0]):
        x, v = x0[j], vi[j]
        for i in range(th.shape[1]):
            X[j, i] = x
            a = -kbar * (th[j, i] - thb) - cbar * v
            w = v + DT * a                                                 # friction taken at the new speed (Newton steps): stays stable for a steep curve
            for _ in range(8):
                f = np.tanh(w / v0); A = Fc + dF * np.exp(-(w / vs) ** 2)
                w -= (w - v - DT * a + DT * A * f) / (1 + DT * A * (1 - f * f) / v0)
            x, v = x + DT * w, w
    return X


def simulate(P, v0, th, x0, vi):
    return sim(P['kbar'], P['cbar'], P['thb'], P.get('Fc', 0.0), P.get('dF', 0.0), P.get('vs', 1.0), v0, th, x0, vi)


def fit(a):
    model, train, test, fixed = a
    D = {n: windows(load(n)) for n in N}
    v0 = 0.01 if 'smooth' in model else 0.002
    names = MODELS[model]
    arr = lambda W, c: np.array([w[c].values for w in W])
    W = [w for n in train for w in D[n]]; th, x = arr(W, 'theta'), arr(W, 'x'); vm = arr(W, 'v')[:, 0]
    def free(P, th, x, v1):                                                # windows start at the measured x and speed
        return simulate(P, v0, th, x[:, 0], v1)
    def res(z):
        return ((free(dict(zip(names, z)), th, x, vm) - x)[:, ::25] / 0.01).ravel()
    if fixed:
        P = dict(kbar=KBAR, cbar=CBAR, thb=0.0, Fc=FC)
    else:
        best = None
        for s in (0, 1):
            z0 = [P0[k] * (1 if s == 0 or k == 'thb' else 2.5) for k in names]
            r = least_squares(res, z0, bounds=([LB[k] for k in names], [UB[k] for k in names]), x_scale=[max(abs(P0[k]), 0.01) for k in names], diff_step=1e-3)
            if best is None or r.cost < best.cost: best = r
        P = dict(zip(names, map(float, best.x)))
    out = dict(model=model + (' (constants of the fast flights)' if fixed else ''), test=test, P=P)
    for tag, NN in (('train', train), ('test', [test])):
        W = [w for n in NN for w in D[n]]; th_, x_ = arr(W, 'theta'), arr(W, 'x'); v_ = arr(W, 'v')[:, 0]; tl = arr(W, 't') - arr(W, 't')[:, :1]
        X = free(P, th_, x_, v_)
        out[tag + '_rmse_mm'] = float(1000 * np.sqrt(np.mean((X - x_) ** 2)))
        out[tag + '_still_mm'] = float(1000 * np.sqrt(np.mean((x_[:, :1] - x_) ** 2)))
        out[tag + '_constant_speed_mm'] = float(1000 * np.sqrt(np.mean((x_[:, :1] + v_[:, None] * tl - x_) ** 2)))
    return out


if __name__ == '__main__':
    F, L = [], {}
    for n, title in N.items():
        d = load(n); r = d[d.new]; tc = np.arange(d.t.min() + .5, d.t.max() - .5, 0.1)
        A = local_fit(r.t.values, r.laser.values, tc, 0.5); B = local_fit(d.t.values[::5], d.x.values[::5], tc, 0.5)
        ok = np.isfinite(A).all(1) & np.isfinite(B).all(1)
        th = np.array([d.theta[np.abs(d.t - c) < 0.25].mean() for c in tc])
        # laser noise on a 1 s speed: from the residuals of the local fit
        L[title] = dict(speed_corr=float(np.corrcoef(A[ok, 1], B[ok, 1])[0, 1]), rms_speed_diff_mm_s=float(1000 * np.sqrt(np.mean((A[ok, 1] - B[ok, 1]) ** 2))),
                        still_pct_laser=float(100 * np.mean(np.abs(A[ok, 1]) < 0.005)), still_pct_onboard=float(100 * np.mean(np.abs(B[ok, 1]) < 0.005)),
                        rms_speed_mm_s=float(1000 * np.sqrt(np.mean(B[ok, 1] ** 2))))
        F.append(pd.DataFrame(dict(flight=title, t=tc, v_laser=A[:, 1], a_laser=A[:, 2], v=B[:, 1], a=B[:, 2], theta=th))[ok])
        print(title, {k: round(v, 2) for k, v in L[title].items()})
    F = pd.concat(F); F['friction'] = -(F.a + KBAR * F.theta); F.to_csv('results_friction/friction_points.csv', index=False, float_format='%.5g')
    b = [-.2, -.05, -.03, -.02, -.01, -.005, .005, .01, .02, .03, .05, .2]
    print(F.groupby(pd.cut(F.v, b)).friction.agg(['mean', 'std', 'count']).round(3))
    T = [(m, [n for n in N if n != t], t, False) for m in MODELS for t in N] + [('smooth (now), Fc tanh(v/0.01)', [n for n in N if n != t], t, True) for t in N]
    with Pool(4) as p: R = p.map(fit, T, chunksize=1)
    json.dump(dict(laser=L, fits=R), open('results_friction/friction_slow.json', 'w'), indent=1)
    Q = pd.DataFrame(R); Q['test'] = Q.test.map(N)
    for c in ('test_rmse_mm', 'train_rmse_mm'): print(c); print(Q.pivot(index='model', columns='test', values=c).round(1).assign(mean=lambda q: q.mean(axis=1)))
    print(Q[Q.model == 'no dry friction'][['test', 'test_still_mm', 'test_constant_speed_mm']].round(1))
    for r in R: print(r['model'][:22], '|', N[r['test']], {k: round(v, 3) for k, v in r['P'].items()})
