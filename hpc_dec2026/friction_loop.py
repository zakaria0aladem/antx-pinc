# Idea 12, second part: friction models with the position controller in the loop (setpoint in, x out, whole pieces of flight)
# Run:  python friction_loop.py <raw csv 12-23>
# Controller = the drone's own code: v_sp = 1.0 (x_sp - x) + v_ff, F = 3.57 e + 2.9 int(e), theta_sp = -atan2(F, 3.525).
# Pitch follows theta_sp as the 2nd-order block found on the attitude doublets (wn 18.6, zeta 0.82, gain 0.96).
# kbar and cbar stay at the values of the fast flights; only the friction is fitted, plus one level offset per flight.
import json, sys
import numpy as np
from multiprocessing import Pool
from numba import njit
from scipy.optimize import least_squares
import friction_slow as S
DT = 0.004


@njit(cache=True)
def loop(xsp, vff, th0, x0, v0_, off, kbar, cbar, Fc, dF, vs, w0):
    n = len(xsp); X = np.empty(n); V = np.empty(n)
    x, v, th, q = x0, v0_, th0, 0.0
    I = -np.tan(th0 / 0.96) * 3.525 - 3.57 * (xsp[0] - x + vff[0] - v)     # integral part at the start: pitch command = measured pitch
    for i in range(n):
        X[i], V[i] = x, v
        e = xsp[i] - x + vff[i] - v
        I += 2.9 * e * DT
        sp = -np.arctan2(3.57 * e + I, 3.525)
        q += DT * (18.6 ** 2 * (0.96 * sp - th) - 2 * 0.82 * 18.6 * q); th += DT * q
        a = -kbar * (th - off) - cbar * v
        w = v + DT * a
        for _ in range(8):
            f = np.tanh(w / w0); A = Fc + dF * np.exp(-(w / vs) ** 2)
            w -= (w - v - DT * a + DT * A * f) / (1 + DT * A * (1 - f * f) / w0)
        x, v = x + DT * w, w
    return X, V


D = {n: [p for _, p in S.load(n).groupby('seg') if len(p) > 1250] for n in S.N}
MODELS = {'no dry friction': ([], .01), 'smooth, fast-flight Fc 0.103': (None, .01), 'smooth, Fc fitted': (['Fc'], .01),
          'steep, Fc fitted': (['Fc'], .001), 'stiction, Fs > Fc fitted': (['Fc', 'dF', 'vs'], .001)}
UB = dict(Fc=.5, dF=.5, vs=.1)


def run(n, P, off, w0):
    return [(loop(p.x_sp.values, p.v_sp.values, p.theta.values[:25].mean(), p.x.values[0], p.v.values[0], off, S.KBAR, S.CBAR,
                  P.get('Fc', 0.), P.get('dF', 0.), P.get('vs', 1.), w0), p) for p in D[n]]


def err(n, P, off, w0):
    return np.concatenate([(r[0] - p.x.values)[::25] for r, p in run(n, P, off, w0)]) / 0.01


def offset(n, P, w0):                                                      # level offset of one flight (grid, then refine)
    g = np.linspace(-.04, .04, 17); o = g[np.argmin([np.sum(err(n, P, a, w0) ** 2) for a in g])]
    return least_squares(lambda z: err(n, P, z[0], w0), [o], x_scale=.01, diff_step=1e-2).x[0]


def job(a):
    m, t = a; names, w0 = MODELS[m]; tr = [n for n in D if n != t]
    if names:
        cost = lambda P: sum(np.sum(err(n, P, offset(n, P, w0), w0) ** 2) for n in tr)
        G = [dict(Fc=f) for f in np.arange(0, .31, .02)] if names == ['Fc'] else \
            [dict(Fc=f, dF=d, vs=s) for f in np.arange(0, .25, .04) for d in (.03, .06, .1, .15, .2) for s in (.003, .01, .03)]
        c = [cost(P) for P in G]; P = {k: float(v) for k, v in G[int(np.argmin(c))].items()}
    else:
        P = dict(Fc=S.FC) if names is None else {}
    o = offset(t, P, w0); R = run(t, P, o, w0)
    e = np.concatenate([r[0] - p.x.values for r, p in R]); x = np.concatenate([p.x.values for _, p in R]); sp = np.concatenate([p.x_sp.values for _, p in R])
    return dict(model=m, test=S.N[t], P=P, offset=float(o), rmse_mm=float(1000 * np.sqrt(np.mean(e ** 2))), setpoint_rmse_mm=float(1000 * np.sqrt(np.mean((sp - x) ** 2))),
                still_model=float(100 * np.mean(np.abs(np.concatenate([r[1] for r, _ in R])) < .005)), still_flight=float(100 * np.mean(np.abs(np.concatenate([p.v.values for _, p in R])) < .005)),
                traces=[dict(t=p.t.values[::25].round(2).tolist(), x=p.x.values[::25].round(4).tolist(), sp=p.x_sp.values[::25].round(4).tolist(), model=r[0][::25].round(4).tolist()) for r, p in R])


if __name__ == '__main__':
    with Pool(4) as p: R = p.map(job, [(m, t) for m in list(MODELS)[::-1] for t in D], chunksize=1)
    json.dump(R, open('results_friction/friction_loop.json', 'w'))
    for r in R: print(f"{r['model']:30s} {r['test']:30s} x RMSE {r['rmse_mm']:5.1f} mm  setpoint itself {r['setpoint_rmse_mm']:5.1f}  still {r['still_model']:.0f} % (flight {r['still_flight']:.0f} %)", {k: round(v, 3) for k, v in r['P'].items()}, round(r['offset'], 3))
