"""Indirect study (Dec 2026, third HPC run): every 2-DOF result redone the indirect way, the 1-DOF loop with the real
controller structure, the 1-DOF doublet injections used as open-loop data, and the delay learned by the inverse PINN.

The controller (read from the ANT-X flight-control code on the lab PC) has this structure; its gains are fitted
to the logged motor command M of the training flights (non-validation flights only) and the code's limits are kept:
    position mode   v_sp = clip(Kx (x_sp - x) + v_ff, +-3.5 m/s)   (v_ff = logged velocity setpoint: velocity doublets)
                    e_v = v_sp - v,  F_x = clip(Kv e_v + Kiv int(e_v), +-14.1),  theta_sp = th0 - atan(F_x / 3.525)
    attitude mode   theta_sp = logged pitch setpoint
    all             q_sp = clip(Ka (theta_sp - theta), +-600 deg/s),  e = q_sp - q,
                    M = clip(Kp e + Ki int(e) + Kd de/dt, +-largest |M| in the logs)
The plant models are the ones of the main study (input M felt 20 ms later): output-error solver, inverse-PINN solver,
PINC (three constants sources), feedforward NN (FNN), ChainNet (one network for M -> pitch -> x).
Indirect constants = pitch (and translation) constants fitted with the loop closed, setpoint in, on the training flights.

Kinds of jobs
  classical  per training set: controller + indirect constants + output-error constants; solver scored in the loop
             (setpoint in) and direct (logged M in) on every test; one-step residuals, AIC on the validation flights
  net        per training set, model and seed: network(s) trained on the training flights (input M), scored in the loop
             and direct on every test
  sparse     2-DOF all mixed, only 300 / 75 / 20 / 8 one-step examples: PINC (indirect constants) vs FNN, in the loop
  noise      2-DOF all mixed, +5 % / +20 % noise on the training pitch, rate, x, v: constants refitted, PINC vs FNN, in the loop
  delay      inverse PINN that also learns the motor delay tau (u(t - tau) interpolated, tau trained with the constants)
Scores: free run from the measured state on 5 s windows (VAF, Fit %, RMSE), the whole gap-free pieces (VAF_long),
error at 0.1 / 0.5 / 1 / 2 / 5 s (horizon), Bode gain and phase from the chirps (setpoint -> output, measured vs model).
"""
import glob
import json
import os
import sys
import time
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from scipy.optimize import least_squares

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'test'
import dec2026_extra as X                        # reads 'test' / 'full' from argv and imports dec2026_study with it
S = X.S

DT = S.DT
W = 250                                          # 5 s windows
SEEDS = list(range(2 if QUICK else 20))
vaf, fit_pct = S.vaf, X.fit_pct
KP, KC = S.KEYS['pitch'], S.KEYS['cart']
H_STEPS = [5, 25, 50, 100, 249]                  # horizon: 0.1, 0.5, 1, 2, 5 s
SPARSE_PAIRS = [300, 75, 20, 8]
NOISE = [0.05, 0.20]

# test groups: (study group, rows) with rows 'all', 'cl' (controller on) or 'ol' (controller off, M injected)
TESTS = {1: {'impulses (motors off)': ('A impulse', 'all'), 'steps': ('B steps', 'all'), 'chirps': ('C chirp', 'all'),
             'doublets: closed-loop parts': ('H doublet', 'cl'), 'doublets: open-loop M injections': ('H doublet', 'ol'),
             'validation impulses': ('V1 impulse', 'all'), 'validation steps': ('V2 steps', 'all'),
             'validation long chirp': ('V3 long chirp', 'all'), 'validation step + chirp': ('V4 step + chirp', 'all')},
         2: {'attitude doublets': ('D attitude doublet', 'all'), 'position steps': ('E position steps', 'all'),
             'position chirp': ('F position chirp', 'all'), 'velocity doublets': ('G velocity doublet', 'all'),
             'validation attitude doublet': ('V5 attitude doublet', 'all'), 'validation position steps': ('V6 position steps', 'all'),
             'validation long position chirp': ('V7 long position chirp', 'all')}}
OPEN = {'impulses (motors off)', 'doublets: open-loop M injections', 'validation impulses'}       # no loop for these (direct only)
TRAIN = {1: {'steps + chirps + doublets': ['steps', 'chirps', 'doublets: closed-loop parts', 'doublets: open-loop M injections'],
             'open loop only (impulses + doublet M injections)': ['impulses (motors off)', 'doublets: open-loop M injections']},
         2: {'attitude doublets': ['attitude doublets'], 'position steps': ['position steps'], 'position chirp': ['position chirp'],
             'velocity doublets': ['velocity doublets'],
             'all mixed': ['attitude doublets', 'position steps', 'position chirp', 'velocity doublets']}}
CHIRPS = {1: ['chirps', 'validation long chirp'], 2: ['position chirp', 'validation long position chirp']}


def mode_of(dof, p):
    # 1-DOF: attitude mode. 2-DOF: a piece whose pitch setpoint moves is flown in attitude mode, the others in position
    # mode (the attitude-doublet flights move to their start point in position mode; checked by the fit of M per piece)
    return 'att' if dof == 1 or p.th_sp.std() > 1e-4 else 'pos'


# ---------------------------------------------------------------- flights: 50 Hz tables, pieces split where the controller is switched on/off
@lru_cache(maxsize=None)
def flight(dof, name):
    f = pd.read_csv(f'{S.DATA}{dof}dof/{name}.csv')
    c = pd.read_csv(f'data/ctrl/{dof}dof/{name}.csv')             # same rows: open-loop flag, logged velocity setpoint
    f['ol'], f['v_sp'] = c.ol.values, c.v_sp.values
    out = []
    for _, g in f.groupby('seg'):
        t = g.t.values
        g = g.assign(Md=S.felt_250(t, g.M.values, S.TAU))          # M felt at the motors 20 ms later (direct models)
        for _, h in g.groupby((g.ol.diff() != 0).cumsum()):
            if len(h) < 250:
                continue
            n = len(h) // 5
            mean5 = lambda a: a[:5 * n].reshape(n, 5).mean(1)
            out.append(pd.DataFrame(dict(t=h.t.values[:5 * n:5], th=h.theta.values[:5 * n:5], q=h.q.values[:5 * n:5],
                                         M=mean5(h.M.values), Md=mean5(h.Md.values), th_sp=h.theta_sp.values[:5 * n:5],
                                         x=h.x.values[:5 * n:5], vx=h.v.values[:5 * n:5], x_sp=h.x_sp.values[:5 * n:5],
                                         v_sp=h.v_sp.values[:5 * n:5], ol=int(h.ol.values[0]))))
    return out


@lru_cache(maxsize=None)
def test_tables(dof, test):
    group, rows = TESTS[dof][test]
    tabs = [p for n in S.GROUPS[dof][group] for p in flight(dof, n)]
    if rows == 'cl':
        tabs = [p for p in tabs if p.ol.iloc[0] == 0]
    elif rows == 'ol':
        tabs = [p for p in tabs if p.ol.iloc[0] == 1]
    if test in OPEN:
        return tabs
    return [p.assign(mode=mode_of(dof, p)) for p in tabs]


def wins(tabs, n=W):
    return [w for w in (p.iloc[i:i + n].reset_index(drop=True) for p in tabs for i in range(0, len(p), n)) if len(w) >= 50]


def col(ws, c):
    return np.array([w[c].values for w in ws])


# direct training tables (same as the main study: pitch u = M felt 20 ms later, translation u = measured pitch)
ptab = lambda p: pd.DataFrame(dict(t=p.t, z=p.th, v=p.q, u=p.Md))
ctab = lambda p: pd.DataFrame(dict(t=p.t, z=p.x, v=p.vx, u=p.th))
chtab = lambda p: pd.DataFrame(dict(t=p.t, th=p.th, q=p.q, x=p.x, v=p.vx, u=p.Md))


# ---------------------------------------------------------------- the controller: code structure, fitted gains
GAINS = {'att': ['Ka', 'Kp', 'Ki', 'Kd'], 'pos': ['Kx', 'Kv', 'Kiv', 'th0', 'Ka', 'Kp', 'Ki', 'Kd']}
CODE = dict(Kx=1.0, Kv=3.57, Kiv=2.9, th0=0.0, Ka=11.0, Kp=0.0681, Ki=0.2, Kd=0.00043)     # gains in the code (M in N m)
CTRL_FLIGHTS = {(1, 'att'): ['steps', 'chirps', 'doublets: closed-loop parts'], (2, 'att'): ['attitude doublets'],
                (2, 'pos'): ['position steps', 'position chirp', 'velocity doublets']}       # never the validation flights
# (the position-mode pieces of the attitude-doublet flights are left out of the fit: two of them are not explained by any
#  gains; they are still flown with this controller in the tests)
SPC = {'att': 'th_sp', 'pos': 'x_sp'}


def ctrl_pieces(dof, mode):
    return [p for t in CTRL_FLIGHTS[(dof, mode)] for p in test_tables(dof, t) if p['mode'].iloc[0] == mode]


def outer(G, mode, x, vx, sp, I2, vff):
    # position loop -> pitch setpoint; returns theta_sp and the velocity error (its integral is I2)
    if mode == 'att':
        return sp, 0 * x
    v_sp = np.clip(G['Kx'] * (sp - x) + vff, -3.5, 3.5)
    ev = v_sp - vx
    Fx = np.clip(G['Kv'] * ev + G['Kiv'] * I2, -14.1, 14.1)
    return G['th0'] - np.arctan(Fx / 3.525), ev


def inner(G, th_sp, th, q):
    return np.clip(G['Ka'] * (th_sp - th), -np.radians(600), np.radians(600)) - q            # rate error e


def ctrl_log(G, mode, p, c1, c2):
    # the controller driven by the logged signals of one piece (integrals start at c1, c2): M at every row, and the
    # integrals before each row's update (the controller state a window starting there begins with)
    sp, vff = p[SPC[mode]].values, p.v_sp.values
    th, q, x, vx = p.th.values, p.q.values, p.x.values, p.vx.values
    before = lambda a, c: c + np.r_[0, np.cumsum(a)[:-1]] * DT     # integral before each row's update
    ev = outer(G, mode, x, vx, sp, 0 * x, vff)[1]                      # the velocity error does not depend on the integral
    I2b = before(ev, c2)
    ths, _ = outer(G, mode, x, vx, sp, I2b + ev * DT, vff)
    e = inner(G, ths, th, q)
    I1b = before(e, c1)
    e_prev = np.r_[e[0], e[:-1]]
    M = G['Kp'] * e + G['Ki'] * (I1b + e * DT) + G['Kd'] * (e - e_prev) / DT
    return M, I1b, I2b, e_prev


@lru_cache(maxsize=None)
def controller(dof, mode):
    # gains fitted to the logged M (least squares, code values as start, both signs of the outer loop tried);
    # every piece gets its own integral start values (the integrators were running before the log piece began)
    tabs = ctrl_pieces(dof, mode)
    keys, n = GAINS[mode], len(tabs)
    m_all = np.concatenate([p.M.values for p in tabs])
    Mmax = float(np.abs(m_all).max())
    no_ve = mode == 'att'

    def unpack(a):
        G = dict(CODE, **dict(zip(keys, a[:len(keys)])))
        c1 = a[len(keys):len(keys) + n]
        c2 = a[len(keys) + n:] if not no_ve else np.zeros(n)
        return G, c1, c2

    def err(a):
        G, c1, c2 = unpack(a)
        return np.concatenate([np.clip(ctrl_log(G, mode, p, c1[i], c2[i])[0], -Mmax, Mmax) for i, p in enumerate(tabs)]) - m_all

    scale = m_all.std() / 0.02                                    # our M units vs N m (rough start)
    best = None
    for sign in ([1.0] if no_ve else [1.0, -1.0]):
        for ka in [11.0]:
            a0 = [dict(CODE, Kv=sign * CODE['Kv'], Kiv=sign * CODE['Kiv'], Ka=ka, Kp=CODE['Kp'] * scale, Ki=CODE['Ki'] * scale,
                       Kd=CODE['Kd'] * scale)[k] for k in keys] + [0.0] * n * (1 if no_ve else 2)
            r = least_squares(err, a0, x_scale='jac', max_nfev=None if not QUICK else 200)
            if best is None or r.cost < best.cost:
                best = r
    G, c1, c2 = unpack(best.x)
    fit = vaf(m_all, err(best.x) + m_all)
    return dict(G={k: float(G[k]) for k in CODE}, c1=list(map(float, c1)), c2=list(map(float, c2)), Mmax=Mmax, fit_VAF=float(fit),
                pieces=n)


@lru_cache(maxsize=None)
def loop_tables(dof, test):
    # test tables with the controller state of every row (from the controller driven by the logs)
    tabs = test_tables(dof, test)
    if test in OPEN:
        return tabs
    out = []
    for p in tabs:
        mode = p['mode'].iloc[0]
        C = controller(dof, mode)
        known = ctrl_pieces(dof, p['mode'].iloc[0])
        j = next((k for k, p2 in enumerate(known) if p2 is p), None)       # training piece: its fitted integral starts
        c1, c2 = (C['c1'][j], C['c2'][j]) if j is not None else (0.0, 0.0)
        M, I1b, I2b, e_prev = ctrl_log(C['G'], mode, p, c1, c2)
        out.append(p.assign(I1=I1b, I2=I2b, e_prev=e_prev))
    return out


# ---------------------------------------------------------------- plants: 4 states (pitch, rate, x, v) -> next 4 states, all windows at once
def series_solver(P, C=None):
    def step(s, u, ub, th_b, **kw):
        th, q = S.solver_step(s[:, 0], s[:, 1], u, S.accel_pitch, P)
        x, v = (S.solver_step(s[:, 2], s[:, 3], s[:, 0], S.accel_cart, C) if C is not None else (s[:, 2], s[:, 3]))
        return np.column_stack([th, q, x, v])
    return step


def T(a):
    return torch.tensor(np.asarray(a, dtype=np.float32).reshape(-1, 1))


def series_net(pnet, cnet=None):
    def step(s, u, ub, th_b, **kw):
        with torch.no_grad():
            dt = torch.full((len(s), 1), DT)
            th, q = pnet(T(s[:, 0]), T(s[:, 1]), T(u), T(ub), dt)
            if cnet is not None:
                x, v = cnet(T(s[:, 2]), T(s[:, 3]), T(s[:, 0]), T(th_b), dt)
                return np.column_stack([th.numpy()[:, 0], q.numpy()[:, 0], x.numpy()[:, 0], v.numpy()[:, 0]])
        return np.column_stack([th.numpy()[:, 0], q.numpy()[:, 0], s[:, 2], s[:, 3]])
    return step


def chain_net(net):
    def step(s, u, ub, th_b, **kw):
        with torch.no_grad():
            return net(torch.tensor(s, dtype=torch.float32), T(u), T(ub), torch.full((len(s), 1), DT)).numpy()
    return step


def clip4(s):
    return np.column_stack([np.clip(s[:, 0], -1, 1), np.clip(s[:, 1], -20, 20), np.clip(s[:, 2], -2, 2), np.clip(s[:, 3], -5, 5)])


def run_loop(ws, dof, plant):
    # setpoint in; the controller's M reaches the motors one step (20 ms) later; all windows of one length and mode at once
    mode = ws[0]['mode'].iloc[0]
    C = controller(dof, mode)
    G, Mmax = C['G'], C['Mmax']
    sp, vff = col(ws, SPC[mode]), col(ws, 'v_sp')
    s = np.column_stack([col(ws, c)[:, 0] for c in ('th', 'q', 'x', 'vx')])
    I1, I2, e_prev = col(ws, 'I1')[:, 0], col(ws, 'I2')[:, 0], col(ws, 'e_prev')[:, 0]
    M0 = col(ws, 'M')[:, 0]
    # first step: inner integral moved so that the controller's M equals the logged M (no jump at the start)
    ev = outer(G, mode, s[:, 2], s[:, 3], sp[:, 0], I2, vff[:, 0])[1]
    ths, _ = outer(G, mode, s[:, 2], s[:, 3], sp[:, 0], I2 + ev * DT, vff[:, 0])
    e = inner(G, ths, s[:, 0], s[:, 1])
    rest = G['Kp'] * e + G['Ki'] * (I1 + e * DT) + G['Kd'] * (e - e_prev) / DT
    I1 = I1 + (M0 - rest) / G['Ki'] if abs(G['Ki']) > 1e-3 else I1
    d = getattr(plant, 'delay', 1)                               # steps between the controller's M and the motors
    hist = [M0] * (d + 3)                                         # hist[-1] = newest M
    th_b = s[:, 0]
    out = [s]
    for k in range(sp.shape[1] - 1):
        if mode != 'att':
            _, ev = outer(G, mode, s[:, 2], s[:, 3], sp[:, k], I2, vff[:, k])
            I2 = I2 + ev * DT
        ths, _ = outer(G, mode, s[:, 2], s[:, 3], sp[:, k], I2, vff[:, k])
        e = inner(G, ths, s[:, 0], s[:, 1])
        I1 = I1 + e * DT
        m = np.clip(G['Kp'] * e + G['Ki'] * I1 + G['Kd'] * (e - e_prev) / DT, -Mmax, Mmax)
        e_prev = e
        hist = (hist + [m])[-(d + 3):]                             # u = M from d steps ago, ub/ubb one and two steps older
        s_new = clip4(plant(s, hist[-1 - d], hist[-2 - d], th_b, ubb=hist[-3 - d]))
        th_b, s = s[:, 0], s_new
        out.append(s)
    return np.stack(out, 1)                                       # (windows, steps, 4)


def run_direct(ws, dof, plant):
    # no loop: logged M (felt 20 ms later) in
    U = col(ws, getattr(plant, 'ucol', 'Md'))                     # 'M' for models that apply their own delay
    s = np.column_stack([col(ws, c)[:, 0] for c in ('th', 'q', 'x', 'vx')])
    th_b, out = s[:, 0], [s]
    for k in range(U.shape[1] - 1):
        s_new = clip4(plant(s, U[:, k], U[:, max(k - 1, 0)], th_b, ubb=U[:, max(k - 2, 0)]))
        th_b, s = s[:, 0], s_new
        out.append(s)
    return np.stack(out, 1)


def play(fn, ws, dof, plant):
    # run fn on groups of equal length (and mode); returns a list of (steps, 4) arrays in the original order
    out, by = [None] * len(ws), {}
    for i, w in enumerate(ws):
        by.setdefault((len(w), w['mode'].iloc[0] if 'mode' in w else ''), []).append(i)
    for idx in by.values():
        Y = fn([ws[i] for i in idx], dof, plant)
        for j, i in enumerate(idx):
            out[i] = Y[j]
    return out


# ---------------------------------------------------------------- scores
def score(ws, pred, dof):
    meas = np.vstack([w[['th', 'q', 'x', 'vx']].values for w in ws])
    P = np.vstack(pred)
    r = dict(VAF_pitch=vaf(meas[:, 0], P[:, 0]), Fit_pitch=fit_pct(meas[:, 0], P[:, 0]),
             RMSE_pitch_deg=float(np.degrees(np.sqrt(np.mean((meas[:, 0] - P[:, 0]) ** 2)))))
    if dof == 2:
        r.update(VAF_x=vaf(meas[:, 2], P[:, 2]), Fit_x=fit_pct(meas[:, 2], P[:, 2]), RMSE_x_cm=float(100 * np.sqrt(np.mean((meas[:, 2] - P[:, 2]) ** 2))))
    for h in H_STEPS:                                             # horizon: error exactly h steps after each window start
        e = np.array([pred[i][h] - ws[i][['th', 'q', 'x', 'vx']].values[h] for i in range(len(ws)) if len(ws[i]) > h])
        if len(e):
            r[f'rmse_pitch_deg_{h * DT:.1f}s'] = float(np.degrees(np.sqrt(np.mean(e[:, 0] ** 2))))
            if dof == 2:
                r[f'rmse_x_cm_{h * DT:.1f}s'] = float(100 * np.sqrt(np.mean(e[:, 2] ** 2)))
    return r


def evaluate(dof, plant, model, tests=None):
    # every test: in the loop (setpoint in) and direct (logged M in); 5 s windows, whole pieces, Bode on the chirps
    rows = []
    for test in tests or TESTS[dof]:
        tabs = loop_tables(dof, test)
        if not tabs:
            continue
        setups = [('direct (logged M in)', run_direct)] + ([] if test in OPEN else [('in the loop (setpoint in)', run_loop)])
        for setup, fn in setups:
            ws = wins(tabs)
            r = dict(model=model, setup=setup, test=test, **score(ws, play(fn, ws, dof, plant), dof))
            long_w = [p.reset_index(drop=True) for p in tabs if len(p) >= 50]
            pl = play(fn, long_w, dof, plant)
            r['VAF_long_pitch'] = vaf(np.concatenate([w.th.values for w in long_w]), np.concatenate([a[:, 0] for a in pl]))
            if dof == 2:
                r['VAF_long_x'] = vaf(np.concatenate([w.x.values for w in long_w]), np.concatenate([a[:, 2] for a in pl]))
            if test in CHIRPS[dof] and fn is run_loop:            # Bode: setpoint -> output, measured and model (whole pieces)
                part, sp, j, y = ('pitch', 'th_sp', 0, 'th') if dof == 1 else ('cart', 'x_sp', 2, 'x')
                u = np.concatenate([w[sp].values for w in long_w])
                r.update({f'meas_{k}': v for k, v in X.bode(u, np.concatenate([w[y].values for w in long_w]), part).items()})
                r.update({f'model_{k}': v for k, v in X.bode(u, np.concatenate([a[:, j] for a in pl]), part).items()})
            rows.append(r)
    return rows


# ---------------------------------------------------------------- identification per training set (cached per process)
def train_tables(dof, train, noise=0.0, seed=0):
    tabs = [p for t in TRAIN[dof][train] for p in loop_tables(dof, t)]
    if noise > 0:                                                 # extra measurement noise (frac x spread of each signal)
        rng = np.random.default_rng(1000 + seed)
        sd = {c: np.concatenate([p[c].values for p in tabs]).std() for c in ('th', 'q', 'x', 'vx')}
        tabs = [p.assign(**{c: p[c].values + noise * sd[c] * rng.standard_normal(len(p)) for c in sd}) for p in tabs]
    return tabs


bounds = lambda keys: ([S.LOW[k] for k in keys], [S.HIGH[k] for k in keys])


@lru_cache(maxsize=None)
def identify(dof, train, noise=0.0, seed=0):
    tabs = train_tables(dof, train, noise, seed)
    # output error (direct, as the main study): pitch on 1 s windows, translation on 5 s windows with the measured pitch in
    P_oe = S.fit_oe(S.windows([ptab(p) for p in tabs], 50), 'pitch', KP, S.START)
    C_oe = S.fit_oe(S.windows([ctab(p) for p in tabs], 250), 'cart', KC, S.START) if dof == 2 else None
    out = dict(oe_pitch=P_oe, oe_cart=C_oe, ind_pitch=None, ind_cart=None)
    ws = wins([p for p in tabs if 'mode' in p])                   # loop windows: flights with the controller on
    if not ws:
        return out
    yth, yx = np.concatenate([w.th.values for w in ws]), np.concatenate([w.x.values for w in ws])

    def err(a):
        pred = np.vstack(play(run_loop, ws, dof, series_solver(dict(zip(KP, a[:4])), dict(zip(KC, a[4:])) if dof == 2 else None)))
        e = (pred[:, 0] - yth) / yth.std()
        return np.r_[e, (pred[:, 2] - yx) / yx.std()] if dof == 2 else e

    keys = KP + (KC if dof == 2 else ())
    a0 = [P_oe[k] for k in KP] + ([C_oe[k] for k in KC] if dof == 2 else [])
    lo, hi = bounds(keys)
    r = least_squares(err, np.clip(a0, lo, hi), bounds=(lo, hi), max_nfev=30 if QUICK else None)
    out['ind_pitch'] = dict(zip(KP, map(float, r.x[:4])))
    out['ind_cart'] = dict(zip(KC, map(float, r.x[4:]))) if dof == 2 else None
    return out


def one_step_residuals(dof, P, C=None):
    # one-step-ahead prediction errors of the plant (logged M in) on the validation flights: whiteness, AIC
    rows = []
    for test in [t for t in TESTS[dof] if t.startswith('validation')]:
        for part, c, mk in [('pitch', P, ptab)] + ([('cart', C, ctab)] if dof == 2 else []):
            e1, u1 = [], []
            for p in test_tables(dof, test):
                q = mk(p)
                z1, _ = S.solver_step(q.z.values[:-1], q.v.values[:-1], q.u.values[:-1], S.EQ[part][0], c)
                e1.append(q.z.values[1:] - z1), u1.append(q.u.values[:-1])
            e1, u1 = np.concatenate(e1), np.concatenate(u1)
            rows.append(dict(test=test, output=part, one_step_rms=float(np.sqrt(np.mean(e1 ** 2))),
                             AIC=float(len(e1) * np.log(np.mean(e1 ** 2)) + 2 * 4), **X.residual_stats(e1, u1)))
    return rows


# ---------------------------------------------------------------- jobs
def job_classical(dof, train):
    I = identify(dof, train)
    rows = []
    for name, P, C in [('solver (indirect constants)', I['ind_pitch'], I['ind_cart']),
                       ('solver (output-error constants)', I['oe_pitch'], I['oe_cart'])]:
        if P is None:
            continue
        for r in evaluate(dof, series_solver(P, C), name):
            rows.append(dict(r, constants=json.dumps(dict(pitch=P, cart=C))))
        for r in one_step_residuals(dof, P, C):
            rows.append(dict(model=name, setup='one-step residuals (logged M in)', **r))
    ctrl = {m: controller(dof, m) for m in (['att'] if dof == 1 else ['att', 'pos'])}
    rows.append(dict(model='controller', setup='fitted to logged M', test='training flights',
                     constants=json.dumps({m: dict(gains=c['G'], fit_VAF=c['fit_VAF'], Mmax=c['Mmax']) for m, c in ctrl.items()})))
    return rows


NET_MODELS = {1: ['PINC (indirect constants)', 'PINC (output-error constants)', 'PINC (learns its constants)', 'FNN', 'inverse PINN'],
              2: ['PINC (indirect constants)', 'PINC (output-error constants)', 'PINC (learns its constants)', 'FNN', 'inverse PINN',
                  'ChainNet PINC (indirect constants)', 'ChainNet FNN']}


def train_series(dof, tabs, P, C, seed, w_phys=1.0, n_pairs=None, learn=False):
    # pitch network (input M) and, for 2-DOF, translation network (input pitch); learn = constants trained with the nets
    kw = dict(seed=seed, w_phys=w_phys, n_pairs=n_pairs)
    if learn:
        pnet, P = S.train_pinc([ptab(p) for p in tabs], S.EQ['pitch'][1], None, learn={k: S.START[k] for k in KP}, **kw)
        cnet, C = (S.train_pinc([ctab(p) for p in tabs], S.EQ['cart'][1], None, learn={k: S.START[k] for k in KC}, **kw)
                   if dof == 2 else (None, None))
        return series_net(pnet, cnet), dict(pitch=P, cart=C)
    pnet = S.train_pinc([ptab(p) for p in tabs], S.EQ['pitch'][1], P, **kw)
    cnet = S.train_pinc([ctab(p) for p in tabs], S.EQ['cart'][1], C, **kw) if dof == 2 else None
    return series_net(pnet, cnet), dict(pitch=P, cart=C)


def job_net(dof, train, model, seed):
    I = identify(dof, train)
    tabs = train_tables(dof, train)
    if 'indirect' in model and I['ind_pitch'] is None:
        return []
    if model == 'inverse PINN':                                   # constants from the inverse PINN -> solver (M4) and PINC (M2)
        P = S.inverse_pinn([ptab(p) for p in tabs], 'pitch', KP, S.START, seed)
        C = S.inverse_pinn([ctab(p) for p in tabs], 'cart', KC, S.START, seed) if dof == 2 else None
        plant, _ = train_series(dof, tabs, P, C, seed)
        consts = json.dumps(dict(pitch=P, cart=C))
        return ([dict(r, constants=consts) for r in evaluate(dof, series_solver(P, C), 'solver (inverse-PINN constants)')] +
                [dict(r, constants=consts) for r in evaluate(dof, plant, 'PINC (inverse-PINN constants)')])
    P, C = (I['ind_pitch'], I['ind_cart']) if 'indirect' in model else (I['oe_pitch'], I['oe_cart'])
    if model.startswith('ChainNet'):
        net = S.train_chain([chtab(p) for p in tabs], P, C if C else S.START, seed=seed, w_phys=0.0 if 'FNN' in model else 1.0)
        return evaluate(dof, chain_net(net), model)
    plant, consts = train_series(dof, tabs, P, C, seed, w_phys=0.0 if model == 'FNN' else 1.0, learn='learns' in model)
    return [dict(r, constants=json.dumps(consts)) if 'learns' in model else r for r in evaluate(dof, plant, model)]


def job_sparse(n_pairs, model, seed):
    I = identify(2, 'all mixed')
    plant, _ = train_series(2, train_tables(2, 'all mixed'), I['ind_pitch'], I['ind_cart'], seed,
                            w_phys=0.0 if model == 'FNN' else 1.0, n_pairs=n_pairs)
    return [dict(r, n_pairs=n_pairs) for r in evaluate(2, plant, model)]


def job_noise(frac, seed):
    I = identify(2, 'all mixed', frac, seed)                      # constants refitted on the noisy flights
    tabs = train_tables(2, 'all mixed', frac, seed)
    rows = []
    for name, P, C in [('solver (indirect constants)', I['ind_pitch'], I['ind_cart']),
                       ('solver (output-error constants)', I['oe_pitch'], I['oe_cart'])]:
        rows += [dict(r, constants=json.dumps(dict(pitch=P, cart=C))) for r in evaluate(2, series_solver(P, C), name)]
    for model, w in [('PINC (indirect constants)', 1.0), ('FNN', 0.0)]:
        plant, _ = train_series(2, tabs, I['ind_pitch'], I['ind_cart'], seed, w_phys=w)
        rows += evaluate(2, plant, model)
    return [dict(r, noise=frac) for r in rows]


# ---- delay learned by the inverse PINN: u(t - tau) by linear interpolation, tau = 80 ms x sigmoid(a) trained with the constants
def train_inverse_pinn_delay(w, keys, seed=0, steps=S.INV_STEPS, w_data=S.W_DATA, tau0=0.010):
    torch.manual_seed(seed)
    t = w.t.values - w.t.values[0]
    tt, zz = S.T_(t), S.T_(w.z.values)
    u = torch.tensor(w.u.values, dtype=torch.float32)            # M as sent (no delay applied)
    net = S.TimeNet(t[-1], S.SCALE)
    hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(max(S.START[k], 1e-3)) if k in S.POSITIVE else S.START[k]))) for k in keys}
    a_tau = torch.nn.Parameter(torch.tensor(float(np.log(tau0 / (0.08 - tau0)))))
    now = lambda: {k: (p.exp() if k in S.POSITIVE else p) for k, p in hat.items()}
    opt = torch.optim.Adam(list(net.parameters()) + list(hat.values()) + [a_tau], lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3 / 20)
    idx = torch.arange(len(t), dtype=torch.float32)
    for i in range(steps):
        opt.zero_grad()
        tau = 0.08 * torch.sigmoid(a_tau)
        f = torch.clamp(idx - tau / DT, min=0)                    # position of t - tau on the sample grid
        i0 = torch.clamp(f.detach().floor().long(), max=len(t) - 2)
        frac = f - i0
        uu = (u[i0] * (1 - frac) + u[i0 + 1] * frac).view(-1, 1)
        t_phys = tt.clone().requires_grad_(True)
        z = net(t_phys)
        zd = S.derivative(z, t_phys)
        zdd = S.derivative(zd, t_phys)
        physics = (((zdd - S.accel_pitch(z, zd, uu, **now())) / S.SCALE) ** 2).mean()
        data = (((z - zz) / S.SCALE) ** 2).mean()
        (physics + w_data * data).backward()
        opt.step()
        sched.step()
    return {**{k: float(x.detach()) for k, x in now().items()}, 'tau': float(0.08 * torch.sigmoid(a_tau).detach())}


DELAY_SETS = [(1, 'A impulse'), (1, 'all mixed'), (2, 'all mixed')]


def job_delay(dof, train, seed):
    tabs = S.group_pieces(dof, 'pitch', S.train_groups(dof, train), tau=0.0)          # M as sent, no delay
    fits = [train_inverse_pinn_delay(w, KP, seed) for w in S.active_windows(tabs)]
    c = {k: float(np.mean([f[k] for f in fits])) for k in KP + ('tau',)}
    tau = round(c['tau'] / 0.004) * 0.004                         # the 250 Hz grid
    rows = []
    for r in S.solver_scores(dof, 'pitch', {k: c[k] for k in KP}, tau, 0.0, S.test_groups(dof, train)):
        rows.append(dict(model='inverse PINN (learns the delay)', setup='direct (logged M in)', tau_ms=1000 * c['tau'],
                         tau_windows_ms=json.dumps([round(1000 * f['tau'], 2) for f in fits]), **{k: c[k] for k in KP}, **r))
    return rows


# ---------------------------------------------------------------- job list and runner
def all_jobs():
    jobs = []
    add = lambda **j: jobs.append(j)
    for dof in (1, 2):
        for tr in TRAIN[dof]:
            add(kind='classical', dof=dof, train=tr, model='classical', seed=-1, cost=60 if dof == 2 else 20)
            for model in NET_MODELS[dof]:
                for seed in SEEDS:
                    c = (25 if dof == 2 else 10) * (2 if model == 'inverse PINN' else 1)
                    add(kind='net', dof=dof, train=tr, model=model, seed=seed, cost=c)
    for n in SPARSE_PAIRS:
        for model in ['PINC (indirect constants)', 'FNN']:
            for seed in SEEDS:
                add(kind='sparse', dof=2, train='all mixed', model=model, seed=seed, n_pairs=n, cost=15)
    for frac in NOISE:
        for seed in SEEDS:
            add(kind='noise', dof=2, train='all mixed', model='noise', seed=seed, noise=frac, cost=45)
    for dof, tr in DELAY_SETS:
        for seed in SEEDS:
            add(kind='delay', dof=dof, train=tr, model='inverse PINN (learns the delay)', seed=seed, cost=8)
    for j in jobs:
        j['id'] = f"ind|{j['kind']}|{j['dof']}|{j['train']}|{j['model']}|{j['seed']}|{j.get('n_pairs', '')}|{j.get('noise', '')}"
    return jobs


def run_job(j):
    t0 = time.perf_counter()
    try:
        k = j['kind']
        if k == 'classical':
            rows = job_classical(j['dof'], j['train'])
        elif k == 'net':
            rows = job_net(j['dof'], j['train'], j['model'], j['seed'])
        elif k == 'sparse':
            rows = job_sparse(j['n_pairs'], j['model'], j['seed'])
        elif k == 'noise':
            rows = job_noise(j['noise'], j['seed'])
        else:
            rows = job_delay(j['dof'], j['train'], j['seed'])
    except Exception as e:
        import traceback
        return [dict(id='ERROR|' + j['id'], error=repr(e), trace=traceback.format_exc()[-1200:])]
    if not rows:
        rows = [dict(model=j['model'], note='not applicable (no closed-loop training data)')]
    base = {a: j[a] for a in ('id', 'kind', 'dof', 'train', 'seed')}
    base.update(secs=round(time.perf_counter() - t0, 1))
    return [{**base, **{a: (round(b, 6) if isinstance(b, float) else b) for a, b in r.items()}} for r in rows]


if __name__ == '__main__':
    task, ntasks = int(sys.argv[2]), int(sys.argv[3])
    jobs = all_jobs()
    if QUICK:                                                     # one job of every kind / model
        seen, keep = set(), []
        for j in jobs:
            key = (j['kind'], j['dof'], j['model'], j['train'] if j['kind'] == 'classical' else '')
            if key not in seen:
                seen.add(key), keep.append(j)
        jobs = keep
        if len(sys.argv) > 4:
            jobs = [j for j in jobs if j['kind'] in sys.argv[4].split(',')]
    if task < 0:
        print(len(jobs), 'jobs | about', sum(j['cost'] for j in jobs) // 60, 'core-hours'); sys.exit()
    out = 'results_test_ind' if QUICK else 'results_indirect'
    os.makedirs(out, exist_ok=True)
    done = set()
    for fn in glob.glob(f'{out}/*.jsonl'):
        for line in open(fn):
            try:
                done.add(json.loads(line)['id'])
            except Exception:
                pass
    jobs.sort(key=lambda j: -j['cost'])
    mine = [j for j in jobs[task::ntasks] if j['id'] not in done]
    print('indirect task', task, ':', len(mine), 'jobs to run', flush=True)
    with Pool(int(os.environ.get('NCORES', 4))) as p, open(f'{out}/ind_task_{task:03d}_{int(time.time())}.jsonl', 'w') as f:
        for rows in p.imap(run_job, mine):
            for r in rows:
                f.write(json.dumps(r) + '\n')
            f.flush()
            print(rows[0]['id'], rows[0].get('secs', rows[0].get('error')), flush=True)
    print('indirect task', task, 'done', flush=True)
