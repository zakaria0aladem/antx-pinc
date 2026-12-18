"""Extra study (Dec 2026, after job 74136): the indirect method done the ANT-X way, PINC / FNN inside the closed loop,
and the extra validation checks. Same flights, same equations and same networks as dec2026_study.py.

Kinds of jobs
  att_classical  attitude flights (1-DOF motors on: steps, chirps, doublets; 2-DOF attitude doublets), input = pitch setpoint:
                 A  ANT-X block: one 2nd-order + delay block setpoint -> pitch (Panza 2021)
                 B  indirect: our pitch equation + controller identified from the logs, constants fitted with the loop closed
                 C  direct output-error constants (input M) put inside the loop with the same controller
                 D  direct, no loop: logged M in (the main-study test)
  pos_classical  2-DOF position flights (position steps, position chirp, velocity doublets), input = position setpoint:
                 PA ANT-X blocks: position controller (fitted) -> attitude block A -> translation equation -> x
                 PB indirect: whole controller identified from the logs (M from x setpoint, x, v, pitch, q) + pitch and
                    translation equations, constants fitted with the loop closed
                 PC direct output-error constants inside the loop with the same controller
                 PD direct chain, no loop: logged M -> pitch equation -> predicted pitch -> translation equation -> x
  loop_net       the drone-only networks (trained as in the main study, input M, 20 seeds) put inside the identified loop:
                 PINC (output-error constants), PINC (indirect constants), feedforward NN; plus the solver for reference
  validation     extra checks on the validation flights (V*) for output error, PINC (output-error constants) and FNN,
                 trained on all mixed: VAF, Fit %, RMSE, AIC (solver), residual whiteness, Bode gain/phase from the chirps
Scores: free-run VAF on 5 s windows (each window starts from the measured state; the controller's integral starts so
that its M matches the logged M), RMSE in deg (pitch) or cm (x).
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
from scipy import signal
from scipy.optimize import least_squares

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'test'
sys_argv = sys.argv
sys.argv = ['x', 'test' if QUICK else 'full']    # dec2026_study reads its settings (epochs, seeds) from argv
import dec2026_study as S
sys.argv = sys_argv

DT = S.DT
W = 250                                          # 5 s windows
SEEDS = list(range(2 if QUICK else 20))
vaf = S.vaf
fit_pct = lambda y, ym: 100 * (1 - np.linalg.norm(y - ym) / np.linalg.norm(y - y.mean()))   # Fit % (Ljung, compare)

ATT_SETS = {1: {'B steps': ['B steps'], 'C chirp': ['C chirp'], 'H doublet': ['H doublet'], 'hover mixed': ['B steps', 'C chirp', 'H doublet']},
            2: {'D attitude doublet': ['D attitude doublet']}}
ATT_TESTS = {1: ['B steps', 'C chirp', 'H doublet', 'V2 steps', 'V3 long chirp', 'V4 step + chirp'],
             2: ['D attitude doublet', 'V5 attitude doublet']}
POS_SETS = {'E position steps': ['E position steps'], 'F position chirp': ['F position chirp'],
            'G velocity doublet': ['G velocity doublet'], 'position mixed': ['E position steps', 'F position chirp', 'G velocity doublet']}
POS_TESTS = ['E position steps', 'F position chirp', 'G velocity doublet', 'V6 position steps', 'V7 long position chirp']
ANTX_CART = dict(kbar=4.748, cbar=1.168, Fc=0.0, thb=0.0)        # ANT-X greyest translation constants (Panza 2021)


# ---------------------------------------------------------------- flights: one 50 Hz table per gap-free piece, all signals
@lru_cache(maxsize=None)
def flight(dof, name):
    f = pd.read_csv(f'{S.DATA}{dof}dof/{name}.csv')
    out = []
    for _, g in f.groupby('seg'):
        if len(g) < 250:
            continue
        n = len(g) // 5
        t = g.t.values
        Md = S.felt_250(t, g.M.values, S.TAU)                     # M felt at the motors (20 ms later), for the direct models
        out.append(pd.DataFrame(dict(th=g.theta.values[:5 * n:5], q=g.q.values[:5 * n:5],
                                     M=g.M.values[:5 * n].reshape(n, 5).mean(1), Md=Md[:5 * n].reshape(n, 5).mean(1),
                                     th_sp=g.theta_sp.values[:5 * n:5], x=g.x.values[:5 * n:5], vx=g.v.values[:5 * n:5],
                                     x_sp=g.x_sp.values[:5 * n:5])))
    return out


def tables(dof, groups):
    return [p for g in groups for n in S.GROUPS[dof][g] for p in flight(dof, n)]


def wins(tabs, n=W):
    # windows of n steps; a last piece shorter than n but over 1 s is kept (as in the main study)
    return [w for w in (p.iloc[i:i + n].reset_index(drop=True) for p in tabs for i in range(0, len(p), n)) if len(w) >= 50]


def play(fn, ws, *args, **kw):
    # run fn on groups of equal-length windows; returns (pitch list, x list) per window, in the original order
    TH, X = [None] * len(ws), [None] * len(ws)
    by = {}
    for i, w in enumerate(ws):
        by.setdefault(len(w), []).append(i)
    for idx in by.values():
        out = fn([ws[i] for i in idx], *args, **kw)
        th, x = out if isinstance(out, tuple) else (out, out)
        for j, i in enumerate(idx):
            TH[i], X[i] = th[j], x[j]
    return np.concatenate(TH), np.concatenate(X)


def col(ws, c):
    return np.array([w[c].values for w in ws])                     # (windows, steps)


# ---------------------------------------------------------------- plant steps (all windows at once)
def pitch_solver(c):
    return lambda z, v, u, ub: S.solver_step(z, v, u, S.accel_pitch, c)


def cart_solver(c):
    return lambda z, v, u, ub: S.solver_step(z, v, u, S.accel_cart, c)


def net_step(net):
    def step(z, v, u, ub):
        with torch.no_grad():
            T = lambda a: torch.tensor(np.asarray(a, dtype=np.float32).reshape(-1, 1))
            z1, v1 = net(T(z), T(v), T(u), T(ub), torch.full((len(np.atleast_1d(z)), 1), DT))
        return z1.numpy()[:, 0], v1.numpy()[:, 0]
    return step


# ---------------------------------------------------------------- controllers identified from the logs (linear least squares)
def att_features(e, q, th, ie, e_prev, q_prev):
    # ANT-X default: P on attitude -> PID on pitch rate; written in one line it is linear in these signals
    return [e, -q, ie, th, (e - e_prev) / DT, (q - q_prev) / DT, np.ones_like(e)]


def pos_features(ex, vx, th, q, iex, ith, ex_prev, q_prev):
    # position P -> velocity PID -> attitude P -> rate PID, all linear: M is a linear mix of these signals
    return [ex, -vx, iex, th, -q, ith, (ex - ex_prev) / DT, (q - q_prev) / DT, np.ones_like(ex)]


def feats_from_log(p, kind):
    lag = lambda a: np.r_[a[0], a[:-1]]
    if kind == 'att':
        e = p.th_sp.values - p.th.values
        return np.column_stack(att_features(e, p.q.values, p.th.values, np.cumsum(e) * DT, lag(e), lag(p.q.values)))
    ex = p.x_sp.values - p.x.values
    return np.column_stack(pos_features(ex, p.vx.values, p.th.values, p.q.values, np.cumsum(ex) * DT, np.cumsum(p.th.values) * DT,
                                        lag(ex), lag(p.q.values)))


def fit_controller(tabs, kind):
    A = np.vstack([feats_from_log(p, kind) for p in tabs])
    y = np.concatenate([p.M.values for p in tabs])
    g, *_ = np.linalg.lstsq(A, y, rcond=None)
    return g, vaf(y, A @ g)


# ---------------------------------------------------------------- closed-loop free run (all windows at once)
def run_loop(ws, kind, g, pitch, cart=None):
    # kind att: input theta_sp; kind pos: input x_sp. M from the identified controller reaches the motors one step later.
    th, q, M = col(ws, 'th')[:, 0], col(ws, 'q')[:, 0], col(ws, 'M')
    x, vx = col(ws, 'x')[:, 0], col(ws, 'vx')[:, 0]
    n = len(ws[0])
    if kind == 'att':
        sp = col(ws, 'th_sp')
        e = sp[:, 0] - th
        f0 = att_features(e, q, th, 0 * e, e, q)
        ie = (M[:, 0] - sum(g[j] * f0[j] for j in range(7)) ) / g[2]     # integral start: controller M = logged M
        ie_th = None
    else:
        sp = col(ws, 'x_sp')
        e = sp[:, 0] - x
        f0 = pos_features(e, vx, th, q, 0 * e, 0 * e, e, q)
        rest = M[:, 0] - sum(g[j] * f0[j] for j in range(9))
        ie, ie_th = rest / g[2], 0 * e                    # start offset goes into the x integral
    m_prev, m_prev2, e_prev, q_prev = M[:, 0], M[:, 0], e, q
    TH, X = [th], [x]
    for k in range(n - 1):
        if kind == 'att':
            e = sp[:, k] - th
            ie = ie + e * DT
            m = sum(gj * fj for gj, fj in zip(g, att_features(e, q, th, ie, e_prev, q_prev)))
        else:
            e = sp[:, k] - x
            ie, ie_th = ie + e * DT, ie_th + th * DT
            m = sum(gj * fj for gj, fj in zip(g, pos_features(e, vx, th, q, ie, ie_th, e_prev, q_prev)))
        m = np.clip(m, -1, 1)
        e_prev, q_prev = e, q
        th_old = th
        th, q = pitch(th, q, m_prev, m_prev2)
        if cart is not None:
            x, vx = cart(x, vx, th_old, th_old)
        th, q = np.clip(th, -1.0, 1.0), np.clip(q, -20, 20)
        x, vx = np.clip(x, -2, 2), np.clip(vx, -5, 5)
        m_prev2, m_prev = m_prev, m
        TH.append(th), X.append(x)
    return np.array(TH).T, np.array(X).T


def run_direct(ws, pitch, cart=None, pitch_from_log=False):
    # no loop: logged M (felt 20 ms later) -> pitch; pitch (predicted, or measured if pitch_from_log) -> x
    th, q, U = col(ws, 'th')[:, 0], col(ws, 'q')[:, 0], col(ws, 'Md')
    x, vx, THm = col(ws, 'x')[:, 0], col(ws, 'vx')[:, 0], col(ws, 'th')
    TH, X = [th], [x]
    for k in range(len(ws[0]) - 1):
        th_in = THm[:, k] if pitch_from_log else th
        if cart is not None:
            x, vx = cart(x, vx, th_in, THm[:, k - 1] if (pitch_from_log and k) else th_in)
        if not pitch_from_log:
            th, q = pitch(th, q, U[:, k], U[:, k - 1] if k else U[:, 0])
            th, q = np.clip(th, -1.0, 1.0), np.clip(q, -20, 20)
        x, vx = np.clip(x, -2, 2), np.clip(vx, -5, 5)
        TH.append(th), X.append(x)
    return np.array(TH).T, np.array(X).T


def run_tatt(ws, c):
    # ANT-X block: theta'' = -2 zeta wn theta' - wn^2 theta + gain wn^2 theta_sp(t - nd steps)
    sp = col(ws, 'th_sp')
    nd = int(c['nd'])
    sp = np.concatenate([np.repeat(sp[:, :1], nd, 1), sp], 1)[:, :sp.shape[1]]
    acc = lambda z, v, u, wn, ze, gain, nd: -2 * ze * wn * v - wn ** 2 * z + gain * wn ** 2 * u
    th, q = col(ws, 'th')[:, 0], col(ws, 'q')[:, 0]
    TH = [th]
    for k in range(sp.shape[1] - 1):
        th, q = S.solver_step(th, q, sp[:, k], acc, c)
        TH.append(th)
    return np.array(TH).T


def run_pos_antx(ws, tatt, cart, h):
    # ANT-X blocks in series: position controller theta_sp = h0 ex - h1 vx + h2 int(ex) + h3 dex/dt + h4 -> attitude block -> x
    sp, x, vx = col(ws, 'x_sp'), col(ws, 'x')[:, 0], col(ws, 'vx')[:, 0]
    th, q = col(ws, 'th')[:, 0], col(ws, 'q')[:, 0]
    nd = int(tatt['nd'])
    acc = lambda z, v, u, wn, ze, gain, nd: -2 * ze * wn * v - wn ** 2 * z + gain * wn ** 2 * u
    e0 = sp[:, 0] - x
    ie = (th - h[0] * e0 + h[1] * vx - h[4]) / (h[2] + 1e-12)          # start: setpoint = measured pitch
    buf = [th] * (nd + 1)
    e_prev, TH, X = e0, [th], [x]
    for k in range(sp.shape[1] - 1):
        e = sp[:, k] - x
        ie = ie + e * DT
        ths = np.clip(h[0] * e - h[1] * vx + h[2] * ie + h[3] * (e - e_prev) / DT + h[4], -0.6, 0.6)
        e_prev = e
        buf.append(ths)
        th_old = th
        th, q = S.solver_step(th, q, buf[-1 - nd], acc, tatt)
        x, vx = S.solver_step(x, vx, th_old, S.accel_cart, cart)
        x, vx = np.clip(x, -2, 2), np.clip(vx, -5, 5)
        TH.append(th), X.append(x)
    return np.array(TH).T, np.array(X).T


# ---------------------------------------------------------------- identification (cached per process)
KP, KC = S.KEYS['pitch'], S.KEYS['cart']
bounds = lambda keys: ([S.LOW[k] for k in keys], [S.HIGH[k] for k in keys])
start = lambda keys: [S.START[k] for k in keys]


@lru_cache(maxsize=None)
def att_identify(dof, train):
    tabs = tables(dof, ATT_SETS[dof][train])
    ws = wins(tabs)
    y = np.concatenate([w.th.values for w in ws])
    g, gv = fit_controller(tabs, 'att')
    best = None                                                      # A: delay on a grid 0..100 ms
    for nd in range(6):
        r = least_squares(lambda a: play(run_tatt, ws, dict(wn=a[0], ze=a[1], gain=a[2], nd=nd))[0] - y,
                          [8.0, 0.7, 1.0], bounds=([0.5, 0.05, 0.2], [60, 3, 3]))
        if best is None or r.cost < best[0]:
            best = (r.cost, dict(wn=float(r.x[0]), ze=float(r.x[1]), gain=float(r.x[2]), nd=nd))
    tatt = best[1]
    ind = dict(zip(KP, map(float, least_squares(lambda a: play(run_loop, ws, 'att', g, pitch_solver(dict(zip(KP, a))))[0].ravel() - y,
                                                start(KP), bounds=bounds(KP)).x)))
    w1 = wins(tabs, 50)                                              # direct output error: 1 s windows, input M (as the main study)
    y1 = np.concatenate([w.th.values for w in w1])
    dire = dict(zip(KP, map(float, least_squares(lambda a: play(run_direct, w1, pitch_solver(dict(zip(KP, a))))[0].ravel() - y1,
                                                 start(KP), bounds=bounds(KP)).x)))
    return dict(g=g, ctrl_vaf=gv, tatt=tatt, ind=ind, dire=dire)


@lru_cache(maxsize=None)
def pos_identify(train):
    tabs = tables(2, POS_SETS[train])
    ws = wins(tabs)
    yx, yth = np.concatenate([w.x.values for w in ws]), np.concatenate([w.th.values for w in ws])
    sx, sth = yx.std(), yth.std()
    g, gv = fit_controller(tabs, 'pos')
    # direct constants: pitch from 1 s windows with M in; translation from measured pitch on 5 s windows
    w1 = wins(tabs, 50)
    y1 = np.concatenate([w.th.values for w in w1])
    dire_p = dict(zip(KP, map(float, least_squares(lambda a: play(run_direct, w1, pitch_solver(dict(zip(KP, a))))[0].ravel() - y1,
                                                   start(KP), bounds=bounds(KP)).x)))
    dire_c = dict(zip(KC, map(float, least_squares(lambda a: play(run_direct, ws, None, cart_solver(dict(zip(KC, a))), True)[1].ravel() - yx,
                                                   start(KC), bounds=bounds(KC)).x)))
    # PB indirect: pitch + translation constants fitted with the loop closed, on x and pitch (each scaled by its spread)
    def err_b(a):
        TH, X = play(run_loop, ws, 'pos', g, pitch_solver(dict(zip(KP, a[:4]))), cart_solver(dict(zip(KC, a[4:]))))
        return np.r_[(X.ravel() - yx) / sx, (TH.ravel() - yth) / sth]
    lo, hi = bounds(KP)
    lo2, hi2 = bounds(KC)
    rb = least_squares(err_b, [dire_p[k] for k in KP] + [dire_c[k] for k in KC], bounds=(lo + lo2, hi + hi2))
    ind_p, ind_c = dict(zip(KP, map(float, rb.x[:4]))), dict(zip(KC, map(float, rb.x[4:])))
    # PA ANT-X blocks: attitude block from the attitude doublets, translation from measured pitch, position controller fitted
    tatt = att_identify(2, 'D attitude doublet')['tatt']
    rh = least_squares(lambda h: play(run_pos_antx, ws, tatt, dire_c, h)[1].ravel() - yx, [0.3, 0.3, 0.05, 0.0, 0.0],
                       bounds=([-3, -3, -3, -1, -0.3], [3, 3, 3, 1, 0.3]))
    return dict(g=g, ctrl_vaf=gv, dire_p=dire_p, dire_c=dire_c, ind_p=ind_p, ind_c=ind_c, tatt=tatt, h=list(map(float, rh.x)))


def score(ws, TH, X=None):
    yth = np.concatenate([w.th.values for w in ws])
    r = dict(VAF_pitch=vaf(yth, TH.ravel()), Fit_pitch=fit_pct(yth, TH.ravel()), RMSE_pitch_deg=float(np.degrees(np.sqrt(np.mean((yth - TH.ravel()) ** 2)))))
    if X is not None:
        yx = np.concatenate([w.x.values for w in ws])
        r.update(VAF_x=vaf(yx, X.ravel()), Fit_x=fit_pct(yx, X.ravel()), RMSE_x_cm=float(100 * np.sqrt(np.mean((yx - X.ravel()) ** 2))))
    return r


# ---------------------------------------------------------------- jobs
def job_att_classical(dof, train):
    I = att_identify(dof, train)
    g = I['g']
    rows = []
    for test in ATT_TESTS[dof]:
        ws = wins(tables(dof, [test]))
        if not ws:
            continue
        for name, TH in [('A ANT-X block (setpoint -> pitch)', play(run_tatt, ws, I['tatt'])[0]),
                         ('B indirect (equation + controller, fitted in the loop)', play(run_loop, ws, 'att', g, pitch_solver(I['ind']))[0]),
                         ('C direct constants inside the loop', play(run_loop, ws, 'att', g, pitch_solver(I['dire']))[0]),
                         ('D direct, no loop (logged M in)', play(run_direct, ws, pitch_solver(I['dire']))[0])]:
            rows.append(dict(model=name, test=test, **score(ws, TH)))
    consts = dict(controller=list(map(float, g)), controller_fit_VAF=I['ctrl_vaf'], tatt=I['tatt'], indirect=I['ind'], direct=I['dire'])
    return [dict(r, constants=json.dumps(consts)) for r in rows]


def job_pos_classical(train):
    I = pos_identify(train)
    rows = []
    for test in POS_TESTS:
        ws = wins(tables(2, [test]))
        if not ws:
            continue
        for name, (TH, X) in [('PA ANT-X blocks (position controller -> attitude block -> x)', play(run_pos_antx, ws, I['tatt'], I['dire_c'], I['h'])),
                              ('PB indirect (equations + controller, fitted in the loop)', play(run_loop, ws, 'pos', I['g'], pitch_solver(I['ind_p']), cart_solver(I['ind_c']))),
                              ('PC direct constants inside the loop', play(run_loop, ws, 'pos', I['g'], pitch_solver(I['dire_p']), cart_solver(I['dire_c']))),
                              ('PD direct chain, no loop (logged M in)', play(run_direct, ws, pitch_solver(I['dire_p']), cart_solver(I['dire_c']))),
                              ('x from measured pitch (our constants)', play(run_direct, ws, None, cart_solver(I['dire_c']), True)),
                              ('x from measured pitch (ANT-X constants)', play(run_direct, ws, None, cart_solver(ANTX_CART), True))]:
            r = score(ws, TH, X)
            if name.startswith('x from'):
                r = {k: v for k, v in r.items() if k.endswith('_x') or k.endswith('_cm')}
            rows.append(dict(model=name, test=test, **r))
    consts = {k: (v if not isinstance(v, np.ndarray) else list(map(float, v))) for k, v in I.items()}
    return [dict(r, constants=json.dumps(consts)) for r in rows]


def net_tables(tabs, part):
    # the main-study training tables: pitch u = M felt 20 ms later; cart u = measured pitch
    if part == 'pitch':
        return [pd.DataFrame(dict(z=p.th, v=p.q, u=p.Md)) for p in tabs]
    return [pd.DataFrame(dict(z=p.x, v=p.vx, u=p.th)) for p in tabs]


def job_loop_net(case, model, seed):
    # case: 1-DOF attitude (hover mixed), 2-DOF attitude (attitude doublets), 2-DOF position (position mixed)
    dof, train = {'1-DOF attitude': (1, 'hover mixed'), '2-DOF attitude': (2, 'D attitude doublet'), '2-DOF position': (2, 'position mixed')}[case]
    pos = case == '2-DOF position'
    tabs = tables(dof, POS_SETS[train] if pos else ATT_SETS[dof][train])
    I = pos_identify(train) if pos else att_identify(dof, train)
    cp = (I['ind_p'] if pos else I['ind']) if 'indirect' in model else (I['dire_p'] if pos else I['dire'])
    cc = (I['ind_c'] if 'indirect' in model else I['dire_c']) if pos else None
    w_phys = 0.0 if model == 'FNN' else 1.0
    pnet = S.train_pinc(net_tables(tabs, 'pitch'), S.EQ['pitch'][1], cp, seed=seed, w_phys=w_phys)
    cnet = S.train_pinc(net_tables(tabs, 'cart'), S.EQ['cart'][1], cc, seed=seed, w_phys=w_phys) if pos else None
    rows = []
    for test in (POS_TESTS if pos else ATT_TESTS[dof]):
        ws = wins(tables(dof, [test]))
        if not ws:
            continue
        TH, X = play(run_loop, ws, 'pos' if pos else 'att', I['g'], net_step(pnet), net_step(cnet) if pos else None)
        rows.append(dict(model=model, setup='inside the identified loop (setpoint in)', test=test, **score(ws, TH, X if pos else None)))
        TH, X = play(run_direct, ws, net_step(pnet), net_step(cnet) if pos else None)
        rows.append(dict(model=model, setup='direct, no loop (logged M in)', test=test, **score(ws, TH, X if pos else None)))
    return rows


def residual_stats(e, u):
    e, u = e - e.mean(), u - u.mean()
    band = 1.96 / np.sqrt(len(e))
    ac = np.array([np.sum(e[L:] * e[:-L]) / np.sum(e * e) for L in range(1, 21)])
    xc = np.array([np.sum(e[L:] * u[:len(u) - L]) / np.sqrt(np.sum(e * e) * np.sum(u * u)) for L in range(0, 21)])
    return dict(autocorr_inside_band_pct=100 * float(np.mean(np.abs(ac) < band)), crosscorr_inside_band_pct=100 * float(np.mean(np.abs(xc) < band)),
                autocorr_lag1=float(ac[0]))


BODE_F = {'pitch': [0.3, 0.5, 0.7, 1.0, 1.5, 2.0, 3.0, 4.0], 'cart': [0.05, 0.1, 0.2, 0.3, 0.5, 0.7, 1.0]}
CHIRP = {(1, 'pitch'): 'V3 long chirp', (2, 'pitch'): 'V7 long position chirp', (2, 'cart'): 'V7 long position chirp'}


def bode(u, y, part):
    # frequency response u -> y (Welch, 50 Hz), gain in dB and phase in deg at fixed frequencies
    kw = dict(fs=1 / DT, nperseg=512 if part == 'cart' else 128)
    f, Puy = signal.csd(u, y, **kw)
    _, Puu = signal.welch(u, **kw)
    H = Puy / Puu
    out = {}
    for fq in BODE_F[part]:
        i = int(np.argmin(abs(f - fq)))
        out[f'gain_dB_{fq:g}Hz'] = float(20 * np.log10(abs(H[i]) + 1e-12))
        out[f'phase_deg_{fq:g}Hz'] = float(np.degrees(np.angle(H[i])))
    return out


def job_validation(dof, part, model, seed):
    # trained on all mixed (as the main study), tested on the V flights; free run on the main-study windows (1 s pitch, 5 s x)
    tr = S.group_pieces(dof, part, S.train_groups(dof, 'all mixed'))
    c = S.output_error(dof, part, 'all mixed')
    if model == 'output error':
        free = lambda ws: S.run_windows_solver(ws, S.EQ[part][0], c)
        one = lambda z, v, u, ub: S.solver_step(z, v, u, S.EQ[part][0], c)
    else:
        net = S.train_pinc(tr, S.EQ[part][1], c, seed=seed, w_phys=0.0 if model == 'FNN' else 1.0)
        free = lambda ws: S.run_windows_net(ws, net)
        one = net_step(net)
    rows = []
    for g in [g for g in S.GROUPS[dof] if g.startswith('V')]:
        tabs = S.group_pieces(dof, part, [g])
        ws = S.windows(tabs, S.WIN[(dof, part)])          # main-study windows: 1 s pitch, 5 s x
        y = np.concatenate([w.z.values for w in ws])
        yh = np.concatenate(free(ws))
        e1, u1 = [], []                                   # one-step-ahead residuals
        for p in tabs:
            z1, _ = one(p.z.values[:-1], p.v.values[:-1], p.u.values[:-1], np.r_[p.u.values[0], p.u.values[:-2]])
            e1.append(p.z.values[1:] - z1), u1.append(p.u.values[:-1])
        e1, u1 = np.concatenate(e1), np.concatenate(u1)
        r = dict(model=model, test=g, VAF=vaf(y, yh), Fit=fit_pct(y, yh),
                 RMSE=float((np.degrees if part == 'pitch' else (lambda a: 100 * a))(np.sqrt(np.mean((y - yh) ** 2)))),
                 one_step_rms=float(np.sqrt(np.mean(e1 ** 2))), **residual_stats(e1, u1))
        if model == 'output error':                       # AIC = N log(sigma^2) + 2 p (one-step residuals, p = 4 constants)
            r['AIC'] = float(len(e1) * np.log(np.mean(e1 ** 2)) + 2 * 4)
        if g == CHIRP[(dof, part)]:                       # Bode from the long chirp: measured vs model (free-run windows)
            u = np.concatenate([w.u.values for w in ws])
            r.update({f'meas_{k}': v for k, v in bode(u, y, part).items()})
            r.update({f'model_{k}': v for k, v in bode(u, yh, part).items()})
        rows.append(r)
    return rows


def all_jobs():
    jobs = []
    add = lambda **j: jobs.append(j)
    for dof in (1, 2):
        for tr in ATT_SETS[dof]:
            add(kind='att_classical', dof=dof, train=tr, model='classical', seed=-1, cost=15)
    for tr in POS_SETS:
        add(kind='pos_classical', dof=2, train=tr, model='classical', seed=-1, cost=60)
    for case in ['1-DOF attitude', '2-DOF attitude', '2-DOF position']:
        for model in ['PINC (output-error constants)', 'PINC (indirect constants)', 'FNN']:
            for seed in SEEDS:
                add(kind='loop_net', dof=2 if '2-DOF' in case else 1, train=case, model=model, seed=seed, cost=70 if 'position' in case else 25)
    for dof, part in S.CASES:
        add(kind='validation', dof=dof, part=part, train='all mixed', model='output error', seed=-1, cost=5)
        for model in ['PINC (output-error constants)', 'FNN']:
            for seed in SEEDS:
                add(kind='validation', dof=dof, part=part, train='all mixed', model=model, seed=seed, cost=8)
    for j in jobs:
        j['id'] = f"extra|{j['kind']}|{j['dof']}|{j.get('part', '')}|{j['train']}|{j['model']}|{j['seed']}"
    return jobs


def run_job(j):
    t0 = time.perf_counter()
    try:
        k = j['kind']
        if k == 'att_classical':
            rows = job_att_classical(j['dof'], j['train'])
        elif k == 'pos_classical':
            rows = job_pos_classical(j['train'])
        elif k == 'loop_net':
            rows = job_loop_net(j['train'], j['model'], j['seed'])
        else:
            rows = job_validation(j['dof'], j['part'], j['model'], j['seed'])
    except Exception as e:
        import traceback
        return [dict(id='ERROR|' + j['id'], error=repr(e), trace=traceback.format_exc()[-800:])]
    base = {a: j[a] for a in ('id', 'kind', 'dof', 'train', 'seed')}
    base.update(part=j.get('part', ''), secs=round(time.perf_counter() - t0, 1))
    return [{**base, **{a: (round(b, 6) if isinstance(b, float) else b) for a, b in r.items()}} for r in rows]


if __name__ == '__main__':
    task, ntasks = int(sys.argv[2]), int(sys.argv[3])
    jobs = all_jobs()
    if QUICK:                                             # one job of every kind
        seen, keep = set(), []
        for j in jobs:
            key = (j['kind'], j['dof'], j.get('part'), j['train'] if j['kind'] == 'loop_net' else '')
            if key not in seen:
                seen.add(key), keep.append(j)
        jobs = keep
    if task < 0:
        print(len(jobs), 'extra jobs | about', sum(j['cost'] for j in jobs) // 60, 'core-hours'); sys.exit()
    out = 'results_test' if QUICK else 'results_extra'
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
    print('extra task', task, ':', len(mine), 'jobs to run', flush=True)
    with Pool(int(os.environ.get('NCORES', 4))) as p, open(f'{out}/extra_task_{task:03d}_{int(time.time())}.jsonl', 'w') as f:
        for rows in p.imap(run_job, mine):
            for r in rows:
                f.write(json.dumps(r) + '\n')
            f.flush()
            print(rows[0]['id'], rows[0].get('secs', rows[0].get('error')), flush=True)
    print('extra task', task, 'done', flush=True)
