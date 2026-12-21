"""Next study (Dec 2026, fourth HPC run). Builds on dec2026_indirect.py (same flights, controller, loop and scores).

Kinds of jobs
  wide       PINC whose physics (collocation) points cover the system limits instead of the training range + 20 %:
             pitch +-50 deg (rod contact), rate +-600 deg/s (controller clip), M +-0.65 (controller saturation in our units),
             x +-0.33 m (rail), v +-3.5 m/s (controller clip). Never taken from the test flights.
  ind_ipinn  indirect inverse PINN: the identified controller sits inside the physics loss, so M(t) is computed from the
             network's own pitch, rate, x, v and the logged setpoint (integrals summed over the time grid). Its constants
             are then used by the solver and by a PINC, both scored in the loop.
  weights    one shared list of data : physics weight ratios (0.01 ... 10000) for PINC (indirect constants) and the
             inverse PINN (direct form, its constants scored with the solver in the loop)
  incomplete the equation with one part missing (no spring / no delay / no friction): indirect constants refitted for
             the reduced equation; solver vs PINC vs PINC that learns its constants
  bigstep    1-DOF, logged M in: one model step of 0.02 / 0.04 / 0.10 s (M averaged over the step). PINC trained for that
             step vs the solver with one RK4 step and with fine steps; VAF and computing time per 5 s rollout
  delay_pinc PINC that learns the motor delay tau with its constants (inputs M_k, M_k-1, M_k-2 without delay; the physics
             loss reads M(t - tau) by linear interpolation)
"""
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'test'
import dec2026_indirect as I                      # reads 'test' / 'full' from argv (and dec2026_study / dec2026_extra with it)
S, X = I.S, I.X

DT = S.DT
SEEDS = list(range(2 if QUICK else 20))
KP, KC = I.KP, I.KC
EPOCHS = S.EPOCHS
INV_STEPS = S.INV_STEPS
LIMITS = {'pitch': dict(z=np.radians(50), v=np.radians(600), u=0.65),
          'cart': dict(z=0.33, v=3.5, u=np.radians(50))}
RATIOS = [0.01, 0.1, 1, 10, 100, 1000, 10000]
SWEEP_SETS = ['all mixed', 'attitude doublets']
VARIANTS = {'no spring': dict(fix_p=dict(k=0.0)), 'no delay': dict(delay=0), 'no friction': dict(fix_c=dict(Fc=0.0))}
STEPS = [1, 2, 5]                                 # model step = 0.02 / 0.04 / 0.10 s
BIG_SETS = ['steps + chirps + doublets', 'open loop only (impulses + doublet M injections)']


# ---------------------------------------------------------------- PINC training (copy of the main study's, with options)
def train_pinc(tables, accel, constants, seed=0, epochs=EPOCHS, lr=1e-3, w_phys=1.0, n_phys=2000, learn=None,
               limits=None, stride=1, n_pairs=None, init=None):
    # limits: collocation box from the system limits (else training range + 20 %); stride: one model step = stride x 0.02 s
    # (input = M averaged over the step); learn = start values -> constants trained with the network
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = []
    for p in tables:
        z, v, u = p.z.values, p.v.values, p.u.values
        if stride > 1:
            n = len(u) // stride
            z, v = z[:n * stride:stride], v[:n * stride:stride]
            u = u[:n * stride].reshape(n, stride).mean(1)
        if len(z) < 3:
            continue
        rows.append(np.column_stack([z[1:-1], v[1:-1], u[1:-1], u[:-2], z[2:], v[2:]]))
    A = np.vstack(rows)
    if n_pairs is not None:                                       # sparse data: only this many one-step examples, at random
        A = A[rng.choice(len(A), min(n_pairs, len(A)), replace=False)]
    z0, v0, u0, ub0, z1, v1 = [torch.tensor(A[:, i], dtype=torch.float32).view(-1, 1) for i in range(6)]
    h = DT * stride
    d = (A[:, 4:6] - A[:, :2]).std(0) + 1e-9
    if limits is None:
        low, high = A[:, :4].min(0), A[:, :4].max(0)
        pad = 0.2 * (high - low)
        low, high = low - pad, high + pad
    else:
        high = np.array([limits['z'], limits['v'], limits['u'], limits['u']])
        low = -high
    net = S.StepNet(mean=A[:, :4].mean(0), std=A[:, :4].std(0) + 1e-6, change=d)
    if init is not None:                                          # fine-tuning: start from an already trained network
        net.load_state_dict(init.state_dict()); net.mean, net.std, net.change = init.mean, init.std, init.change
    hat = {}
    if learn:
        hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(max(x, 1e-3)) if k in S.POSITIVE else x))) for k, x in learn.items()}
    fixed = {k: v for k, v in (constants or {}).items() if k not in hat}
    now = lambda: {**fixed, **{k: (p.exp() if k in S.POSITIVE else p) for k, p in hat.items()}}
    opt = torch.optim.Adam(list(net.parameters()) + list(hat.values()), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 20)
    for i in range(epochs):
        opt.zero_grad()
        z, v = net(z0, v0, u0, ub0, torch.full_like(z0, h))
        data = (((z - z1) / d[0]) ** 2).mean() + (((v - v1) / d[1]) ** 2).mean()
        z, v = net(z0, v0, u0, ub0, torch.zeros_like(z0))
        start = (((z - z0) / d[0]) ** 2).mean() + (((v - v0) / d[1]) ** 2).mean()
        physics = torch.tensor(0.0)
        if w_phys > 0:
            made_up = [torch.tensor(rng.uniform(low[j], high[j], n_phys), dtype=torch.float32).view(-1, 1) for j in range(4)]
            dt = torch.tensor(rng.uniform(0, h, n_phys), dtype=torch.float32).view(-1, 1).requires_grad_(True)
            z, v = net(*made_up, dt)
            dz, dv = S.derivative(z, dt), S.derivative(v, dt)
            physics = (((dz - v) * h / d[0]) ** 2).mean() + (((dv - accel(z, v, made_up[2], **now())) * h / d[1]) ** 2).mean()
        loss = data + start + w_phys * physics
        loss.backward()
        opt.step()
        sched.step()
    if learn:
        return net, {k: float(x.detach() if torch.is_tensor(x) else x) for k, x in now().items()}
    return net


def series(dof, tabs, P, C, seed, ucol='Md', **kw):
    # pitch network (input M) and, for 2-DOF, translation network (input pitch), as in dec2026_indirect.train_series
    mk = lambda c: (lambda p: pd.DataFrame(dict(t=p.t, z=p.th, v=p.q, u=p[c])))
    learn = kw.pop('learn', None)
    lp = {k: S.START[k] for k in KP if k not in (kw.get('fix_p') or {})} if learn else None
    lc = {k: S.START[k] for k in KC if k not in (kw.get('fix_c') or {})} if learn else None
    fp, fc = kw.pop('fix_p', None) or {}, kw.pop('fix_c', None) or {}
    out = train_pinc([mk(ucol)(p) for p in tabs], S.accel_pitch, {**(P or {}), **fp}, seed=seed, learn=lp, limits=kw.get('lim_p'),
                     w_phys=kw.get('w_phys', 1.0), n_pairs=kw.get('n_pairs'))
    pnet, P2 = out if learn else (out, P)
    cnet, C2 = None, C
    if dof == 2:
        out = train_pinc([I.ctab(p) for p in tabs], S.accel_cart_torch, {**(C or {}), **fc}, seed=seed, learn=lc,
                         limits=kw.get('lim_c'), w_phys=kw.get('w_phys', 1.0), n_pairs=kw.get('n_pairs'))
        cnet, C2 = out if learn else (out, C)
    return I.series_net(pnet, cnet), dict(pitch=P2, cart=C2)


def with_delay(plant, delay, ucol):
    plant.delay, plant.ucol = delay, ucol
    return plant


# ---------------------------------------------------------------- 1: wide collocation
def job_wide(dof, train, model, seed):
    Id = I.identify(dof, train)
    tabs = I.train_tables(dof, train)
    if 'learns' in model:
        plant, consts = series(dof, tabs, None, None, seed, learn=True, lim_p=LIMITS['pitch'], lim_c=LIMITS['cart'])
        return [dict(r, constants=json.dumps(consts)) for r in I.evaluate(dof, plant, model + ', wide collocation')]
    ind = 'indirect' in model
    P, C = (Id['ind_pitch'], Id['ind_cart']) if ind else (Id['oe_pitch'], Id['oe_cart'])
    if P is None:
        return []
    plant, _ = series(dof, tabs, P, C, seed, lim_p=LIMITS['pitch'], lim_c=LIMITS['cart'])
    return I.evaluate(dof, plant, model + ', wide collocation')


def job_wide_sparse(model, n_pairs, seed):
    # few data: 2-DOF all mixed, n_pairs one-step examples per network; wide vs data-range collocation vs FNN
    Id = I.identify(2, 'all mixed')
    tabs = I.train_tables(2, 'all mixed')
    lim = dict(lim_p=LIMITS['pitch'], lim_c=LIMITS['cart']) if 'wide' in model else {}
    plant, _ = series(2, tabs, Id['ind_pitch'], Id['ind_cart'], seed, n_pairs=n_pairs,
                      w_phys=0.0 if model == 'FNN' else 1.0, **lim)
    return [dict(r, n_pairs=n_pairs) for r in I.evaluate(2, plant, model)]


# ---------------------------------------------------------------- 2: indirect inverse PINN
def ctrl_torch(G, mode, w, th, q, x, v, Mmax):
    # the identified controller on the network's own signals (torch, whole window at once); returns M at every row
    T = lambda c: torch.tensor(w[c].values, dtype=torch.float32).view(-1, 1)
    if mode == 'att':
        ths = T('th_sp')
    else:
        v_sp = torch.clamp(G['Kx'] * (T('x_sp') - x) + T('v_sp'), -3.5, 3.5)
        ev = v_sp - v
        I2 = float(w.I2.iloc[0]) + torch.cumsum(ev, 0) * DT
        Fx = torch.clamp(G['Kv'] * ev + G['Kiv'] * I2, -14.1, 14.1)
        ths = G['th0'] - torch.atan(Fx / 3.525)
    e = torch.clamp(G['Ka'] * (ths - th), -np.radians(600), np.radians(600)) - q
    I1 = float(w.I1.iloc[0]) + torch.cumsum(e, 0) * DT
    e_prev = torch.cat([torch.full((1, 1), float(w.e_prev.iloc[0])), e[:-1]], 0)
    return torch.clamp(G['Kp'] * e + G['Ki'] * I1 + G['Kd'] * (e - e_prev) / DT, -Mmax, Mmax)


def train_ind_ipinn(w, dof, seed, steps=INV_STEPS, w_data=S.W_DATA, learn_tau=False, tau0=0.010, n_data=None, noise=0.0):
    torch.manual_seed(seed)
    mode = w['mode'].iloc[0]
    Cc = I.controller(dof, mode)
    G, Mmax = Cc['G'], Cc['Mmax']
    t = w.t.values - w.t.values[0]
    tt = S.T_(t)
    rng = np.random.default_rng(seed + 1000)
    th_v, x_v = w.th.values.copy(), w.x.values - w.x.values[0]
    if noise:                                                     # + noise of this fraction of the signal std (data only)
        th_v = th_v + noise * th_v.std() * rng.standard_normal(len(th_v))
        x_v = x_v + noise * x_v.std() * rng.standard_normal(len(x_v))
    th_m, x_m = S.T_(th_v), S.T_(x_v)
    keep = torch.arange(len(th_v)) if n_data is None else torch.tensor(np.sort(rng.choice(len(th_v), max(n_data, 2), replace=False)))
    net = S.TimeNet(t[-1], S.SCALE, outputs=2 if dof == 2 else 1)
    keys = KP + (KC if dof == 2 else ())
    hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(max(S.START[k], 1e-3)) if k in S.POSITIVE else S.START[k]))) for k in keys}
    now = lambda: {k: (p.exp() if k in S.POSITIVE else p) for k, p in hat.items()}
    a_tau = torch.nn.Parameter(torch.tensor(float(np.log(tau0 / (2 * DT - tau0)))))   # tau = 2 DT sigmoid(a), 0..40 ms
    opt = torch.optim.Adam(list(net.parameters()) + list(hat.values()) + ([a_tau] if learn_tau else []), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3 / 20)
    M0 = torch.full((1, 1), float(w.M.iloc[0]))
    for i in range(steps):
        opt.zero_grad()
        tp = tt.clone().requires_grad_(True)
        out = net(tp)
        th = out[:, 0:1]
        q = S.derivative(th, tp)
        qd = S.derivative(q, tp)
        c = now()
        if dof == 2:
            x = out[:, 1:2] + float(w.x.iloc[0])
            v = S.derivative(out[:, 1:2], tp)
            vd = S.derivative(v, tp)
        else:
            x = v = torch.zeros_like(th)
        M = ctrl_torch(G, mode, w, th, q, x, v, Mmax)
        M1 = torch.cat([M0, M[:-1]], 0)                           # M one step (20 ms) earlier
        if learn_tau:                                             # M(t - tau): hat interpolation of M_k, M_k-1, M_k-2
            r = 2 * torch.sigmoid(a_tau)                          # tau / DT in [0, 2]
            M2 = torch.cat([M0, M1[:-1]], 0)
            Mf = torch.relu(1 - r) * M + (1 - (r - 1).abs()) * M1 + torch.relu(r - 1) * M2
        else:
            Mf = M1                                               # felt one step (20 ms) later
        phys = (((qd - S.accel_pitch(th, q, Mf, **{k: c[k] for k in KP})) / S.SCALE) ** 2).mean()
        data = (((th[keep] - th_m[keep]) / S.SCALE) ** 2).mean()
        if dof == 2:
            phys = phys + (((vd - S.accel_cart_torch(x, v, th, **{k: c[k] for k in KC})) / S.SCALE) ** 2).mean()
            data = data + (((out[keep, 1:2] - x_m[keep]) / S.SCALE) ** 2).mean()
        (phys + w_data * data).backward()
        opt.step()
        sched.step()
    out = {k: float(x.detach()) for k, x in now().items()}
    if learn_tau:
        out['tau_ms'] = float(1000 * 2 * DT * torch.sigmoid(a_tau).detach())
    return out


def tau_mix(tau_ms):
    r = min(max(tau_ms / 1000 / DT, 0.0), 2.0)
    return lambda a, b, c: max(1 - r, 0) * a + (1 - abs(r - 1)) * b + max(r - 1, 0) * c


def tau_solver(P, C, tau_ms, base=None):
    # model fed with M(t - tau) built from the raw M history (u = M_k, ub = M_k-1, ubb = M_k-2), any tau in 0..40 ms
    base = base or I.series_solver(P, C)
    r = min(max(tau_ms / 1000 / DT, 0.0), 2.0)
    mix = lambda a, b, c: max(1 - r, 0) * a + (1 - abs(r - 1)) * b + max(r - 1, 0) * c

    def step(s, u, ub, th_b, ubb=None, **kw):
        ubb = ub if ubb is None else ubb
        uf = mix(u, ub, ubb)
        return base(s, uf, mix(ub, ubb, ubb), th_b, ubb=mix(ubb, ubb, ubb))
    return with_delay(step, 0, 'M')


def busiest(ws, n=3):
    ws = sorted(ws, key=lambda w: -w.th.std())
    return ws[:n]


def job_ind_ipinn(dof, train, seed):
    tabs = I.train_tables(dof, train)
    ws = busiest([w for w in I.wins([p for p in tabs if 'mode' in p]) if len(w) == I.W])
    fits = [train_ind_ipinn(w, dof, seed) for w in ws]
    c = {k: float(np.mean([f[k] for f in fits])) for k in fits[0]}
    P, C = {k: c[k] for k in KP}, ({k: c[k] for k in KC} if dof == 2 else None)
    consts = json.dumps(dict(pitch=P, cart=C, per_window=fits))
    plant, _ = series(dof, tabs, P, C, seed)
    rows = ([dict(r, constants=consts) for r in I.evaluate(dof, I.series_solver(P, C), 'solver (indirect inverse-PINN constants)')] +
            [dict(r, constants=consts) for r in I.evaluate(dof, plant, 'PINC (indirect inverse-PINN constants)')])
    # same, with the delay learned inside the indirect inverse PINN (start 10 ms, range 0..40 ms)
    fits = [train_ind_ipinn(w, dof, seed, learn_tau=True) for w in ws]
    c = {k: float(np.mean([f[k] for f in fits])) for k in fits[0]}
    P, C = {k: c[k] for k in KP}, ({k: c[k] for k in KC} if dof == 2 else None)
    consts = json.dumps(dict(pitch=P, cart=C, tau_ms=c['tau_ms'], per_window=fits))
    rows += [dict(r, constants=consts, tau_ms=c['tau_ms']) for r in
             I.evaluate(dof, tau_solver(P, C, c['tau_ms']), 'solver (indirect inverse-PINN constants and learned delay)')]
    mix = tau_mix(c['tau_ms'])                                    # PINC trained on M(t - tau) with the same constants
    tabs_tau = []
    for p in tabs:
        p = p.copy()
        m = p.M.values
        p['Mtau'] = mix(m, np.r_[m[:1], m[:-1]], np.r_[m[:2], m[:-2]])
        tabs_tau.append(p)
    pl, _ = series(dof, tabs_tau, P, C, seed, ucol='Mtau')
    rows += [dict(r, constants=consts, tau_ms=c['tau_ms']) for r in
             I.evaluate(dof, tau_solver(P, C, c['tau_ms'], base=pl), 'PINC (indirect inverse-PINN constants and learned delay)')]
    return rows


def job_ind_ipinn_few(n_pairs, noise, seed):
    # indirect inverse PINN, 2-DOF all mixed: n_pairs measured points in the data loss (split over the 3 windows) or noisy data
    tabs = I.train_tables(2, 'all mixed')
    ws = busiest([w for w in I.wins([p for p in tabs if 'mode' in p]) if len(w) == I.W])
    nd = None if n_pairs is None else max(n_pairs // len(ws), 2)
    fits = [train_ind_ipinn(w, 2, seed, n_data=nd, noise=noise) for w in ws]
    c = {k: float(np.mean([f[k] for f in fits])) for k in fits[0]}
    P, C = {k: c[k] for k in KP}, {k: c[k] for k in KC}
    return [dict(r, n_pairs=n_pairs, noise=noise, constants=json.dumps(dict(pitch=P, cart=C))) for r in
            I.evaluate(2, I.series_solver(P, C), 'solver (indirect inverse-PINN constants)')]


def job_weights_ind_ipinn(train, ratio, seed):
    # indirect inverse PINN with data weight = ratio (physics weight 1), fixed 20 ms delay -> solver in the loop
    tabs = I.train_tables(2, train)
    ws = busiest([w for w in I.wins([p for p in tabs if 'mode' in p]) if len(w) == I.W])
    fits = [train_ind_ipinn(w, 2, seed, w_data=ratio) for w in ws]
    c = {k: float(np.mean([f[k] for f in fits])) for k in fits[0]}
    P, C = {k: c[k] for k in KP}, {k: c[k] for k in KC}
    return [dict(r, ratio=ratio, constants=json.dumps(dict(pitch=P, cart=C))) for r in
            I.evaluate(2, I.series_solver(P, C), 'solver (indirect inverse-PINN constants)')]


# ---------------------------------------------------------------- 3: weight sweep (ratio = data weight / physics weight)
def job_weights(train, model, ratio, seed):
    tabs = I.train_tables(2, train)
    if model == 'PINC (indirect constants)':
        Id = I.identify(2, train)
        plant, _ = series(2, tabs, Id['ind_pitch'], Id['ind_cart'], seed, w_phys=1.0 / ratio)   # data weight 1
        rows = I.evaluate(2, plant, model)
    else:                                                         # inverse PINN, direct form, data weight = ratio
        P = S.inverse_pinn([I.ptab(p) for p in tabs], 'pitch', KP, S.START, seed, w_data=ratio)
        C = S.inverse_pinn([I.ctab(p) for p in tabs], 'cart', KC, S.START, seed, w_data=ratio)
        rows = [dict(r, constants=json.dumps(dict(pitch=P, cart=C))) for r in I.evaluate(2, I.series_solver(P, C), 'solver (inverse-PINN constants)')]
    return [dict(r, ratio=ratio) for r in rows]


# ---------------------------------------------------------------- 4: incomplete equation
from functools import lru_cache


@lru_cache(maxsize=None)
def identify_reduced(train, variant, dof=2):
    # indirect constants for the reduced equation (fixed parts held at 0; no delay = M reaches the motors at once)
    from scipy.optimize import least_squares
    V = VARIANTS[variant]
    fp, fc, d = V.get('fix_p', {}), V.get('fix_c', {}), V.get('delay', 1)
    ucol = 'M' if d == 0 else 'Md'
    tabs = I.train_tables(dof, train)
    P_oe = S.fit_oe(S.windows([pd.DataFrame(dict(t=p.t, z=p.th, v=p.q, u=p[ucol])) for p in tabs], 50), 'pitch',
                    tuple(k for k in KP if k not in fp), S.START, fixed=fp)
    C_oe = (S.fit_oe(S.windows([I.ctab(p) for p in tabs], 250), 'cart', tuple(k for k in KC if k not in fc), S.START, fixed=fc)
            if dof == 2 else {})
    ws = I.wins([p for p in tabs if 'mode' in p])                 # loop windows: flights with the controller on
    yth = np.concatenate([w.th.values for w in ws])
    yx = np.concatenate([w.x.values for w in ws]) if dof == 2 else None
    kp, kc = [k for k in KP if k not in fp], ([k for k in KC if k not in fc] if dof == 2 else [])

    def err(a):
        P, C = {**fp, **dict(zip(kp, a[:len(kp)]))}, ({**fc, **dict(zip(kc, a[len(kp):]))} if dof == 2 else None)
        pred = np.vstack(I.play(I.run_loop, ws, dof, with_delay(I.series_solver(P, C), d, ucol)))
        e = (pred[:, 0] - yth) / yth.std()
        return np.r_[e, (pred[:, 2] - yx) / yx.std()] if dof == 2 else e

    lo, hi = I.bounds(kp + kc)
    a0 = np.clip([P_oe[k] for k in kp] + [C_oe[k] for k in kc], lo, hi)
    r = least_squares(err, a0, bounds=(lo, hi), max_nfev=30 if QUICK else None)
    return ({**fp, **dict(zip(kp, map(float, r.x[:len(kp)])))},
            ({**fc, **dict(zip(kc, map(float, r.x[len(kp):])))} if dof == 2 else None), d, ucol)


def job_incomplete(train, variant, model, seed, dof=2):
    V = VARIANTS[variant]
    P, C, d, ucol = identify_reduced(train, variant, dof)
    tabs = I.train_tables(dof, train)
    fp, fc = V.get('fix_p') or {}, V.get('fix_c') or {}
    if model == 'solver (indirect constants)':
        plant, consts = I.series_solver(P, C), dict(pitch=P, cart=C)
    elif model == 'inverse PINN':                                 # direct inverse PINN on the reduced equation -> solver
        P = {**fp, **S.inverse_pinn([pd.DataFrame(dict(t=p.t, z=p.th, v=p.q, u=p[ucol])) for p in tabs], 'pitch',
                                    tuple(k for k in KP if k not in fp), S.START, seed)}
        C = {**fc, **S.inverse_pinn([I.ctab(p) for p in tabs], 'cart', tuple(k for k in KC if k not in fc), S.START, seed)} if dof == 2 else None
        plant, consts = I.series_solver(P, C), dict(pitch=P, cart=C)
        model = 'solver (inverse-PINN constants)'
    else:
        plant, consts = series(dof, tabs, P, C, seed, ucol=ucol, learn='learns' in model, fix_p=V.get('fix_p'), fix_c=V.get('fix_c'))
    rows = I.evaluate(dof, with_delay(plant, d, ucol), model)
    return [dict(r, variant=variant, constants=json.dumps(consts)) for r in rows]


# ---------------------------------------------------------------- 5: big model steps (1-DOF, logged M in)
def coarse(ws, stride):
    # windows resampled to one row per model step; M averaged over the step (M felt 20 ms later, as all direct models)
    out = []
    for w in ws:
        n = len(w) // stride
        if n < 3:
            continue
        out.append(pd.DataFrame(dict(th=w.th.values[:n * stride:stride], q=w.q.values[:n * stride:stride],
                                     u=w.Md.values[:n * stride].reshape(n, stride).mean(1))))
    return out


def free_run(ws, step):
    by, out = {}, [None] * len(ws)
    for i, w in enumerate(ws):
        by.setdefault(len(w), []).append(i)
    for idx in by.values():
        U = np.array([ws[i].u.values for i in idx])
        z, v = np.array([ws[i].th.values[0] for i in idx]), np.array([ws[i].q.values[0] for i in idx])
        Z = [z]
        for k in range(U.shape[1] - 1):
            z, v = step(z, v, U[:, k], U[:, k - 1] if k else U[:, 0])
            z, v = np.clip(z, -1, 1), np.clip(v, -20, 20)
            Z.append(z)
        Z = np.array(Z).T
        for j, i in enumerate(idx):
            out[i] = Z[j]
    return out


def solver_k(c, h, sub, accel=None):
    def step(z, v, u, ub):
        for _ in range(sub):
            z, v = rk4(z, v, u, c, h / sub, accel)
        return z, v
    return step


def rk4(z, v, u, c, h, accel=None):
    f = lambda z, v: (accel or S.accel_pitch)(z, v, u, **c)
    a1 = f(z, v)
    a2 = f(z + h / 2 * v, v + h / 2 * a1)
    a3 = f(z + h / 2 * (v + h / 2 * a1), v + h / 2 * a2)
    a4 = f(z + h * (v + h / 2 * a2), v + h * a3)
    return z + h * (v + h / 6 * (a1 + a2 + a3)), v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)


def net_k(net, h):
    def step(z, v, u, ub):
        with torch.no_grad():
            T = lambda a: torch.tensor(np.asarray(a, dtype=np.float32).reshape(-1, 1))
            z1, v1 = net(T(z), T(v), T(u), T(ub), torch.full((len(np.atleast_1d(z)), 1), h))
        return z1.numpy()[:, 0], v1.numpy()[:, 0]
    return step


BIG_TESTS = ['impulses (motors off)', 'steps', 'chirps', 'doublets: open-loop M injections', 'validation impulses',
             'validation steps', 'validation long chirp', 'validation step + chirp']


def job_bigstep(train, model, stride, seed):
    Id = I.identify(1, train)
    P = Id['oe_pitch']
    h = DT * stride
    if model in ('PINC (output-error constants)', 'FNN'):
        net = train_pinc([I.ptab(p) for p in I.train_tables(1, train)], S.accel_pitch, P, seed=seed, stride=stride,
                         w_phys=0.0 if model == 'FNN' else 1.0)
        steps = {model: net_k(net, h)}
    else:
        steps = {'solver, one RK4 step per model step': solver_k(P, h, 1),
                 'solver, fine (4 RK4 sub-steps per 0.02 s)': solver_k(P, h, 4 * stride)}
    rows = []
    for name, step in steps.items():
        for test in BIG_TESTS:
            ws = coarse(I.wins(I.loop_tables(1, test)), stride)
            if not ws:
                continue
            t0 = time.perf_counter()
            pred = free_run(ws, step)
            secs = time.perf_counter() - t0
            y, yh = np.concatenate([w.th.values for w in ws]), np.concatenate(pred)
            rows.append(dict(model=name, setup='direct (logged M in)', test=test, step_s=h, VAF_pitch=S.vaf(y, yh),
                             RMSE_pitch_deg=float(np.degrees(np.sqrt(np.mean((y - yh) ** 2)))),
                             ms_per_5s_rollout=1000 * secs / len(ws)))
    return rows


CART_TESTS = list(I.TESTS[2])


def job_bigstep_cart(model, stride, seed):
    # 2-DOF translation part x, measured pitch in (no loop), model step 0.02 / 0.04 / 0.10 s; trained on all mixed
    Id = I.identify(2, 'all mixed')
    C = Id['oe_cart']
    h = DT * stride
    if model in ('PINC (output-error constants)', 'FNN'):
        net = train_pinc([I.ctab(p) for p in I.train_tables(2, 'all mixed')], S.accel_cart_torch, C, seed=seed, stride=stride,
                         w_phys=0.0 if model == 'FNN' else 1.0)
        steps = {model: net_k(net, h)}
    else:
        steps = {'solver, one RK4 step per model step': solver_k(C, h, 1, S.accel_cart),
                 'solver, fine (4 RK4 sub-steps per 0.02 s)': solver_k(C, h, 4 * stride, S.accel_cart)}
    rows = []
    for name, step in steps.items():
        for test in CART_TESTS:
            ws = []
            for w in I.wins(I.loop_tables(2, test)):
                n = len(w) // stride
                if n >= 3:
                    ws.append(pd.DataFrame(dict(th=w.x.values[:n * stride:stride], q=w.vx.values[:n * stride:stride],
                                                u=w.th.values[:n * stride].reshape(n, stride).mean(1))))
            if not ws:
                continue
            t0 = time.perf_counter()
            pred = free_run(ws, step)
            secs = time.perf_counter() - t0
            y, yh = np.concatenate([w.th.values for w in ws]), np.concatenate(pred)
            rows.append(dict(model=name, setup='direct (measured pitch in)', test=test, step_s=h, VAF_x=S.vaf(y, yh),
                             RMSE_x_cm=float(100 * np.sqrt(np.mean((y - yh) ** 2))), ms_per_5s_rollout=1000 * secs / len(ws)))
    return rows


# ---------------------------------------------------------------- 13: delay learned inside PINC
class StepNet3(torch.nn.Module):
    # Network: (z, v, M_k, M_k-1, M_k-2, dt) -> (z, v) after dt; M without delay, the network finds the delay itself
    def __init__(self, mean, std, change):
        super().__init__()
        self.mean, self.std, self.change = mean, std, change
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(6, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 32), torch.nn.Tanh(),
            torch.nn.Linear(32, 2))

    def forward(self, z, v, u, ub, ubb, dt):
        x = torch.cat([(z - self.mean[0]) / self.std[0], (v - self.mean[1]) / self.std[1], (u - self.mean[2]) / self.std[2],
                       (ub - self.mean[3]) / self.std[3], (ubb - self.mean[4]) / self.std[4], dt / DT], dim=1)
        out = self.layers(x)
        return z + self.change[0] * out[:, 0:1], v + self.change[1] * out[:, 1:2]


def felt(u, ub, ubb, s, tau):
    # M(t_k + s - tau) by linear interpolation between M_k-2, M_k-1, M_k (held after t_k); s in [0, DT], tau in [0, 2 DT]
    idx = torch.clamp((s - tau) / DT, -2.0, 0.0)                   # position on the grid relative to k
    a = idx + 1.0                                                  # in [-1, 1]
    lo = torch.where(a < 0, ubb + (a + 1) * (ub - ubb), ub + a * (u - ub))
    return lo


def train_pinc_delay(tables, seed, epochs=EPOCHS, lr=1e-3, n_phys=2000, tau0=0.010):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    A = np.vstack([np.column_stack([p.th.values[2:-1], p.q.values[2:-1], p.M.values[2:-1], p.M.values[1:-2], p.M.values[:-3],
                                    p.th.values[3:], p.q.values[3:]]) for p in tables])
    z0, v0, u0, ub0, ubb0, z1, v1 = [torch.tensor(A[:, i], dtype=torch.float32).view(-1, 1) for i in range(7)]
    d = (A[:, 5:7] - A[:, :2]).std(0) + 1e-9
    low, high = A[:, :5].min(0), A[:, :5].max(0)
    pad = 0.2 * (high - low)
    net = StepNet3(A[:, :5].mean(0), A[:, :5].std(0) + 1e-6, d)
    hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(max(S.START[k], 1e-3)) if k in S.POSITIVE else S.START[k]))) for k in KP}
    a_tau = torch.nn.Parameter(torch.tensor(float(np.log(tau0 / (2 * DT - tau0)))))
    now = lambda: {k: (p.exp() if k in S.POSITIVE else p) for k, p in hat.items()}
    opt = torch.optim.Adam(list(net.parameters()) + list(hat.values()) + [a_tau], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 20)
    for i in range(epochs):
        opt.zero_grad()
        z, v = net(z0, v0, u0, ub0, ubb0, torch.full_like(z0, DT))
        data = (((z - z1) / d[0]) ** 2).mean() + (((v - v1) / d[1]) ** 2).mean()
        z, v = net(z0, v0, u0, ub0, ubb0, torch.zeros_like(z0))
        start = (((z - z0) / d[0]) ** 2).mean() + (((v - v0) / d[1]) ** 2).mean()
        m = [torch.tensor(rng.uniform(low[j] - pad[j], high[j] + pad[j], n_phys), dtype=torch.float32).view(-1, 1) for j in range(5)]
        dt = torch.tensor(rng.uniform(0, DT, n_phys), dtype=torch.float32).view(-1, 1).requires_grad_(True)
        z, v = net(*m, dt)
        dz, dv = S.derivative(z, dt), S.derivative(v, dt)
        tau = 2 * DT * torch.sigmoid(a_tau)
        uf = felt(m[2], m[3], m[4], dt.detach(), tau)
        physics = (((dz - v) * DT / d[0]) ** 2).mean() + (((dv - S.accel_pitch(z, v, uf, **now())) * DT / d[1]) ** 2).mean()
        (data + start + physics).backward()
        opt.step()
        sched.step()
    return net, {**{k: float(x.detach()) for k, x in now().items()}, 'tau_ms': float(1000 * 2 * DT * torch.sigmoid(a_tau).detach())}


def net3_plant(net, cnet=None):
    def step(s, u, ub, th_b, ubb=None, **kw):
        with torch.no_grad():
            T = lambda a: torch.tensor(np.asarray(a, dtype=np.float32).reshape(-1, 1))
            dt = torch.full((len(s), 1), DT)
            th, q = net(T(s[:, 0]), T(s[:, 1]), T(u), T(ub), T(ubb), dt)
            if cnet is not None:
                x, v = cnet(T(s[:, 2]), T(s[:, 3]), T(s[:, 0]), T(th_b), dt)
                return np.column_stack([th.numpy()[:, 0], q.numpy()[:, 0], x.numpy()[:, 0], v.numpy()[:, 0]])
        return np.column_stack([th.numpy()[:, 0], q.numpy()[:, 0], s[:, 2], s[:, 3]])
    step.delay, step.ucol = 0, 'M'
    return step


DELAY_SETS = [(1, 'steps + chirps + doublets'), (1, 'open loop only (impulses + doublet M injections)'), (2, 'all mixed')]


def job_delay_pinc(dof, train, seed):
    tabs = I.train_tables(dof, train)
    net, c = train_pinc_delay(tabs, seed)
    cnet = None
    if dof == 2:
        Id = I.identify(2, train)
        cnet = train_pinc([I.ctab(p) for p in tabs], S.accel_cart_torch, Id['ind_cart'], seed=seed)
    rows = I.evaluate(dof, net3_plant(net, cnet), 'PINC (learns its constants and the delay)')
    return [dict(r, tau_ms=c['tau_ms'], constants=json.dumps(c)) for r in rows]


# ---------------------------------------------------------------- job list and runner
def all_jobs():
    jobs = []
    add = lambda **j: jobs.append(j)
    for dof in (1, 2):
        for tr in I.TRAIN[dof]:
            for model in ['PINC (indirect constants)', 'PINC (output-error constants)', 'PINC (learns its constants)']:
                if dof == 1 and tr.startswith('open') and 'indirect' in model:
                    continue
                for seed in SEEDS:
                    add(kind='wide', dof=dof, train=tr, model=model, seed=seed, cost=25 if dof == 2 else 10)
    for dof in (1, 2):
        for tr in I.TRAIN[dof]:
            if tr.startswith('open'):
                continue
            for seed in SEEDS:
                add(kind='ind_ipinn', dof=dof, train=tr, model='indirect inverse PINN', seed=seed, cost=130 if dof == 2 else 60)
    for tr in SWEEP_SETS:
        for model, cost in [('PINC (indirect constants)', 25), ('inverse PINN', 25)]:
            for r in RATIOS:
                for seed in SEEDS:
                    add(kind='weights', dof=2, train=tr, model=model, seed=seed, ratio=r, cost=cost)
    for n in (300, 75, 20, 8):
        for model in ['PINC (indirect constants), wide collocation', 'PINC (indirect constants)', 'FNN']:
            for seed in SEEDS:
                add(kind='wide_sparse', dof=2, train='all mixed', model=model, seed=seed, ratio=n, cost=15)
    for n, nz in [(300, 0.0), (75, 0.0), (20, 0.0), (8, 0.0), (None, 0.05), (None, 0.20)]:
        for seed in SEEDS:
            add(kind='ind_ipinn_few', dof=2, train='all mixed', model='indirect inverse PINN', seed=seed,
                ratio=f'{n}|{nz}', cost=50)
    for var in ('no spring', 'no delay'):                         # 1-DOF incomplete equation (closed-loop training set)
        tr = 'steps + chirps + doublets'
        add(kind='incomplete', dof=1, train=tr, model='solver (indirect constants)', seed=-1, variant=var, cost=5)
        for model in ['PINC (indirect constants)', 'PINC (learns its constants)', 'inverse PINN']:
            for seed in SEEDS:
                add(kind='incomplete', dof=1, train=tr, model=model, seed=seed, variant=var, cost=12)
    for st in STEPS:
        add(kind='bigstep_cart', dof=2, train='all mixed', model='solver', seed=-1, stride=st, cost=3)
        for model in ['PINC (output-error constants)', 'FNN']:
            for seed in SEEDS:
                add(kind='bigstep_cart', dof=2, train='all mixed', model=model, seed=seed, stride=st, cost=8)
    for tr in SWEEP_SETS:
        for var in VARIANTS:
            add(kind='incomplete', dof=2, train=tr, model='solver (indirect constants)', seed=-1, variant=var, cost=15)
            for model in ['PINC (indirect constants)', 'PINC (learns its constants)', 'inverse PINN']:
                for seed in SEEDS:
                    add(kind='incomplete', dof=2, train=tr, model=model, seed=seed, variant=var, cost=30)
    for tr in BIG_SETS:
        for st in STEPS:
            add(kind='bigstep', dof=1, train=tr, model='solver', seed=-1, stride=st, cost=5)
            for seed in SEEDS:
                add(kind='bigstep', dof=1, train=tr, model='PINC (output-error constants)', seed=seed, stride=st, cost=8)
                add(kind='bigstep', dof=1, train=tr, model='FNN', seed=seed, stride=st, cost=6)
    for dof, tr in DELAY_SETS:
        for seed in SEEDS:
            add(kind='delay_pinc', dof=dof, train=tr, model='PINC (learns its constants and the delay)', seed=seed, cost=25 if dof == 2 else 10)
    for j in jobs:
        j['id'] = '|'.join(['next', j['kind'], str(j['dof']), j['train'], j['model'], str(j['seed']), str(j.get('ratio', '')),
                            j.get('variant', ''), str(j.get('stride', ''))])
    return jobs


def run_job(j):
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    try:
        k = j['kind']
        if k == 'wide':
            rows = job_wide(j['dof'], j['train'], j['model'], j['seed'])
        elif k == 'ind_ipinn':
            rows = job_ind_ipinn(j['dof'], j['train'], j['seed'])
        elif k == 'weights' and j['model'] == 'indirect inverse PINN':
            rows = job_weights_ind_ipinn(j['train'], j['ratio'], j['seed'])
        elif k == 'weights':
            rows = job_weights(j['train'], j['model'], j['ratio'], j['seed'])
        elif k == 'wide_sparse':
            rows = job_wide_sparse(j['model'], j['ratio'], j['seed'])
        elif k == 'incomplete':
            rows = job_incomplete(j['train'], j['variant'], j['model'], j['seed'], j['dof'])
        elif k == 'ind_ipinn_few':
            n, nz = j['ratio'].split('|')
            rows = job_ind_ipinn_few(None if n == 'None' else int(n), float(nz), j['seed'])
        elif k == 'bigstep_cart':
            rows = job_bigstep_cart(j['model'], j['stride'], j['seed'])
        elif k == 'bigstep':
            rows = job_bigstep(j['train'], j['model'], j['stride'], j['seed'])
        else:
            rows = job_delay_pinc(j['dof'], j['train'], j['seed'])
    except Exception as e:
        import traceback
        return [dict(id='ERROR|' + j['id'], error=repr(e), trace=traceback.format_exc()[-1500:])]
    if not rows:
        rows = [dict(model=j['model'], note='not applicable')]
    base = {a: j[a] for a in ('id', 'kind', 'dof', 'train', 'seed')}
    base.update(secs=round(time.perf_counter() - t0, 1))
    return [{**base, **{a: (round(b, 6) if isinstance(b, float) else b) for a, b in r.items()}} for r in rows]


if __name__ == '__main__':
    task, ntasks = int(sys.argv[2]), int(sys.argv[3])
    jobs = all_jobs()
    if QUICK:                                                     # one job of every kind / model / option
        seen, keep = set(), []
        for j in jobs:
            key = (j['kind'], j['dof'], j['model'], j.get('variant'), j.get('stride'), j.get('ratio'), j['train'] if j['kind'] != 'weights' else '')
            if key not in seen and (j['kind'] != 'weights' or j['ratio'] in (0.01, 10000)):
                seen.add(key), keep.append(j)
        jobs = keep
        if len(sys.argv) > 4:
            jobs = [j for j in jobs if j['kind'] in sys.argv[4].split(',')]
    if task < 0:
        print(len(jobs), 'jobs | about', sum(j['cost'] for j in jobs) // 60, 'core-hours')
        from collections import Counter
        print(Counter(j['kind'] for j in jobs)); sys.exit()
    out = 'results_test_next' if QUICK else 'results_next'
    os.makedirs(out, exist_ok=True)
    done = set()
    for fn in glob.glob(f'{out}/*.jsonl'):
        for line in open(fn):
            try:
                done.add(json.loads(line)['id'])
            except Exception:
                pass
    jobs.sort(key=lambda j: (j['kind'] == 'weights', -j['cost']))     # main results first, the ratio sweep last
    mine = [j for j in jobs[task::ntasks] if j['id'] not in done]
    print('next task', task, ':', len(mine), 'jobs to run', flush=True)
    with Pool(int(os.environ.get('NCORES', 4))) as p, open(f'{out}/next_task_{task:03d}_{int(time.time())}.jsonl', 'w') as f:
        for rows in p.imap(run_job, mine):
            for r in rows:
                f.write(json.dumps(r) + '\n')
            f.flush()
            print(rows[0]['id'], rows[0].get('secs', rows[0].get('error')), flush=True)
    print('next task', task, 'done', flush=True)
