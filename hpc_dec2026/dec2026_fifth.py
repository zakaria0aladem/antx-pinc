# Fifth study (2026-12-21): the open ideas that need no new rig flights + the new 1-DOF flights of 2026-12-21.
#   fair_sparse  item 16: every method gets the same number of measured points (300/75/20/8, new draw per seed):
#                solver (indirect and direct output error) fitted on those points only, PINC wide on those constants,
#                PINC learns (wide), FNN; 2-DOF all mixed
#   hidden       item 17: a state never given as data. 1-DOF: pitch rate hidden (angle only); 2-DOF: pitch and rate hidden
#                (x and v only). Multi-step training (1 s / 2 s windows), the hidden start state is estimated per window.
#                Solver (output error with estimated start), PINC (those constants), PINC learns, FNN
#   large        item 10: large-angle flights (30 deg steps, 15/20 deg chirps). Train on the old flights (-27 to +20 deg) and
#                predict the large ones; and train with the large flights included
#   mass         item 13: 45 g battery taped on the drone. Constants with / without the mass; few-data adaptation of the
#                baseline models (300/75/20 points of the mass flights), held-out test = second mass impulse (log 70)
# Run: python dec2026_fifth.py test|full <task> <ntasks> [kinds]   (results_fifth/ or results_test_fifth/)
import glob
import json
import os
import sys
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
import torch
from scipy.optimize import least_squares

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'test'
import dec2026_next as N                          # reads 'test' / 'full' from argv
I, S = N.I, N.S
DT, KP, KC, LIMITS = N.DT, N.KP, N.KC, N.LIMITS
SEEDS = list(range(2 if QUICK else 20))
EPOCHS = S.EPOCHS
H_EPOCHS = 150 if QUICK else 3000                 # multi-step (hidden state) training epochs
PAIRS = [300, 75, 20, 8]
ADAPT = [300, 75, 20]

# ---------------------------------------------------------------- new flights (1-DOF, 2026-12-21)
S.GROUPS[1].update({'L steps 30': ['L_steps_30'], 'L chirp 15': ['L_chirp_15'], 'L chirp 20': ['L_chirp_20'],
                    'M0 steps': ['M0_steps'], 'M0 chirp': ['M0_chirp_5deg'], 'M0 impulse': ['M0_impulse_M005'],
                    'M1 steps': ['M1_steps'], 'M1 chirp': ['M1_chirp_5deg'], 'M1 impulse': ['M1_impulse_M005'],
                    'M1 impulse rep2': ['M1_impulse_M005_rep2']})
NEW_TESTS = {'large: 30 deg steps': 'L steps 30', 'large: 15 deg chirp': 'L chirp 15', 'large: 20 deg chirp': 'L chirp 20',
             'no mass: steps': 'M0 steps', 'no mass: chirp': 'M0 chirp', 'no mass: impulse': 'M0 impulse',
             'mass: steps': 'M1 steps', 'mass: chirp': 'M1 chirp', 'mass: impulse': 'M1 impulse',
             'mass: impulse repeat (held out)': 'M1 impulse rep2'}
for t, g in NEW_TESTS.items():
    I.TESTS[1][t] = (g, 'all')
I.OPEN |= {'no mass: impulse', 'mass: impulse', 'mass: impulse repeat (held out)'}
OLD_VAL = ['validation impulses', 'validation steps', 'validation long chirp', 'validation step + chirp']
CL = 'steps + chirps + doublets'
I.TRAIN[1]['old + large (30 deg steps, 15 deg chirp)'] = I.TRAIN[1][CL] + ['large: 30 deg steps', 'large: 15 deg chirp']
I.TRAIN[1]['no mass (today)'] = ['no mass: steps', 'no mass: chirp', 'no mass: impulse']
I.TRAIN[1]['mass'] = ['mass: steps', 'mass: chirp', 'mass: impulse']
LARGE_TESTS = OLD_VAL + ['large: 30 deg steps', 'large: 15 deg chirp', 'large: 20 deg chirp']
MASS_TESTS = ['no mass: steps', 'no mass: chirp', 'no mass: impulse', 'mass: steps', 'mass: chirp', 'mass: impulse',
              'mass: impulse repeat (held out)']


# ---------------------------------------------------------------- helpers
def pick(n_total, n, seed):
    return np.sort(np.random.default_rng(seed).choice(n_total, min(n, n_total), replace=False))


def oe_mask(wins, part, keys, n, seed, start=None):
    # direct output error with the error counted only at n random samples of the windows
    meas = np.concatenate([w.z.values for w in wins])
    idx = pick(len(meas), n, seed)
    start = start or S.START

    def errors(values):
        c = dict(zip(keys, values))
        return (np.concatenate(S.run_windows_solver(wins, S.EQ[part][0], c)) - meas)[idx]

    lo, hi = I.bounds(keys)
    r = least_squares(errors, np.clip([start[k] for k in keys], lo, hi), bounds=(lo, hi), max_nfev=30 if QUICK else 2000)
    return dict(zip(keys, map(float, r.x)))


def indirect_mask(dof, tabs, n, seed, start=None):
    # indirect output error (identified controller in the loop, setpoint in) with the error counted at n random samples
    ws = I.wins([p for p in tabs if 'mode' in p])
    yth = np.concatenate([w.th.values for w in ws])
    yx = np.concatenate([w.x.values for w in ws])
    idx = pick(len(yth), n, seed)
    keys = KP + (KC if dof == 2 else ())

    def err(a):
        pred = np.vstack(I.play(I.run_loop, ws, dof, I.series_solver(dict(zip(KP, a[:4])), dict(zip(KC, a[4:])) if dof == 2 else None)))
        e = ((pred[:, 0] - yth) / yth.std())[idx]
        return np.r_[e, ((pred[:, 2] - yx) / yx.std())[idx]] if dof == 2 else e

    start = start or S.START
    lo, hi = I.bounds(keys)
    r = least_squares(err, np.clip([start[k] for k in keys], lo, hi), bounds=(lo, hi), max_nfev=30 if QUICK else 300)
    return dict(zip(KP, map(float, r.x[:4]))), (dict(zip(KC, map(float, r.x[4:]))) if dof == 2 else None)


def consts_row(rows, **c):
    return [dict(r, constants=json.dumps(c)) for r in rows]


# ---------------------------------------------------------------- item 16: fair sparse data
def job_fair_sparse(model, n, seed):
    tabs = I.train_tables(2, 'all mixed')
    wide = dict(lim_p=LIMITS['pitch'], lim_c=LIMITS['cart'])
    if model == 'solver (direct output error, few points)':
        P = oe_mask(S.windows([I.ptab(p) for p in tabs], 50), 'pitch', KP, n // 2, seed)
        C = oe_mask(S.windows([I.ctab(p) for p in tabs], 250), 'cart', KC, n - n // 2, seed + 500)
        rows = consts_row(I.evaluate(2, I.series_solver(P, C), model), pitch=P, cart=C)
    elif model in ('solver (indirect, few points)', 'PINC wide (indirect constants from the same few points)'):
        P, C = indirect_mask(2, tabs, n, seed)
        if model.startswith('solver'):
            rows = consts_row(I.evaluate(2, I.series_solver(P, C), model), pitch=P, cart=C)
        else:
            plant, _ = N.series(2, tabs, P, C, seed, n_pairs=n, **wide)
            rows = consts_row(I.evaluate(2, plant, model), pitch=P, cart=C)
    elif model == 'PINC wide (learns its constants)':
        plant, c = N.series(2, tabs, None, None, seed, learn=True, n_pairs=n, **wide)
        rows = consts_row(I.evaluate(2, plant, model), **c)
    else:                                                         # FNN
        plant, _ = N.series(2, tabs, S.START, {k: S.START[k] for k in KC}, seed, n_pairs=n, w_phys=0.0)
        rows = I.evaluate(2, plant, model)
    return [dict(r, n_pairs=n) for r in rows]


# ---------------------------------------------------------------- item 17: hidden state (multi-step training)
def hidden_windows(dof):
    # 1-DOF: closed-loop training set, 1 s windows; 2-DOF: all mixed, 2 s windows; at most 60 windows (busiest)
    tabs = I.train_tables(dof, CL if dof == 1 else 'all mixed')
    L = 50 if dof == 1 else 100
    ws = [w for w in (p.iloc[i:i + L].reset_index(drop=True) for p in tabs for i in range(0, len(p) - L + 1, L))]
    ws.sort(key=lambda w: -(w.th.std() if dof == 1 else w.x.std()))
    return ws[:20 if QUICK else 60]


def hidden_arrays(ws, dof):
    U = np.array([w.Md.values for w in ws])
    if dof == 1:
        Y = np.array([w.th.values for w in ws])[:, :, None]
        h0 = (Y[:, 1, 0] - Y[:, 0, 0]) / DT                          # start rate from the angle (finite difference)
        return U, Y, h0[:, None]
    Y = np.array([np.column_stack([w.x.values, w.vx.values]) for w in ws])
    return U, Y, np.zeros((len(ws), 2))                           # start pitch and rate unknown: start at 0


def sim_solver(P, C, s0, U, dof):
    plant = I.series_solver(P, C)
    s, out = s0, [s0]
    for k in range(U.shape[1] - 1):
        s = I.clip4(plant(s, U[:, k], U[:, max(k - 1, 0)], s[:, 0]))
        out.append(s)
    return np.stack(out, 1)


def solver_hidden(dof, ws):
    # output error with the hidden start state estimated per window (error only on the measured signals)
    U, Y, h0 = hidden_arrays(ws, dof)
    keys = KP + (KC if dof == 2 else ())
    nw = len(ws)

    def unpack(a):
        P, C = dict(zip(KP, a[:4])), (dict(zip(KC, a[4:8])) if dof == 2 else None)
        h = a[len(keys):].reshape(nw, -1)
        if dof == 1:
            s0 = np.column_stack([Y[:, 0, 0], h[:, 0], np.zeros(nw), np.zeros(nw)])
        else:
            s0 = np.column_stack([h[:, 0], h[:, 1], Y[:, 0, 0], Y[:, 0, 1]])
        return P, C, s0

    sc = Y.reshape(-1, Y.shape[2]).std(0) + 1e-9

    def err(a):
        P, C, s0 = unpack(a)
        X = sim_solver(P, C, s0, U, dof)
        pred = X[:, :, :1] if dof == 1 else X[:, :, 2:4]
        return ((pred - Y) / sc).ravel()

    lo, hi = I.bounds(keys)
    hl = [-30.0] * (nw * h0.shape[1]) if dof == 1 else [-0.8, -10.0] * nw
    hh = [30.0] * (nw * h0.shape[1]) if dof == 1 else [0.8, 10.0] * nw
    a0 = np.r_[np.clip([S.START[k] for k in keys], lo, hi), np.clip(h0.ravel(), hl, hh)]
    r = least_squares(err, a0, bounds=(lo + hl, hi + hh), max_nfev=20 if QUICK else 200)
    P, C, _ = unpack(r.x)
    return P, C


def train_hidden(dof, ws, P, C, seed, w_phys=1.0, learn=False, epochs=H_EPOCHS, lr=1e-3, n_phys=2000):
    # PINC / FNN trained by free runs over the windows; data loss only on the measured signals; physics loss on points
    # over the system limits (the hidden state has no data range); learn = constants trained with the network
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    U, Y, h0 = hidden_arrays(ws, dof)
    Ut, Yt = torch.tensor(U, dtype=torch.float32), torch.tensor(Y, dtype=torch.float32)
    sc = torch.tensor(Y.reshape(-1, Y.shape[2]).std(0) + 1e-9, dtype=torch.float32)
    hidden0 = torch.nn.Parameter(torch.tensor(h0, dtype=torch.float32))
    lp, lc = LIMITS['pitch'], LIMITS['cart']
    keys = KP + (KC if dof == 2 else ())
    base = {**(P or {}), **(C or {})}
    hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(max(S.START[k], 1e-3)) if k in S.POSITIVE else S.START[k]))) for k in keys} if learn else {}
    now = lambda: {**{k: v for k, v in base.items() if k not in hat}, **{k: (p.exp() if k in S.POSITIVE else p) for k, p in hat.items()}}
    um, us = float(U.mean()), float(U.std() + 1e-6)
    if dof == 1:
        zs = float(Y.std())
        net = S.StepNet(mean=np.array([0.0, 0.0, um, um]), std=np.array([zs, lp['v'] / 3, us, us]),
                        change=np.array([zs * 0.05, lp['v'] / 30]))
    else:
        m = torch.tensor([0, 0, float(Y[:, :, 0].mean()), 0, um, um], dtype=torch.float32)
        sd = torch.tensor([lp['z'] / 3, lp['v'] / 3, float(Y[:, :, 0].std()) + 1e-6, float(Y[:, :, 1].std()) + 1e-6, us, us], dtype=torch.float32)
        net = S.ChainNet(m, sd, torch.tensor([lp['z'] / 50, lp['v'] / 30, lc['z'] / 200, lc['v'] / 100], dtype=torch.float32))
    opt = torch.optim.Adam(list(net.parameters()) + [hidden0] + list(hat.values()), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 20)
    nw, L = U.shape
    dtT = torch.full((nw, 1), DT)
    for i in range(epochs):
        opt.zero_grad()
        if dof == 1:
            z, v = Yt[:, 0, :], hidden0[:, :1]
            out = [z]
            for k in range(L - 1):
                z, v = net(z, v, Ut[:, k:k + 1], Ut[:, max(k - 1, 0):max(k - 1, 0) + 1], dtT)
                out.append(z)
            pred = torch.stack(out, 1)
        else:
            s = torch.cat([hidden0, Yt[:, 0, :]], 1)
            out = [s[:, 2:4]]
            for k in range(L - 1):
                s = net(s, Ut[:, k:k + 1], Ut[:, max(k - 1, 0):max(k - 1, 0) + 1], dtT)
                out.append(s[:, 2:4])
            pred = torch.stack(out, 1)
        data = (((pred - Yt) / sc) ** 2).mean()
        physics = start = torch.tensor(0.0)
        if w_phys > 0:
            c = now()
            dt = torch.tensor(rng.uniform(0, DT, n_phys), dtype=torch.float32).view(-1, 1).requires_grad_(True)
            uu = torch.tensor(rng.uniform(U.min(), U.max(), (n_phys, 2)), dtype=torch.float32)
            if dof == 1:
                z0 = torch.tensor(rng.uniform(-lp['z'], lp['z'], n_phys), dtype=torch.float32).view(-1, 1)
                v0 = torch.tensor(rng.uniform(-lp['v'], lp['v'], n_phys), dtype=torch.float32).view(-1, 1)
                z, v = net(z0, v0, uu[:, :1], uu[:, 1:], dt)
                dz, dv = S.derivative(z, dt), S.derivative(v, dt)
                physics = (((dz - v) * DT / net.change[0]) ** 2).mean() + (((dv - S.accel_pitch(z, v, uu[:, :1], **{k: c[k] for k in KP})) * DT / net.change[1]) ** 2).mean()
                z, v = net(z0, v0, uu[:, :1], uu[:, 1:], torch.zeros_like(dt))      # start loss (missing in the run of 2026-12-22)
                start = (((z - z0) / net.change[0]) ** 2).mean() + (((v - v0) / net.change[1]) ** 2).mean()
            else:
                box = [lp['z'], lp['v'], lc['z'], lc['v']]
                s0 = torch.tensor(np.column_stack([rng.uniform(-b, b, n_phys) for b in box]), dtype=torch.float32)
                s = net(s0, uu[:, :1], uu[:, 1:], dt)
                ds = torch.cat([S.derivative(s[:, j:j + 1], dt) for j in range(4)], 1)
                th, q, x, v, aq, av = S.accel_chain(s, uu[:, 0], {k: c[k] for k in KP}, {k: c[k] for k in KC}, torch)
                physics = (((ds - torch.stack([q, aq, v, av], 1)) * DT / net.change) ** 2).mean()
                start = (((net(s0, uu[:, :1], uu[:, 1:], torch.zeros_like(dt)) - s0) / net.change) ** 2).mean()
        (data + start + w_phys * physics).backward()
        torch.nn.utils.clip_grad_norm_(list(net.parameters()) + [hidden0], 10.0)
        opt.step()
        sched.step()
    c = {k: float(x.detach() if torch.is_tensor(x) else x) for k, x in now().items()}
    return net, c


def job_hidden(dof, model, seed):
    ws = hidden_windows(dof)
    P, C = solver_hidden(dof, ws)
    if model == 'solver (output error, start state estimated)':
        return consts_row(I.evaluate(dof, I.series_solver(P, C), model), pitch=P, cart=C)
    if model == 'PINC (output-error constants)':
        net, c = train_hidden(dof, ws, P, C, seed)
    elif model == 'PINC (learns its constants)':
        net, c = train_hidden(dof, ws, None, None, seed, learn=True)
    else:
        net, c = train_hidden(dof, ws, P, C, seed, w_phys=0.0)
    plant = I.series_net(net) if dof == 1 else I.chain_net(net)
    return consts_row(I.evaluate(dof, plant, model), **c)


# ---------------------------------------------------------------- item 10: large angles
def job_large(train, model, seed):
    tabs = I.train_tables(1, train)
    wide = 'wide' in model
    lim = dict(lim_p=LIMITS['pitch']) if wide else {}
    name = model.replace(', wide collocation', '')
    if model == 'classical':
        Id = I.identify(1, train)
        return (consts_row(I.evaluate(1, I.series_solver(Id['oe_pitch']), 'solver (output-error constants)', LARGE_TESTS), pitch=Id['oe_pitch']) +
                consts_row(I.evaluate(1, I.series_solver(Id['ind_pitch']), 'solver (indirect constants)', LARGE_TESTS), pitch=Id['ind_pitch']))
    if model == 'inverse PINN':
        P = S.inverse_pinn([I.ptab(p) for p in tabs], 'pitch', KP, S.START, seed)
        plant, _ = N.series(1, tabs, P, None, seed)
        return (consts_row(I.evaluate(1, I.series_solver(P), 'solver (inverse-PINN constants)', LARGE_TESTS), pitch=P) +
                consts_row(I.evaluate(1, plant, 'PINC (inverse-PINN constants)', LARGE_TESTS), pitch=P))
    if name == 'FNN':
        plant, _ = N.series(1, tabs, S.START, None, seed, w_phys=0.0)
        return I.evaluate(1, plant, model, LARGE_TESTS)
    if name == 'PINC (learns its constants)':
        plant, c = N.series(1, tabs, None, None, seed, learn=True, **lim)
        return consts_row(I.evaluate(1, plant, model, LARGE_TESTS), **c)
    Id = I.identify(1, train)
    P = Id['ind_pitch'] if 'indirect' in name else Id['oe_pitch']
    plant, _ = N.series(1, tabs, P, None, seed, **lim)
    return I.evaluate(1, plant, model, LARGE_TESTS)


# ---------------------------------------------------------------- item 13: added mass
def job_mass_consts():
    rows = []
    for tr in ('no mass (today)', 'mass', CL):
        Id = I.identify(1, tr)
        for src in ('oe', 'ind'):
            P = Id[f'{src}_pitch']
            if P is None:
                continue
            name = 'solver (output-error constants)' if src == 'oe' else 'solver (indirect constants)'
            rows += [dict(r, train=tr, **{f'c_{k}': v for k, v in P.items()}) for r in I.evaluate(1, I.series_solver(P), name, MASS_TESTS)]
    return rows


def job_mass(model, n, seed):
    # base = trained on today's no-mass flights; adapted with n points of the mass flights (n = 0: no adaptation)
    base_tabs = I.train_tables(1, 'no mass (today)')
    mass_tabs = I.train_tables(1, 'mass')
    P0 = I.identify(1, 'no mass (today)')['oe_pitch']
    ft = dict(epochs=2000 if not QUICK else 100)
    pt = lambda tabs: [I.ptab(p) for p in tabs]
    if model == 'solver (output error)':
        P = P0 if n == 0 else oe_mask(S.windows(pt(mass_tabs), 50), 'pitch', KP, n, seed, start=P0)
        return consts_row(I.evaluate(1, I.series_solver(P), model, MASS_TESTS), pitch=P)
    if model == 'PINC (output-error constants)':
        net0 = N.train_pinc(pt(base_tabs), S.accel_pitch, P0, seed=seed)
        P = P0 if n == 0 else oe_mask(S.windows(pt(mass_tabs), 50), 'pitch', KP, n, seed, start=P0)
        net = net0 if n == 0 else N.train_pinc(pt(mass_tabs), S.accel_pitch, P, seed=seed, n_pairs=n, init=net0, **ft)
        return consts_row(I.evaluate(1, I.series_net(net), model, MASS_TESTS), pitch=P)
    if model == 'PINC (learns its constants)':
        net0, c0 = N.train_pinc(pt(base_tabs), S.accel_pitch, None, seed=seed, learn={k: S.START[k] for k in KP})
        if n == 0:
            net, c = net0, c0
        else:
            net, c = N.train_pinc(pt(mass_tabs), S.accel_pitch, None, seed=seed, learn=c0, n_pairs=n, init=net0, **ft)
        return consts_row(I.evaluate(1, I.series_net(net), model, MASS_TESTS), pitch=c)
    net0 = N.train_pinc(pt(base_tabs), S.accel_pitch, P0, seed=seed, w_phys=0.0)
    net = net0 if n == 0 else N.train_pinc(pt(mass_tabs), S.accel_pitch, P0, seed=seed, w_phys=0.0, n_pairs=n, init=net0, **ft)
    return I.evaluate(1, I.series_net(net), model, MASS_TESTS)


# ---------------------------------------------------------------- jobs
FAIR_MODELS = ['solver (direct output error, few points)', 'solver (indirect, few points)',
               'PINC wide (indirect constants from the same few points)', 'PINC wide (learns its constants)', 'FNN']
HIDDEN_MODELS = ['solver (output error, start state estimated)', 'PINC (output-error constants)', 'PINC (learns its constants)', 'FNN']
LARGE_MODELS = ['PINC (indirect constants)', 'PINC (output-error constants)', 'PINC (learns its constants)',
                'PINC (indirect constants), wide collocation', 'PINC (output-error constants), wide collocation',
                'PINC (learns its constants), wide collocation', 'FNN', 'inverse PINN']
MASS_MODELS = ['solver (output error)', 'PINC (output-error constants)', 'PINC (learns its constants)', 'FNN']


def all_jobs():
    jobs = []
    add = lambda **j: jobs.append(j)
    for n in PAIRS:
        for m in FAIR_MODELS:
            for seed in SEEDS:
                add(kind='fair_sparse', dof=2, train='all mixed', model=m, seed=seed, n=n,
                    cost={'solver (direct output error, few points)': 6, 'solver (indirect, few points)': 20, 'FNN': 15}.get(m, 35))
    for dof in (1, 2):
        for m in HIDDEN_MODELS:
            for seed in ([-1] if m.startswith('solver') else SEEDS):
                add(kind='hidden', dof=dof, train=CL if dof == 1 else 'all mixed', model=m, seed=seed, n=0,
                    cost=(30 if m.startswith('solver') else 45) * (1 if dof == 1 else 3))
    for tr in (CL, 'old + large (30 deg steps, 15 deg chirp)'):
        add(kind='large', dof=1, train=tr, model='classical', seed=-1, n=0, cost=5)
        for m in LARGE_MODELS:
            for seed in SEEDS:
                add(kind='large', dof=1, train=tr, model=m, seed=seed, n=0, cost=15 if m == 'inverse PINN' else 8)
    add(kind='mass_consts', dof=1, train='-', model='constants', seed=-1, n=0, cost=5)
    for n in [0] + ADAPT:
        for m in MASS_MODELS:
            for seed in ([-1] if m.startswith('solver') else SEEDS):
                add(kind='mass', dof=1, train='mass', model=m, seed=seed if not m.startswith('solver') else (0 if n == 0 else seed), n=n, cost=3 if m.startswith('solver') else 12)
        for seed in SEEDS[1:]:                                    # solver with few points: one fit per random draw (seed)
            if n > 0:
                add(kind='mass', dof=1, train='mass', model='solver (output error)', seed=seed, n=n, cost=3)
    for j in jobs:
        j['id'] = '|'.join(['fifth', j['kind'], str(j['dof']), j['train'], j['model'], str(j['seed']), str(j['n'])])
    seen, out = set(), []
    for j in jobs:
        if j['id'] not in seen:
            seen.add(j['id']); out.append(j)
    return out


def run_job(j):
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    try:
        k = j['kind']
        if k == 'fair_sparse':
            rows = job_fair_sparse(j['model'], j['n'], j['seed'])
        elif k == 'hidden':
            rows = job_hidden(j['dof'], j['model'], max(j['seed'], 0))
        elif k == 'large':
            rows = job_large(j['train'], j['model'], max(j['seed'], 0))
        elif k == 'mass_consts':
            rows = job_mass_consts()
        else:
            rows = [dict(r, n_adapt=j['n']) for r in job_mass(j['model'], j['n'], max(j['seed'], 0))]
    except Exception as e:
        import traceback
        return [dict(id='ERROR|' + j['id'], error=repr(e), trace=traceback.format_exc()[-1500:])]
    if not rows:
        rows = [dict(model=j['model'], note='not applicable')]
    base = {a: j[a] for a in ('id', 'kind', 'dof', 'train', 'seed')}
    base.update(secs=round(time.perf_counter() - t0, 1))
    return [{**{'train': j['train']}, **base, **{a: (round(b, 6) if isinstance(b, float) else b) for a, b in r.items()}} for r in rows]


if __name__ == '__main__':
    task, ntasks = int(sys.argv[2]), int(sys.argv[3])
    jobs = all_jobs()
    if QUICK:                                                     # one job of every kind / model / option
        seen, keep = set(), []
        for j in jobs:
            key = (j['kind'], j['dof'], j['model'], j['train'], j['n'] in (0, 8, 300) and j['n'])
            if key not in seen and j['n'] in (0, 8, 300, 20):
                seen.add(key), keep.append(j)
        jobs = keep
        if len(sys.argv) > 4:
            jobs = [j for j in jobs if j['kind'] in sys.argv[4].split(',')]
    if task < 0:
        from collections import Counter
        print(len(jobs), 'jobs | about', sum(j['cost'] for j in jobs) // 60, 'core-hours'); print(Counter(j['kind'] for j in jobs)); sys.exit()
    out = 'results_test_fifth' if QUICK else 'results_fifth'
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
    print('fifth task', task, ':', len(mine), 'jobs to run', flush=True)
    with Pool(int(os.environ.get('NCORES', 4))) as p, open(f'{out}/fifth_task_{task:03d}_{int(time.time())}.jsonl', 'w') as f:
        for rows in p.imap(run_job, mine):
            for r in rows:
                f.write(json.dumps(r) + '\n')
            f.flush()
            print(rows[0]['id'], rows[0].get('secs', rows[0].get('error')), flush=True)
    print('fifth task', task, 'done', flush=True)
