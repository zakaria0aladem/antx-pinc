# Mass-only run (2026-12-22): item 13 (45 g battery taped on the drone) redone on the valid impulse flights, and item 9 in
# 1-DOF (the same models flown with a different controller, P-only).
#   consts   constants of every impulse flight on its own (without the mass: logs 65, 74, 75; with it: 70, 71, 72, 73) and of
#            each group: output error with viscous damping only or + Coulomb friction, inverse PINN (+ friction, 20 seeds)
#   mass     models trained on the 3 flights without the mass, then given 0 / 300 / 75 / 20 / 8 points of two mass flights and
#            tested on the third (71, 72, 73 each held out once). 'adapted' = starts from the model without the mass,
#            'scratch' = sees only those points. Log 70 (mass at another place) is always a test, never training
#   ponly    models trained on flights with the normal controller, scored in the loop with the P-only controller (logs 76, 77)
# Pitch equation of the impulses: th'' = -cd q - k th + mu M(t - 20 ms) + b - Fc tanh(q / 0.02)
# Run: python dec2026_mass.py test|full <task> <ntasks> [kinds]   (results_mass/ or results_test_mass/)
import glob
import json
import os
import sys
import time
from functools import lru_cache
from multiprocessing import Pool

import numpy as np
import torch
from scipy.optimize import least_squares

QUICK = len(sys.argv) > 1 and sys.argv[1] == 'test'
import dec2026_next as N                          # reads 'test' / 'full' from argv
I, S = N.I, N.S
KP, LIMITS = N.KP, N.LIMITS
KF = KP + ('Fc',)
SEEDS = list(range(2 if QUICK else int(os.environ.get('NSEEDS', 20))))     # NSEEDS=5 now, 20 later: finished jobs are skipped
FT_EPOCHS = 100 if QUICK else 2000
POINTS = [300, 75, 20, 8]
NEV = 30 if QUICK else 2000
W_OE = 300                                        # output-error windows: 6 s = a whole impulse flight (the swing takes 1.6-2.7 s)

OFF, ON = [65, 74, 75], [71, 72, 73]
FLIGHT = {**{n: f'without mass: log {n}' for n in OFF}, **{n: f'with mass: log {n}' for n in ON}, 70: 'with mass, other position: log 70'}
for n, t in FLIGHT.items():
    S.GROUPS[1][t] = [f'mass_{"off" if n in OFF else "on"}_{n}']
    I.TESTS[1][t] = (t, 'all')
    I.OPEN.add(t)
for t, f in {'normal controller: steps (log 66)': 'M0_steps', 'normal controller: chirp (log 64)': 'M0_chirp_5deg',
             'P-only: steps (log 76)': 'P_steps', 'P-only: chirp (log 77)': 'P_chirp_5deg'}.items():
    S.GROUPS[1][t] = [f]
    I.TESTS[1][t] = (t, 'all')
NORMAL_TESTS = ['normal controller: steps (log 66)', 'normal controller: chirp (log 64)']
P_TESTS = ['P-only: steps (log 76)', 'P-only: chirp (log 77)']
CL = 'steps + chirps + doublets'
I.TRAIN[1]['same setup (logs 64, 66)'] = NORMAL_TESTS


# ---------------------------------------------------------------- pitch equation with Coulomb friction
def accel_f(z, v, u, k=0.0, cd=0.0, mu=0.0, b=0.0, Fc=0.0):
    return -cd * v - k * z + mu * u + b - Fc * np.tanh(v / 0.02)


def accel_f_torch(z, v, u, k=0.0, cd=0.0, mu=0.0, b=0.0, Fc=0.0):
    return -cd * v - k * z + mu * u + b - Fc * torch.tanh(v / 0.02)


S.EQ['pitch_f'] = (accel_f, accel_f_torch)
S.HIGH['Fc'] = 5.0                                # rad/s^2 here (the 2-DOF translation, where 2 was enough, is not used in this run)
START = dict(S.START, Fc=0.3)


def solver_plant(P):
    def step(s, u, ub, th_b, **kw):
        th, q = S.solver_step(s[:, 0], s[:, 1], u, accel_f, P)
        return np.column_stack([th, q, s[:, 2], s[:, 3]])
    return step


@lru_cache(maxsize=None)
def tables(logs):
    return [I.ptab(p) for n in logs for p in I.test_tables(1, FLIGHT[n])]


@lru_cache(maxsize=None)
def oe_cached(logs, keys, n, seed, fixed):
    fixed = dict(fixed)
    ws = S.windows(tables(logs), W_OE)
    meas = np.concatenate([w.z.values for w in ws])
    idx = np.arange(len(meas)) if n is None else np.sort(np.random.default_rng(seed).choice(len(meas), min(n, len(meas)), replace=False))
    err = lambda a: (np.concatenate(S.run_windows_solver(ws, accel_f, {**fixed, **dict(zip(keys, a))})) - meas)[idx]
    lo, hi = I.bounds(keys)
    r = least_squares(err, np.clip([fixed.get(k, START[k]) for k in keys], lo, hi), bounds=(lo, hi), x_scale=[5, 1, 50, 1, 0.3][:len(keys)], max_nfev=NEV)
    return {**fixed, **dict(zip(keys, map(float, r.x)))}


def oe(logs, keys, n=None, seed=0, fixed=None):
    # output error; n = the error counted only at n random samples (else at every sample); fixed = constants kept as they are
    # (it gives the same constants from either start, so 'adapted' and 'scratch' are one fit)
    return dict(oe_cached(logs, tuple(keys), n, seed, tuple(sorted((fixed or {}).items()))))


def few(model, train, keys, n, seed, P0):
    # constants from n points of the mass flights: all of them, or only the spring k (the mass hardly changes the others)
    return oe(train, ('k',), n, seed, P0) if 'only k' in model else oe(train, keys, n, seed)


def with_consts(rows, P):
    return [dict(r, **{f'c_{k}': v for k, v in P.items()}) for r in rows]


def evaluate(plant, model):
    return I.evaluate(1, plant, model, list(FLIGHT.values()))


# ---------------------------------------------------------------- constants per flight and per group
def job_consts(logs, model, seed):
    keys = KF if 'friction' in model else KP
    if model.startswith('inverse PINN'):
        P = S.inverse_pinn(tables(logs), 'pitch_f', keys, START, seed)
    else:
        P = oe(logs, keys)
    ws = S.windows(tables(logs), W_OE)
    meas = np.concatenate([w.z.values for w in ws])
    fit = np.concatenate(S.run_windows_solver(ws, accel_f, P))
    return [dict(model=model, test='own flights', VAF_pitch=float(S.vaf(meas, fit)), RMSE_pitch_deg=float(np.degrees(np.sqrt(np.mean((meas - fit) ** 2)))),
                 swing_Hz=float(np.sqrt(P['k']) / (2 * np.pi)), **{f'c_{k}': v for k, v in P.items()})]


# ---------------------------------------------------------------- item 13: few points of the mass flights
def job_mass(model, held, seed):
    train = tuple(n for n in ON if n != held)
    off, on = tables(tuple(OFF)), tables(train)
    keys = KP if 'no friction' in model else KF
    wide = dict(limits=LIMITS['pitch']) if 'wide' in model else {}
    acc = accel_f_torch
    rows = []

    def keep(plant, n, how, P=None):
        rows.extend(dict(r, n_points=n, how=how, held_out=held) for r in (with_consts(evaluate(plant, model), P) if P else evaluate(plant, model)))

    if model.startswith('solver (output error'):
        P0 = oe(tuple(OFF), keys)
        keep(solver_plant(P0), 0, 'without-mass model', P0)
        for n in POINTS:
            P = few(model, train, keys, n, seed, P0)
            keep(solver_plant(P), n, 'adapted', P)
        return rows
    if model == 'inverse PINN':                                    # its constants in the solver; n points = every m-th sample of its windows
        P0 = S.inverse_pinn(off, 'pitch_f', keys, START, seed)
        keep(solver_plant(P0), 0, 'without-mass model', P0)
        total = sum(len(w) for w in S.active_windows(on))
        for n in POINTS:
            for how, st in (('adapted', P0), ('scratch', START)):
                P = S.inverse_pinn(on, 'pitch_f', keys, st, seed, every=max(1, round(total / n)))
                keep(solver_plant(P), n, how, P)
        return rows
    if model == 'PINC (learns its constants)':
        net0, c0 = N.train_pinc(off, acc, None, seed=seed, learn={k: START[k] for k in keys})
        keep(I.series_net(net0), 0, 'without-mass model', c0)
        for n in POINTS:
            net, c = N.train_pinc(on, acc, None, seed=seed, learn=c0, n_pairs=n, init=net0, epochs=FT_EPOCHS)
            keep(I.series_net(net), n, 'adapted', c)
            net, c = N.train_pinc(on, acc, None, seed=seed, learn={k: START[k] for k in keys}, n_pairs=n)
            keep(I.series_net(net), n, 'scratch', c)
        return rows
    w = 0.0 if model == 'FNN' else 1.0                              # PINC on the output-error constants of the same points, or FNN
    P0 = oe(tuple(OFF), keys)
    net0 = N.train_pinc(off, acc, P0, seed=seed, w_phys=w, **wide)
    keep(I.series_net(net0), 0, 'without-mass model')
    for n in POINTS:
        P = P0 if w == 0 else few(model, train, keys, n, seed, P0)
        for how, kw in (('adapted', dict(init=net0, epochs=FT_EPOCHS)), ('scratch', {})):
            net = N.train_pinc(on, acc, P, seed=seed, w_phys=w, n_pairs=n, **wide, **kw)
            keep(I.series_net(net), n, how, None if w == 0 else P)
    return rows


# ---------------------------------------------------------------- item 9 (1-DOF): another controller
def evaluate_ponly(plant, model):
    # the loop with the P-only controller: same Kp and Ka as the normal one, no integral and no derivative term
    normal = I.controller(1, 'att')
    G = dict(normal['G'], Ki=0.0, Kd=0.0)
    rows = []
    try:
        I.controller = lambda dof, mode: dict(normal, G=G, c1=[], c2=[])
        for test in P_TESTS:
            trim = PTRIM[S.GROUPS[1][test][0]]                     # the controller's M is the full one, the models use M minus the trim
            tabs = [p.assign(th_sp=p.th_sp - trim / (G['Kp'] * G['Ka']), I1=0.0, I2=0.0, e_prev=0.0) for p in I.test_tables(1, test)]
            ws = I.wins(tabs)
            rows.append(dict(model=model, setup='in the loop (setpoint in)', test=test, **I.score(ws, I.play(I.run_loop, ws, 1, plant), 1)))
            rows.append(dict(model=model, setup='direct (logged M in)', test=test, **I.score(ws, I.play(I.run_direct, ws, 1, plant), 1)))
    finally:
        I.controller = CONTROLLER
    return rows


CONTROLLER = I.controller


def trims():
    import pandas as pd
    s = pd.read_csv(f'{S.DATA}clean_summary.csv').set_index('name').M_trim
    return {n: float(s[n]) for n in ('P_steps', 'P_chirp_5deg')}


PTRIM = trims()


def job_ponly(train, model, seed):
    tabs = I.train_tables(1, train)
    both = lambda plant, name: I.evaluate(1, plant, name, NORMAL_TESTS) + evaluate_ponly(plant, name)
    Id = I.identify(1, train)
    if model == 'classical':
        return (with_consts(both(I.series_solver(Id['oe_pitch']), 'solver (output-error constants)'), Id['oe_pitch']) +
                with_consts(both(I.series_solver(Id['ind_pitch']), 'solver (indirect constants)'), Id['ind_pitch']))
    if model == 'inverse PINN':
        P = S.inverse_pinn([I.ptab(p) for p in tabs], 'pitch', KP, S.START, seed)
        return (with_consts(both(I.series_solver(P), 'solver (inverse-PINN constants)'), P) +
                with_consts(both(N.series(1, tabs, P, None, seed)[0], 'PINC (inverse-PINN constants)'), P))
    if model == 'FNN':
        return both(N.series(1, tabs, S.START, None, seed, w_phys=0.0)[0], model)
    if model == 'PINC (learns its constants)':
        plant, c = N.series(1, tabs, None, None, seed, learn=True)
        return with_consts(both(plant, model), c['pitch'])
    P = Id['ind_pitch'] if 'indirect' in model else Id['oe_pitch']
    return with_consts(both(N.series(1, tabs, P, None, seed)[0], model), P)


# ---------------------------------------------------------------- jobs
SETS = {**{str(n): (n,) for n in OFF + ON + [70]}, 'all without mass (65, 74, 75)': tuple(OFF), 'all with mass (71, 72, 73)': tuple(ON)}
SOLVERS = ['solver (output error, no friction)', 'solver (output error)', 'solver (output error, only k refitted)']
NETS = ['PINC (output-error constants, no friction)', 'PINC (output-error constants)', 'PINC (output-error constants), wide collocation',
        'PINC (output-error constants, only k refitted)', 'PINC (learns its constants)', 'FNN', 'inverse PINN']
P_MODELS = ['PINC (indirect constants)', 'PINC (output-error constants)', 'PINC (learns its constants)', 'FNN', 'inverse PINN']


def all_jobs():
    jobs = []
    add = lambda **j: jobs.append(j)
    for s in SETS:
        for m in ('output error, viscous', 'output error, viscous + friction'):
            add(kind='consts', train=s, model=m, seed=-1, held=0, cost=1)
        for seed in SEEDS:
            add(kind='consts', train=s, model='inverse PINN, viscous + friction', seed=seed, held=0, cost=COST['inv_window'] * (1 if len(SETS[s]) == 1 else 3))
    for held in ON:
        for m in SOLVERS + NETS:
            for seed in SEEDS:
                add(kind='mass', train='with mass', model=m, seed=seed, held=held, cost=COST[m] if m in COST else (2 if m in SOLVERS else COST['net']))
    for tr in ('same setup (logs 64, 66)', CL):
        add(kind='ponly', train=tr, model='classical', seed=-1, held=0, cost=3)
        for m in P_MODELS:
            for seed in SEEDS:
                add(kind='ponly', train=tr, model=m, seed=seed, held=0, cost=COST['inv_p'] if m == 'inverse PINN' else COST['net_p'])
    for j in jobs:
        j['id'] = '|'.join(['mass', j['kind'], j['train'], j['model'], str(j['seed']), str(j['held'])])
    return jobs


COST = {'inv_window': 1.5, 'net': 11, 'FNN': 3, 'inverse PINN': 40, 'inv_p': 7, 'net_p': 3}      # minutes on one core


def run_job(j):
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    seed = max(j['seed'], 0)
    try:
        if j['kind'] == 'consts':
            rows = job_consts(SETS[j['train']], j['model'], seed)
        elif j['kind'] == 'mass':
            rows = job_mass(j['model'], j['held'], seed)
        else:
            rows = job_ponly(j['train'], j['model'], seed)
    except Exception as e:
        import traceback
        return [dict(id='ERROR|' + j['id'], error=repr(e), trace=traceback.format_exc()[-1500:])]
    base = {a: j[a] for a in ('id', 'kind', 'train', 'seed')}
    base.update(secs=round(time.perf_counter() - t0, 1))
    return [{**base, **{a: (round(b, 6) if isinstance(b, float) else b) for a, b in r.items()}} for r in rows]


if __name__ == '__main__':
    task, ntasks = int(sys.argv[2]), int(sys.argv[3])
    jobs = all_jobs()
    if QUICK:                                                     # one job of every kind / model
        seen, keep = set(), []
        for j in jobs:
            key = (j['kind'], j['model'], j['train'] if j['kind'] == 'ponly' or j['model'].startswith('output') else '')
            if key not in seen:
                seen.add(key), keep.append(j)
        jobs = keep
        if len(sys.argv) > 4:
            jobs = [j for j in jobs if j['kind'] in sys.argv[4].split(',')]
    if task < 0:
        from collections import Counter
        print(len(jobs), 'jobs | about', round(sum(j['cost'] for j in jobs) / 60), 'core-hours'); print(Counter(j['kind'] for j in jobs)); sys.exit()
    out = 'results_test_mass' if QUICK else 'results_mass'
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
    print('mass task', task, ':', len(mine), 'jobs to run', flush=True)
    with Pool(int(os.environ.get('NCORES', 4))) as p, open(f'{out}/mass_task_{task:03d}_{int(time.time())}.jsonl', 'w') as f:
        for rows in p.imap(run_job, mine):
            for r in rows:
                f.write(json.dumps(r) + '\n')
            f.flush()
            print(rows[0]['id'], rows[0].get('secs', rows[0].get('error')), flush=True)
    print('mass task', task, 'done', flush=True)
