# Dec 2026 rig flights: train on ONE input type, test on every other type and on the validation flights V1-V7.
# Run:  python dec2026_study.py <part> <task> <ntasks>
#       part full    = the whole study, 20 seeds (Parts 1-4 below); its first jobs are the core jobs, so core results are reused
#       part seeds20 = Part 3 matrix only (output error, plain NN, PINC on output-error constants), 20 seeds
#       part core    = the same with 5 seeds (the cloud run of 2026-12-14);  part test = tiny check of every job kind
#       python dec2026_study.py core -1 1   -> prints the job list size, no training
# Every job writes its result lines to results/<part>_task_<N>_<time>.jsonl; jobs already there are skipped.
#
# Models (1-DOF pitch: M -> theta; 2-DOF pitch: M -> theta; 2-DOF cart: measured theta -> x)
#   output error             equation constants fitted by simulating the equation (scipy least_squares)
#   plain NN                 step network (state, input -> next state), data only
#   PINC (output-error consts) same network + physics loss with the output-error constants of the same training set
#   M1 ANT-X constants       published ANT-X constants in the same equation (1-DOF only)
# Score: free-run from the measured state at the start of every window (pitch 1 s, cart 5 s),
#        VAF over all windows of a flight group, and RMSE after 0.1 / 0.5 / 1 / 2 / 5 s.
import os, sys, json, glob, time
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch
from scipy.optimize import least_squares

torch.set_num_threads(1)                    # one core per training; trainings run side by side

DATA = 'data/clean/'
DT = 0.02                                   # one model step = 0.02 s (50 Hz)
DT250 = 0.004                               # one logged sample (250 Hz)
TAU = 0.02                                  # motor delay on M (pitch models)
QUICK = len(sys.argv) > 1 and sys.argv[1] in ('test', 'testfull')
SEEDS = list(range(20 if len(sys.argv) > 1 and sys.argv[1] in ('seeds20', 'full') else 5))   # part core: 5 seeds; seeds20 / full: 20 seeds
INV_STEPS = 600 if QUICK else 30000         # inverse PINN steps (rig setting)
W_DATA = 3000.0                             # inverse PINN data weight (rig setting)
SCALE = 0.3                                 # signal scale used by the inverse PINN losses
EPOCHS = 200 if QUICK else 10000            # PINC / plain NN epochs (report setting)

vaf = lambda y, y_model: max(1 - np.var(y - y_model) / np.var(y), 0) * 100

# ---------------------------------------------------------------- flights and groups
GROUPS = {
    1: {'A impulse': ['A_impulse_M005', 'A_impulse_M015'],
        'B steps': ['B_steps'],
        'C chirp': ['C_chirp_5deg', 'C_chirp_10deg'],
        'H doublet': ['H_doublet_A003', 'H_doublet_A007', 'H_doublet_T02', 'H_doublet_T05'],
        'V1 impulse': ['V1_impulse_M010_T03', 'V1_impulse_M012'],
        'V2 steps': ['V2_steps'],
        'V3 long chirp': ['V3_chirp_long'],
        'V4 step + chirp': ['V4_step_chirp']},
    2: {'D attitude doublet': ['D_attdoublet_5deg_T10', 'D_attdoublet_10deg_T06', 'D_attdoublet_10deg_T08',
                               'D_attdoublet_15deg_T06', 'D_attdoublet_20deg_T05'],
        'E position steps': ['E_possteps_1', 'E_possteps_2', 'E_possteps_3'],
        'F position chirp': ['F_poschirp'],
        'G velocity doublet': ['G_veldoublet_015_T2', 'G_veldoublet_035_T15'],
        'V5 attitude doublet': ['V5_attdoublet_12p5deg_T07'],
        'V6 position steps': ['V6_possteps'],
        'V7 long position chirp': ['V7_poschirp_long']},
}
TRAIN_SETS = {dof: {g: [g] for g in G if not g.startswith('V')} for dof, G in GROUPS.items()}
for dof in TRAIN_SETS:
    TRAIN_SETS[dof]['all mixed'] = [g for g in GROUPS[dof] if not g.startswith('V')]   # never train on V*
TRAIN_SETS[1]['hover mixed'] = ['B steps', 'C chirp', 'H doublet']                   # 1-DOF motors on only (impulses are motors off)
OLD = {1: {'old impulse': [f'old_impulse_{i}' for i in range(1, 5)], 'old impulse test': ['old_impulse_5'],    # November flights
           'old doublet': [f'old_doublet_{i}' for i in range(1, 5)], 'old doublet test': ['old_doublet_5', 'old_doublet_6']},
       2: {'old cart': ['old_position_1', 'old_position_3', 'old_velocity_doublet_2', 'old_velocity_doublet_3'],
           'old cart test': ['old_position_2', 'old_velocity_doublet_4'],
           'old attitude doublet': ['old_attitude_doublet_1', 'old_attitude_doublet_3', 'old_attitude_doublet_4'],
           'old attitude doublet test': ['old_attitude_doublet_5'],
           'old position steps': ['old_position_1', 'old_position_3'],
           'old velocity doublet': ['old_velocity_doublet_2', 'old_velocity_doublet_3']}}
OLD_TEST = {1: ['old impulse test', 'old doublet test'], 2: ['old attitude doublet test', 'old cart test']}
WIN = {(1, 'pitch'): 50, (2, 'pitch'): 50, (2, 'cart'): 250}                         # score window in steps (pitch 1 s, cart 5 s)
HORIZONS = [5, 25, 50, 100, 250]                                                     # 0.1, 0.5, 1, 2, 5 s
CASES = [(1, 'pitch'), (2, 'pitch'), (2, 'cart')]


def felt_250(t, u, tau):
    # command felt at every 250 Hz sample: the command sent tau seconds before
    return np.interp(t - tau, t, u)


def lag_250(u, Tm):
    # first-order motor lag with time constant Tm (s) on a 250 Hz signal
    if Tm <= 0:
        return u
    a = 1 - np.exp(-DT250 / Tm)
    out = np.empty_like(u)
    out[0] = u[0]
    for k in range(1, len(u)):
        out[k] = out[k - 1] + a * (u[k] - out[k - 1])
    return out


@lru_cache(maxsize=None)
def pieces(dof, part, name, tau=TAU, Tm=0.0):
    # one flight -> list of 50 Hz tables (z, v, u, a), one per gap-free piece longer than 1 s
    # pitch: z = theta, v = gyro q, u = M felt after the delay tau (and motor lag Tm); cart: z = x, v = cart speed, u = theta, a = accelerometer
    path = f'data/clean_old/{dof}dof/{name}.csv' if name.startswith('old_') else f'{DATA}{dof}dof/{name}.csv'
    f = pd.read_csv(path)
    out = []
    for _, g in f.groupby('seg'):
        if len(g) < 250:
            continue
        t = g.t.values
        if part == 'pitch':
            z, v, u, a = g.theta.values, g.q.values, lag_250(felt_250(t, g.M.values, tau), Tm), np.zeros(len(g))
        else:
            z, v, u, a = g.x.values, g.v.values, g.theta.values, g.ax.values
        n = len(g) // 5
        out.append(pd.DataFrame(dict(t=t[:5 * n:5], z=z[:5 * n:5], v=v[:5 * n:5], u=u[:5 * n].reshape(n, 5).mean(axis=1),
                                     a=a[:5 * n].reshape(n, 5).mean(axis=1), th_sp=(g.theta_sp.values[:5 * n:5] if 'theta_sp' in g else np.zeros(n)))))
    return out


def group_pieces(dof, part, groups, tau=TAU, Tm=0.0):
    names = [n for g in groups for n in (GROUPS[dof][g] if g in GROUPS[dof] else OLD[dof][g])]
    return [p for n in names for p in pieces(dof, part, n, tau, Tm)]


def windows(tables, W):
    # cut every piece into windows of W steps (a last piece shorter than W but over 1 s is kept as its own window)
    out = []
    for p in tables:
        for i0 in range(0, len(p), W):
            w = p.iloc[i0:i0 + W]
            if len(w) >= 50:
                out.append(w)
    return out


# ---------------------------------------------------------------- equations
def accel_pitch(z, v, u, k=0.0, cd=0.0, mu=0.0, b=0.0):
    # b = constant push (trim left in M, offsets); works also when the spring k is 0 (hover)
    return -cd * v - k * z + mu * u + b


def accel_cart(z, v, u, kbar=0.0, cbar=0.0, Fc=0.0, thb=0.0):
    return -cbar * v - kbar * (u - thb) - Fc * np.tanh(v / 0.01)


def accel_cart_torch(z, v, u, kbar=0.0, cbar=0.0, Fc=0.0, thb=0.0):
    return -cbar * v - kbar * (u - thb) - Fc * torch.tanh(v / 0.01)


EQ = {'pitch': (accel_pitch, accel_pitch), 'cart': (accel_cart, accel_cart_torch)}
KEYS = {'pitch': ('k', 'cd', 'mu', 'b'), 'cart': ('kbar', 'cbar', 'Fc', 'thb')}
START = dict(k=16.0, cd=1.0, mu=150.0, b=0.0, kbar=4.0, cbar=1.0, Fc=0.1, thb=0.0)
LOW = dict(k=0.0, cd=0.0, mu=0.0, b=-50.0, kbar=0.0, cbar=0.0, Fc=0.0, thb=-0.1)
HIGH = dict(k=400.0, cd=60.0, mu=3000.0, b=50.0, kbar=20.0, cbar=10.0, Fc=2.0, thb=0.1)
ANTX = dict(k=3.437**2, cd=2 * 0.0836 * 3.437, mu=358.5, b=0.0)     # M1: published ANT-X 1-DOF constants (Panza 2020)


def solver_step(z, v, u, accel, c):
    # RK4, 4 sub-steps per 0.02 s (works on arrays: all windows at once)
    h = DT / 4
    for _ in range(4):
        a1 = accel(z, v, u, **c)
        a2 = accel(z + h / 2 * v, v + h / 2 * a1, u, **c)
        a3 = accel(z + h / 2 * (v + h / 2 * a1), v + h / 2 * a2, u, **c)
        a4 = accel(z + h * (v + h / 2 * a2), v + h * a3, u, **c)
        z, v = z + h * (v + h / 6 * (a1 + a2 + a3)), v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
    return z, v


def run_windows_solver(wins, accel, c):
    # free-run every window from its measured first state; windows of equal length run together
    out = [None] * len(wins)
    by_len = {}
    for i, w in enumerate(wins):
        by_len.setdefault(len(w), []).append(i)
    for n, idx in by_len.items():
        U = np.array([wins[i].u.values for i in idx])
        z = np.array([wins[i].z.values[0] for i in idx])
        v = np.array([wins[i].v.values[0] for i in idx])
        Z = [z]
        for k in range(n - 1):
            z, v = solver_step(z, v, U[:, k], accel, c)
            Z.append(z)
        Z = np.array(Z).T
        for j, i in enumerate(idx):
            out[i] = Z[j]
    return out


def fit_oe(wins, part, keys, start, every=1, fixed=None):
    # output error: constants that make the free-run equation match the windows; every = use every k-th sample only (data size)
    fixed = fixed or {}
    meas = np.concatenate([w.z.values[::every] for w in wins])

    def errors(values):
        c = {**fixed, **dict(zip(keys, values))}
        return np.concatenate([p[::every] for p in run_windows_solver(wins, EQ[part][0], c)]) - meas

    x0 = [min(max(start[k], LOW[k]), HIGH[k]) for k in keys]
    r = least_squares(errors, x0, bounds=([LOW[k] for k in keys], [HIGH[k] for k in keys]))
    return {**fixed, **dict(zip(keys, map(float, r.x)))}


@lru_cache(maxsize=None)
def output_error(dof, part, train, flights=None, keys=None, tau=TAU, Tm=0.0, every=1):
    # constants that make the free-run equation match the training windows (flights = one flight only, for the spread table)
    tables = [p for n in flights for p in pieces(dof, part, n, tau, Tm)] if flights else group_pieces(dof, part, train_groups(dof, train), tau, Tm)
    return fit_oe(windows(tables, WIN[(dof, part)]), part, keys or KEYS[part], START, every)


def train_groups(dof, train):
    return TRAIN_SETS[dof].get(train) or [g.strip() for g in train.split('+')]


# ---------------------------------------------------------------- networks
def derivative(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


class StepNet(torch.nn.Module):
    # Network: (z, v, u, u_before, dt) -> (z, v) after time dt (the report's PINC / plain NN)
    def __init__(self, mean, std, change):
        super().__init__()
        self.mean, self.std, self.change = mean, std, change
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(5, 32), torch.nn.Tanh(),   # 5 inputs: z, v, u, u_before, dt
            torch.nn.Linear(32, 32), torch.nn.Tanh(),  # hidden layer 2
            torch.nn.Linear(32, 32), torch.nn.Tanh(),  # hidden layer 3
            torch.nn.Linear(32, 2))                    # change of z, change of v

    def forward(self, z, v, u, u_before, dt):
        x = torch.cat([(z - self.mean[0]) / self.std[0], (v - self.mean[1]) / self.std[1],
                       (u - self.mean[2]) / self.std[2], (u_before - self.mean[3]) / self.std[3], dt / DT], dim=1)
        out = self.layers(x)
        return z + self.change[0] * out[:, 0:1], v + self.change[1] * out[:, 1:2]


def train_pinc(tables, accel, constants, seed=0, epochs=EPOCHS, lr=1e-3, w_phys=1.0, n_phys=2000, every=1, learn=None, n_pairs=None):
    # w_phys = 0 -> plain NN (data only); every = keep every k-th pair (data size);
    # learn = start values -> the constants are trained together with the network (PINC learns its constants); returns (net, constants)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = []
    for p in tables:
        z, v, u = p.z.values, p.v.values, p.u.values
        rows.append(np.column_stack([z[1:-1], v[1:-1], u[1:-1], u[:-2], z[2:], v[2:]]))
    A = np.vstack(rows)[::every]
    if n_pairs is not None:                     # sparse data: only this many one-step examples, picked at random
        A = A[rng.choice(len(A), min(n_pairs, len(A)), replace=False)]
    z0, v0, u0, ub0, z1, v1 = [torch.tensor(A[:, i], dtype=torch.float32).view(-1, 1) for i in range(6)]
    d = (A[:, 4:6] - A[:, :2]).std(0) + 1e-9
    low, high = A[:, :4].min(0), A[:, :4].max(0)
    pad = 0.2 * (high - low)
    net = StepNet(mean=A[:, :4].mean(0), std=A[:, :4].std(0) + 1e-6, change=d)
    hat = {}
    if learn:                                   # positive constants trained as log, the push b as it is
        hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(max(x, 1e-3)) if k in POSITIVE else x))) for k, x in learn.items()}
    now = lambda: {k: (p.exp() if k in POSITIVE else p) for k, p in hat.items()} if learn else constants
    opt = torch.optim.Adam(list(net.parameters()) + list(hat.values()), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 20)
    for i in range(epochs):
        opt.zero_grad()
        z, v = net(z0, v0, u0, ub0, torch.full_like(z0, DT))
        data = (((z - z1) / d[0])**2).mean() + (((v - v1) / d[1])**2).mean()
        z, v = net(z0, v0, u0, ub0, torch.zeros_like(z0))
        start = (((z - z0) / d[0])**2).mean() + (((v - v0) / d[1])**2).mean()
        physics = torch.tensor(0.0)
        if w_phys > 0:
            made_up = [torch.tensor(rng.uniform(low[j] - pad[j], high[j] + pad[j], n_phys), dtype=torch.float32).view(-1, 1) for j in range(4)]
            dt = torch.tensor(rng.uniform(0, DT, n_phys), dtype=torch.float32).view(-1, 1).requires_grad_(True)
            z, v = net(*made_up, dt)
            dz, dv = derivative(z, dt), derivative(v, dt)
            physics = (((dz - v) * DT / d[0])**2).mean() + (((dv - accel(z, v, made_up[2], **now())) * DT / d[1])**2).mean()
        loss = data + start + w_phys * physics
        loss.backward()
        opt.step()
        sched.step()
    if learn:
        return net, {k: float(x.detach()) for k, x in now().items()}
    return net


def run_windows_net(wins, net):
    # free-run the step network on every window, all windows of one length at once
    out = [None] * len(wins)
    by_len = {}
    for i, w in enumerate(wins):
        by_len.setdefault(len(w), []).append(i)
    with torch.no_grad():
        for n, idx in by_len.items():
            U = torch.tensor(np.array([wins[i].u.values for i in idx]), dtype=torch.float32)
            z = torch.tensor([[wins[i].z.values[0]] for i in idx], dtype=torch.float32)
            v = torch.tensor([[wins[i].v.values[0]] for i in idx], dtype=torch.float32)
            dt = torch.full_like(z, DT)
            Z = [z[:, 0].numpy().copy()]
            for k in range(n - 1):
                ub = U[:, k - 1:k] if k > 0 else U[:, 0:1]
                z, v = net(z, v, U[:, k:k + 1], ub, dt)
                Z.append(z[:, 0].numpy().copy())
            Z = np.array(Z).T
            for j, i in enumerate(idx):
                out[i] = Z[j]
    return out


# ---------------------------------------------------------------- scores
def scores(dof, part, play, tau=TAU, Tm=0.0, groups=None):
    # play(windows) -> list of free-run predictions; one row of scores per test group
    rows = []
    for g in groups or GROUPS[dof]:
        tables = group_pieces(dof, part, [g], tau, Tm)
        wins = windows(tables, WIN[(dof, part)])
        pred = play(wins)
        meas = np.concatenate([w.z.values for w in wins])
        row = dict(test=g, VAF=vaf(meas, np.concatenate(pred)))
        # long rollout: 5 s windows for the pitch, whole gap-free pieces for the cart
        long_w = windows(tables, 250) if part == 'pitch' else [p for p in tables if len(p) >= 50]
        row['VAF_long'] = vaf(np.concatenate([w.z.values for w in long_w]), np.concatenate(play(long_w)))
        # horizon: restart every 0.5 s inside each piece, error exactly h steps later
        hw = [p.iloc[i0:i0 + max(HORIZONS) + 1] for p in tables for i0 in range(0, len(p) - 6, 25)]
        hp = play(hw)
        for h in HORIZONS:
            e = [hp[i][h] - hw[i].z.values[h] for i in range(len(hw)) if len(hw[i]) > h]
            unit = np.degrees if part == 'pitch' else (lambda a: 100 * a)                  # deg or cm
            row[f'rmse_{h * DT:g}s'] = float(unit(np.sqrt(np.mean(np.square(e))))) if e else None
        rows.append(row)
    return rows


# ---------------------------------------------------------------- jobs
def job_classical(dof, part, train):
    c = output_error(dof, part, train)
    rows = [dict(model='output error', **c, **r) for r in scores(dof, part, lambda w: run_windows_solver(w, EQ[part][0], c))]
    if dof == 1 and train == 'all mixed':                    # M1: published ANT-X constants
        rows += [dict(model='M1 ANT-X constants', **ANTX, **r) for r in scores(dof, part, lambda w: run_windows_solver(w, EQ[part][0], ANTX))]
    return rows


def job_spread(dof, part, flight):
    c = output_error(dof, part, None, (flight,))
    wins = windows(pieces(dof, part, flight), WIN[(dof, part)])
    fit = vaf(np.concatenate([w.z.values for w in wins]), np.concatenate(run_windows_solver(wins, EQ[part][0], c)))
    return [dict(model='output error, one flight', flight=flight, train_VAF=fit, **c)]


def job_net(dof, part, train, model, seed):
    tables = group_pieces(dof, part, TRAIN_SETS[dof][train])
    if model == 'plain NN':
        net = train_pinc(tables, None, {}, seed=seed, w_phys=0.0)
    else:
        net = train_pinc(tables, EQ[part][1], output_error(dof, part, train), seed=seed)
    return [dict(model=model, **r) for r in scores(dof, part, lambda w: run_windows_net(w, net))]


# ================================================================ full study (part full): Parts 1, 2 and 4
# Part 1 equation levels for the pitch (his page 9); delay and lag are fixed, in seconds
LEVELS = {
    '1 push only': (('mu', 'b'), 0.0, 0.0),
    '2 + damping': (('cd', 'mu', 'b'), 0.0, 0.0),
    '3 + spring': (('k', 'cd', 'mu', 'b'), 0.0, 0.0),
    '4 + 20 ms delay': (('k', 'cd', 'mu', 'b'), TAU, 0.0),
    '5 + 20 ms motor lag': (('k', 'cd', 'mu', 'b'), TAU, 0.02),
    '4b no spring + 20 ms delay': (('cd', 'mu', 'b'), TAU, 0.0),          # hover: holding an angle needs no moment
    '5b + 30 ms motor lag': (('k', 'cd', 'mu', 'b'), TAU, 0.03),       # item 8 (mixed sets only)
    '5c + 40 ms motor lag': (('k', 'cd', 'mu', 'b'), TAU, 0.04),
}
DEFAULT_LEVEL = '4 + 20 ms delay'
SIZES = [1, 2, 4, 8]                        # data size 1, 1/2, 1/4, 1/8 (every k-th sample)
POSITIVE = ['k', 'cd', 'mu', 'kbar', 'cbar', 'Fc']
TRAIN_SETS[1]['old impulse'] = ['old impulse']                                       # item 13: November flights only
TRAIN_SETS[1]['old + new impulse'] = ['old impulse', 'A impulse']
TRAIN_SETS[2]['old cart'] = ['old cart']
TRAIN_SETS[2]['old + new (all mixed)'] = ['old cart', 'D attitude doublet', 'E position steps', 'F position chirp', 'G velocity doublet']
OLD_SETS = {1: ['old impulse', 'A impulse', 'old + new impulse'], 2: ['old cart', 'all mixed', 'old + new (all mixed)']}
MAIN_SETS = {dof: [t for t in TRAIN_SETS[dof] if not t.startswith('old')] for dof in TRAIN_SETS}
# new + old flights in every training set that has old flights of the same type (his ask 2026-12-15)
TRAIN_SETS[1]['A impulse, new + old'] = ['A impulse', 'old impulse']
TRAIN_SETS[1]['H doublet, new + old'] = ['H doublet', 'old doublet']
TRAIN_SETS[1]['hover mixed, new + old'] = ['B steps', 'C chirp', 'H doublet', 'old doublet']
TRAIN_SETS[1]['all mixed, new + old'] = ['A impulse', 'B steps', 'C chirp', 'H doublet', 'old impulse', 'old doublet']
TRAIN_SETS[2]['D attitude doublet, new + old'] = ['D attitude doublet', 'old attitude doublet']
TRAIN_SETS[2]['E position steps, new + old'] = ['E position steps', 'old position steps']
TRAIN_SETS[2]['G velocity doublet, new + old'] = ['G velocity doublet', 'old velocity doublet']
TRAIN_SETS[2]['all mixed, new + old'] = ['D attitude doublet', 'E position steps', 'F position chirp', 'G velocity doublet',
                                         'old attitude doublet', 'old position steps', 'old velocity doublet']
NEW_OLD_SETS = {dof: [t for t in TRAIN_SETS[dof] if t.endswith('new + old')] for dof in TRAIN_SETS}


def setting(part, level):
    # (constants, delay, lag) for a pitch level; the cart always uses its own 4 constants and no delay
    return LEVELS[level] if part == 'pitch' else (KEYS['cart'], TAU, 0.0)


def test_groups(dof, train):
    # every new group and validation flight; held-out old flights too when the training set has old flights
    has_old = train in sum(OLD_SETS.values(), []) or train.endswith('new + old')
    return list(GROUPS[dof]) + (OLD_TEST[dof] if has_old else [])


def solver_scores(dof, part, c, tau, Tm, groups=None):
    return scores(dof, part, lambda w: run_windows_solver(w, EQ[part][0], c), tau, Tm, groups)


def equation_error(tables, part, keys, every=1):
    # least squares on the equation itself: measured acceleration (slope of the measured rate) = equation
    A, y = [], []
    for p in tables:
        z, v, u = p.z.values, p.v.values, p.u.values
        acc = (v[2:] - v[:-2]) / (2 * DT)
        z, v, u = z[1:-1], v[1:-1], u[1:-1]
        cols = {'k': -z, 'cd': -v, 'mu': u, 'b': np.ones_like(z),
                'kbar': -u, 'cbar': -v, 'Fc': -np.tanh(v / 0.01), 'thb': np.ones_like(z)}
        A.append(np.column_stack([cols[k] for k in keys])[::every])
        y.append(acc[::every])
    x, *_ = np.linalg.lstsq(np.vstack(A), np.concatenate(y), rcond=None)
    c = dict(zip(keys, map(float, x)))
    if 'thb' in c:                          # the cart's constant column is kbar * thb
        c['thb'] = c['thb'] / c['kbar'] if c['kbar'] != 0 else 0.0
    return c


def hand_method(tables):
    # transient-response analysis of each free swing after a kick: period -> damped frequency, log decrement -> xi,
    # mu from the kick (rate gained during the kick / sum of the kick); averaged over the swings
    from scipy.signal import find_peaks
    out = []
    for p in tables:
        u, z, v = p.u.values, p.z.values, p.v.values
        on = np.nonzero(np.abs(u) > 0.5 * np.abs(u).max())[0]
        if len(on) == 0:
            continue
        k0, k1 = on[0], on[-1] + 1
        rest = z[-50:].mean()
        swing = z[k1:] - rest
        pk, _ = find_peaks(np.abs(swing), distance=5)
        pk = [i for i in pk if abs(swing[i]) > 0.1 * np.abs(swing).max()]
        if len(pk) < 3:
            continue
        T = 2 * np.mean(np.diff(pk)) * DT                       # peaks of |swing| are half a period apart
        amp = np.abs(swing[pk])
        delta = np.mean(np.log(amp[:-1] / amp[1:])) * 2             # decrement per full period
        xi = delta / np.sqrt(4 * np.pi**2 + delta**2)
        wn = 2 * np.pi / T / np.sqrt(1 - xi**2)
        mu = (v[k1] - v[k0]) / (u[k0:k1].sum() * DT)
        out.append(dict(k=wn**2, cd=2 * xi * wn, mu=mu, b=0.0))
    return {k: float(np.mean([o[k] for o in out])) for k in out[0]} if out else None


class TimeNet(torch.nn.Module):
    # Network: time t -> signal(s) at t, 3 hidden layers of 32 (the report's inverse PINN)
    def __init__(self, T, scale, outputs=1):
        super().__init__()
        self.T, self.scale = T, scale
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(1, 32), torch.nn.Tanh(),          # hidden layer 1
            torch.nn.Linear(32, 32), torch.nn.Tanh(),         # hidden layer 2
            torch.nn.Linear(32, 32), torch.nn.Tanh(),         # hidden layer 3
            torch.nn.Linear(32, outputs))                     # z (or theta and x)

    def forward(self, t):
        return self.scale * self.layers(2 * t / self.T - 1)


def T_(a):
    return torch.tensor(np.asarray(a, dtype=float), dtype=torch.float32).view(-1, 1)


def active_windows(tables, n=3, W=250):
    # the n 5-s windows (non-overlapping) where the signal moves most: the inverse PINN trains on these
    cand = [p.iloc[i0:i0 + W].reset_index(drop=True) for p in tables for i0 in range(0, len(p) - W + 1, W // 2)]
    cand.sort(key=lambda w: -w.z.std())
    out = []
    for w in cand:
        if all(abs(w.t[0] - o.t[0]) >= W * DT or not np.isclose(w.t[0] % 1e6, o.t[0] % 1e6, atol=0) for o in out):
            out.append(w)
        if len(out) == n:
            break
    return out or [p.reset_index(drop=True) for p in tables[:n]]


def train_inverse_pinn(w, part, keys, start, seed=0, every=1, steps=INV_STEPS, w_data=W_DATA, rate_shift=None, accel_data=False, smooth=False, mask=False):
    # one window: network t -> z(t); physics loss = equation at every point, data loss on every k-th point;
    # rate_shift (steps) = also fit the measured rate, shifted by that many 50 Hz steps (item 7); accel_data = also fit the accelerometer (item 12)
    torch.manual_seed(seed)
    t = w.t.values - w.t.values[0]
    z_meas = w.z.values - (w.z.values[0] if part == 'cart' else 0.0)
    if smooth:
        from scipy.signal import savgol_filter
        z_meas = savgol_filter(z_meas, 11, 3)
    tt, uu = T_(t), T_(w.u.values)
    keep = torch.arange(0, len(t), every)
    net = TimeNet(t[-1], SCALE)
    hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(max(start[k], 1e-3)) if k in POSITIVE else start[k]))) for k in keys}
    now = lambda: {k: (p.exp() if k in POSITIVE else p) for k, p in hat.items()}
    opt = torch.optim.Adam(list(net.parameters()) + list(hat.values()), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3 / 20)
    zz = T_(z_meas)
    if mask:                                    # idea 1: no physics points within 2 steps of a command jump (the network cannot bend that fast)
        du = np.abs(np.diff(w.u.values, prepend=w.u.values[0]))
        jump = du > 5 * np.median(du) + 1e-9
        near = np.convolve(jump.astype(float), np.ones(5), mode='same') > 0
        phys_ok = torch.tensor(~near)
    if rate_shift is not None:
        rate = np.roll(w.v.values, -rate_shift)
        rr = T_(rate)
    if accel_data:
        aa = T_(w.a.values)
    for i in range(steps):
        opt.zero_grad()
        t_phys = tt.clone().requires_grad_(True)
        z = net(t_phys)
        zd = derivative(z, t_phys)
        zdd = derivative(zd, t_phys)
        res = ((zdd - EQ[part][1](z, zd, uu, **now())) / SCALE)**2
        physics = res[phys_ok].mean() if mask else res.mean()
        data = (((z[keep] - zz[keep]) / SCALE)**2).mean()
        if rate_shift is not None:
            data = data + (((zd[keep] - rr[keep]) / (SCALE * 4))**2).mean()
        if accel_data:
            data = data + (((zdd[keep] - aa[keep]) / (SCALE * 4))**2).mean()
        loss = physics + w_data * data
        loss.backward()
        opt.step()
        sched.step()
    return {k: float(x.detach()) for k, x in now().items()}


def inverse_pinn(tables, part, keys, start, seed, every=1, **kw):
    # inverse PINN on the 3 busiest 5 s windows of the training flights, constants averaged
    fits = [train_inverse_pinn(w, part, keys, start, seed, every, **kw) for w in active_windows(tables)]
    return {k: float(np.mean([f[k] for f in fits])) for k in keys}


def full_constants(c, part):
    # fill the constants a level leaves out with 0 (k = 0: no spring, cd = 0: no damping)
    return {k: c.get(k, 0.0) for k in KEYS[part]}


def job_grid_classical(dof, part, train, level, every):
    keys, tau, Tm = setting(part, level)
    tables = group_pieces(dof, part, train_groups(dof, train), tau, Tm)
    groups = test_groups(dof, train)
    rows = []
    oe = full_constants(output_error(dof, part, train, None, keys, tau, Tm, every), part)
    ee = full_constants(equation_error(tables, part, keys, every), part)
    rows += [dict(model='output error', **oe, **r) for r in solver_scores(dof, part, oe, tau, Tm, groups)]
    rows += [dict(model='equation error', **ee, **r) for r in solver_scores(dof, part, ee, tau, Tm, groups)]
    if dof == 1 and 'impulse' in train and every == 1:
        hm = hand_method(tables)
        if hm:
            rows += [dict(model='transient-response analysis (hand)', **hm, **r) for r in solver_scores(dof, part, hm, tau, Tm, groups)]
    if dof == 1 and train == 'all mixed' and level == DEFAULT_LEVEL and every == 1:
        rows += [dict(model='M1 ANT-X constants', **ANTX, **r) for r in solver_scores(dof, part, ANTX, tau, Tm, groups)]
    return rows


def job_grid_inverse(dof, part, train, level, every, seed, start_scale=1.0):
    # inverse PINN constants -> the equation (M4 when level = default) and, at size 1 default, PINC on them (M2)
    keys, tau, Tm = setting(part, level)
    tables = group_pieces(dof, part, train_groups(dof, train), tau, Tm)
    groups = test_groups(dof, train)
    start = {k: START[k] * start_scale if k != 'b' and k != 'thb' else START[k] for k in keys}
    inv = full_constants(inverse_pinn(tables, part, keys, start, seed, every), part)
    rows = [dict(model='inverse PINN (equation)', **inv, **r) for r in solver_scores(dof, part, inv, tau, Tm, groups)]
    if level in (DEFAULT_LEVEL, '4b no spring + 20 ms delay', 'cart') and every == 1 and start_scale == 1.0:
        net = train_pinc(tables, EQ[part][1], inv, seed=seed)
        rows += [dict(model='PINC (inverse-PINN constants)', **r) for r in scores(dof, part, lambda w: run_windows_net(w, net), tau, Tm, groups)]
    return rows


def job_grid_learn(dof, part, train, level, every, seed, start_scale=1.0):
    # PINC learns its constants (M3): network and constants trained together, from the start guesses
    keys, tau, Tm = setting(part, level)
    tables = group_pieces(dof, part, train_groups(dof, train), tau, Tm)
    start = {k: START[k] * start_scale if k not in ('b', 'thb') else START[k] for k in keys}
    net, c = train_pinc(tables, EQ[part][1], None, seed=seed, every=every, learn=start)
    return [dict(model='PINC (learns its constants)', **full_constants(c, part), **r)
            for r in scores(dof, part, lambda w: run_windows_net(w, net), tau, Tm, test_groups(dof, train))]


def job_old_new_net(dof, part, train, model, seed):
    tables = group_pieces(dof, part, train_groups(dof, train))
    if model == 'plain NN':
        net = train_pinc(tables, None, {}, seed=seed, w_phys=0.0)
    else:
        net = train_pinc(tables, EQ[part][1], output_error(dof, part, train), seed=seed)
    return [dict(model=model, **r) for r in scores(dof, part, lambda w: run_windows_net(w, net), groups=test_groups(dof, train))]


def job_oe_multistart(dof, part, n=30):
    # item 3: output error from 30 random start guesses (0.1x to 10x the usual start), all mixed
    rng = np.random.default_rng(0)
    wins = windows(group_pieces(dof, part, train_groups(dof, 'all mixed')), WIN[(dof, part)])
    keys = KEYS[part]
    meas = np.concatenate([w.z.values for w in wins])
    rows = []
    for i in range(n):
        start = {k: (START[k] * 10**rng.uniform(-1, 1) if k in POSITIVE else rng.uniform(LOW[k], HIGH[k]) * 0.5) for k in keys}
        c = fit_oe(wins, part, keys, start)
        fit = vaf(meas, np.concatenate(run_windows_solver(wins, EQ[part][0], c)))
        v_rows = solver_scores(dof, part, c, TAU, 0.0, [g for g in GROUPS[dof] if g.startswith('V')])
        rows.append(dict(model='output error, random start', start_no=i, **{f'start_{k}': start[k] for k in keys}, **c,
                         train_VAF=fit, VAF_V_mean=float(np.mean([r['VAF'] for r in v_rows]))))
    return rows


def job_oe_initial(dof, part):
    # item 4: output error that also estimates the start state (z0, v0) of every training window
    from scipy.sparse import lil_matrix
    wins = windows(group_pieces(dof, part, train_groups(dof, 'all mixed')), WIN[(dof, part)])
    keys, nk = KEYS[part], len(KEYS[part])
    meas = np.concatenate([w.z.values for w in wins])
    lens = [len(w) for w in wins]
    offs = np.cumsum([0] + lens)

    def errors(x):
        c = dict(zip(keys, x[:nk]))
        moved = []
        for i, w in enumerate(wins):
            z0, v0 = w.z.values.copy(), w.v.values.copy()
            z0[0], v0[0] = x[nk + 2 * i], x[nk + 2 * i + 1]
            moved.append(pd.DataFrame(dict(z=z0, v=v0, u=w.u.values)))
        return np.concatenate(run_windows_solver(moved, EQ[part][0], c)) - meas

    sp = lil_matrix((len(meas), nk + 2 * len(wins)), dtype=int)
    sp[:, :nk] = 1
    for i in range(len(wins)):
        sp[offs[i]:offs[i + 1], nk + 2 * i:nk + 2 * i + 2] = 1
    x0 = [START[k] for k in keys] + [a for w in wins for a in (w.z.values[0], w.v.values[0])]
    lo = [LOW[k] for k in keys] + [-np.inf] * 2 * len(wins)
    hi = [HIGH[k] for k in keys] + [np.inf] * 2 * len(wins)
    r = least_squares(errors, x0, bounds=(lo, hi), jac_sparsity=sp)
    c = dict(zip(keys, map(float, r.x[:nk])))
    return [dict(model='output error, start state estimated', **c, **s) for s in solver_scores(dof, part, c, TAU, 0.0)]


@lru_cache(maxsize=None)
def gyro_lag_ms(dof, name):
    # item 7: shift (ms) of the gyro rate q that best matches the slope of the measured angle, at 250 Hz
    f = pd.read_csv(f'{DATA}{dof}dof/{name}.csv')
    best = []
    for _, g in f.groupby('seg'):
        if len(g) < 500:
            continue
        th, q = g.theta.values, g.q.values
        dth = np.gradient(th, DT250)
        lags = range(-20, 21)                                       # -80 .. +80 ms
        err = [np.mean((np.roll(q, L)[25:-25] - dth[25:-25])**2) for L in lags]
        best.append((lags[int(np.argmin(err))] * 4, len(g)))
    return float(np.average([b[0] for b in best], weights=[b[1] for b in best])) if best else 0.0


def job_gyro_timing():
    return [dict(model='gyro timing check', dof=dof, flight=n, gyro_lag_ms=gyro_lag_ms(dof, n))
            for dof in GROUPS for g in GROUPS[dof] for n in GROUPS[dof][g]]


def job_rate(dof, seed, shifted):
    # item 7: inverse PINN (pitch, all mixed) that also fits the gyro rate, raw or shifted by the measured lag
    keys, tau, Tm = setting('pitch', DEFAULT_LEVEL)
    tables = group_pieces(dof, 'pitch', train_groups(dof, 'all mixed'), tau, Tm)
    lag = np.median([gyro_lag_ms(dof, n) for g in train_groups(dof, 'all mixed') for n in GROUPS[dof][g]])
    shift = int(round(-lag / 1000 / DT)) if shifted else 0
    inv = inverse_pinn(tables, 'pitch', keys, START, seed, rate_shift=shift)
    label = f'inverse PINN + gyro rate ({"shifted by " + str(round(lag)) + " ms" if shifted else "as logged"})'
    return [dict(model=label, gyro_lag_ms=lag, **inv, **r) for r in solver_scores(dof, 'pitch', inv, tau, Tm)]


def job_accel(seed):
    # item 12: cart inverse PINN that also fits the accelerometer
    tables = group_pieces(2, 'cart', train_groups(2, 'all mixed'))
    inv = inverse_pinn(tables, 'cart', KEYS['cart'], START, seed, accel_data=True)
    return [dict(model='inverse PINN + accelerometer', **inv, **r) for r in solver_scores(2, 'cart', inv, TAU, 0.0)]


def job_accel_oe():
    # item 12: cart output error fitted to x alone vs to x and the accelerometer together
    wins = windows(group_pieces(2, 'cart', train_groups(2, 'all mixed')), WIN[(2, 'cart')])
    keys = KEYS['cart']
    zm = np.concatenate([w.z.values for w in wins])
    am = np.concatenate([w.a.values for w in wins])
    ok = np.isfinite(am)

    def errors(x):
        c = dict(zip(keys, x))
        out_z, out_a = [], []
        for w, zp in zip(wins, run_windows_solver(wins, accel_cart, c)):
            vp = np.gradient(zp, DT)
            out_z.append(zp)
            out_a.append(accel_cart(zp, vp, w.u.values, **c))
        return np.concatenate([np.concatenate(out_z) - zm, ((np.concatenate(out_a) - am) * 0.05)[ok]])

    r = least_squares(errors, [START[k] for k in keys], bounds=([LOW[k] for k in keys], [HIGH[k] for k in keys]))
    c = dict(zip(keys, map(float, r.x)))
    return [dict(model='output error, x + accelerometer', **c, **s) for s in solver_scores(2, 'cart', c, TAU, 0.0)]


def job_hidden(seed, variant):
    # item 9: pitch hidden; two-output network t -> (theta, x) fitted to x only with the pitch and cart equations,
    # kbar fixed at the output-error value (x alone only fixes mu * kbar). Score: how well the hidden pitch comes out.
    oe_c = output_error(2, 'cart', 'all mixed')
    pitch_t = group_pieces(2, 'pitch', train_groups(2, 'all mixed'))
    cart_t = group_pieces(2, 'cart', train_groups(2, 'all mixed'))
    W = 500 if variant == '10 s windows, 60k steps' else 250
    steps = INV_STEPS * 2 if variant == '10 s windows, 60k steps' else INV_STEPS
    rows = []
    for wp, wc in [(p.iloc[i0:i0 + W].reset_index(drop=True), c.iloc[i0:i0 + W].reset_index(drop=True))
                   for p, c in zip(pitch_t, cart_t) for i0 in range(0, len(p) - W + 1, W)][:0] or []:
        pass
    # the 3 windows where the cart moves most
    pairs = [(p.iloc[i0:i0 + W].reset_index(drop=True), c.iloc[i0:i0 + W].reset_index(drop=True))
             for p, c in zip(pitch_t, cart_t) for i0 in range(0, len(p) - W + 1, W // 2)]
    pairs.sort(key=lambda pc: -pc[1].z.std())
    fits = []
    for wp, wc in pairs[:3]:
        torch.manual_seed(seed)
        t = wc.t.values - wc.t.values[0]
        x_meas = wc.z.values - wc.z.values[0]
        if variant == '5 s windows, smoothed x':
            from scipy.signal import savgol_filter
            x_meas = savgol_filter(x_meas, 11, 3)
        tt, uu, xx = T_(t), T_(wp.u.values), T_(x_meas)
        net = TimeNet(t[-1], SCALE, outputs=2)
        keys = ['k', 'cd', 'mu', 'b', 'cbar', 'Fc', 'thb']
        st = dict(START)
        hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(st[k]) if k in POSITIVE else st[k]))) for k in keys}
        now = lambda: {k: (p.exp() if k in POSITIVE else p) for k, p in hat.items()}
        opt = torch.optim.Adam(list(net.parameters()) + list(hat.values()), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3 / 20)
        for i in range(steps):
            opt.zero_grad()
            t_phys = tt.clone().requires_grad_(True)
            out = net(t_phys)
            th, x = out[:, 0:1], out[:, 1:2]
            q, xd = derivative(th, t_phys), derivative(x, t_phys)
            qd, xdd = derivative(q, t_phys), derivative(xd, t_phys)
            c = now()
            physics = (((qd - accel_pitch(th, q, uu, c['k'], c['cd'], c['mu'], c['b'])) / SCALE)**2).mean() + \
                      (((xdd - accel_cart_torch(x, xd, th, oe_c['kbar'], c['cbar'], c['Fc'], c['thb'])) / SCALE)**2).mean()
            data = (((x - xx) / SCALE)**2).mean()
            loss = physics + W_DATA * data
            loss.backward()
            opt.step()
            sched.step()
        with torch.no_grad():
            th_net = net(tt)[:, 0].numpy()
        fits.append(dict(VAF_hidden_theta=vaf(wp.z.values, th_net), **{k: float(x.detach()) for k, x in now().items()}))
    return [dict(model=f'hidden pitch, x only ({variant})', kbar_fixed=oe_c['kbar'],
                 **{k: float(np.mean([f[k] for f in fits])) for k in fits[0]})]


def job_indirect():
    # item 11: the ANT-X controller is custom (FC_CUSTOM_CTRL = 1, its gains are not named in the parameters), so it is
    # identified from the logs: M = Kp (theta_sp - theta) - Kd q + Ki * integral(theta_sp - theta) + M0 (least squares).
    # Then the plant constants are fitted with the controller in the loop (input = pitch setpoint, output = pitch: indirect)
    # and compared with the direct output-error constants (input M).
    hover = train_groups(1, 'hover mixed')
    tabs = group_pieces(1, 'pitch', hover, 0.0, 0.0)           # M without delay: what the controller sent
    A, y = [], []
    for p in tabs:
        e = p.th_sp.values - p.z.values
        A.append(np.column_stack([e, -p.v.values, np.cumsum(e) * DT, np.ones(len(e))]))
        y.append(p.u.values)
    A, y = np.vstack(A), np.concatenate(y)
    g, *_ = np.linalg.lstsq(A, y, rcond=None)
    ctrl_vaf = vaf(y, A @ g)
    gains = dict(Kp=float(g[0]), Kd=float(g[1]), Ki=float(g[2]), M0=float(g[3]))

    def closed_loop(wins, c):
        out = []
        for w in wins:
            z, v, ie, m_prev = w.z.values[0], w.v.values[0], 0.0, w.u.values[0]
            Z = [z]
            for k in range(len(w) - 1):
                e = w.th_sp.values[k] - z
                ie += e * DT
                m = gains['Kp'] * e - gains['Kd'] * v + gains['Ki'] * ie + gains['M0']
                z, v = solver_step(z, v, m_prev, accel_pitch, c)        # one step (20 ms) delay on M
                m_prev = m
                Z.append(z)
            out.append(np.array(Z))
        return out

    wins = windows(tabs, 250)
    meas = np.concatenate([w.z.values for w in wins])
    keys = KEYS['pitch']

    def errors(x):
        return np.concatenate(closed_loop(wins, dict(zip(keys, x)))) - meas

    r = least_squares(errors, [START[k] for k in keys], bounds=([LOW[k] for k in keys], [HIGH[k] for k in keys]))
    indirect = dict(zip(keys, map(float, r.x)))
    direct = output_error(1, 'pitch', 'hover mixed')
    rows = []
    for label, c in [('indirect (controller in the loop)', indirect), ('direct output error (input M)', direct)]:
        for g_ in ['B steps', 'C chirp', 'H doublet', 'V2 steps', 'V3 long chirp', 'V4 step + chirp']:
            w = windows(group_pieces(1, 'pitch', [g_], 0.0, 0.0), 250)
            rows.append(dict(model=label, test=g_, VAF_closed_loop=vaf(np.concatenate([x.z.values for x in w]), np.concatenate(closed_loop(w, c))),
                             **c, **gains, controller_fit_VAF=ctrl_vaf))
    return rows


def job_residuals(dof, part):
    # residual analysis on the V flights (output error, all mixed): one-step-ahead residuals, their autocorrelation
    # (lags 1-20) and cross-correlation with the input; share inside the 95 % band = how close to white noise
    c = output_error(dof, part, 'all mixed')
    rows = []
    for g in [g for g in GROUPS[dof] if g.startswith('V')]:
        e, u = [], []
        for p in group_pieces(dof, part, [g]):
            z1, _ = solver_step(p.z.values[:-1], p.v.values[:-1], p.u.values[:-1], EQ[part][0], c)
            e.append(p.z.values[1:] - z1)
            u.append(p.u.values[:-1])
        e, u = np.concatenate(e), np.concatenate(u)
        e, u = e - e.mean(), u - u.mean()
        band = 1.96 / np.sqrt(len(e))
        ac = [np.sum(e[L:] * e[:-L]) / np.sum(e * e) for L in range(1, 21)]
        xc = [np.sum(e[L:] * u[:len(u) - L]) / np.sqrt(np.sum(e * e) * np.sum(u * u)) for L in range(0, 21)]
        rows.append(dict(model='output error residuals', test=g, residual_rms=float(np.sqrt(np.mean(e**2))),
                         autocorr_inside_band_pct=100 * float(np.mean(np.abs(ac) < band)),
                         crosscorr_inside_band_pct=100 * float(np.mean(np.abs(xc) < band)),
                         autocorr_lag1=float(ac[0]), band=float(band)))
    return rows


def job_net_level(dof, part, train, model, seed, level):
    # PINC (output-error constants) with the constants of another equation level (here: hover without spring)
    keys, tau, Tm = setting(part, level)
    tables = group_pieces(dof, part, train_groups(dof, train), tau, Tm)
    c = full_constants(output_error(dof, part, train, None, keys, tau, Tm), part)
    net = train_pinc(tables, EQ[part][1], c, seed=seed)
    return [dict(model=model + f' [{level}]', **c, **r) for r in scores(dof, part, lambda w: run_windows_net(w, net), tau, Tm, test_groups(dof, train))]


SPARSE_PAIRS = [300, 75, 20, 8]                 # the idea-5 numbers of one-step examples (best PINC win on the November flights)
SPARSE_SETS = {(1, 'pitch'): ['A impulse', 'C chirp', 'all mixed'], (2, 'pitch'): ['all mixed'], (2, 'cart'): ['all mixed']}


def job_sparse(dof, part, train, model, seed, n_pairs):
    # fewer data points: the networks get only n_pairs one-step examples; the equation's constants come from all the data
    tables = group_pieces(dof, part, train_groups(dof, train))
    if model == 'plain NN':
        net = train_pinc(tables, None, {}, seed=seed, w_phys=0.0, n_pairs=n_pairs)
        c = {}
    elif model == 'PINC (learns its constants)':
        net, c = train_pinc(tables, EQ[part][1], None, seed=seed, n_pairs=n_pairs, learn={k: START[k] for k in KEYS[part]})
    else:
        c = output_error(dof, part, train)
        net = train_pinc(tables, EQ[part][1], c, seed=seed, n_pairs=n_pairs)
    return [dict(model=model, n_pairs=n_pairs, **c, **r) for r in scores(dof, part, lambda w: run_windows_net(w, net), groups=test_groups(dof, train))]


# ---- one PINC for the whole 2-DOF chain (motor M -> pitch -> cart), as in idea 8 of the November flights
CHAIN_WIN = 100                                 # 2 s windows from the measured state


def chain_tables(groups):
    # 50 Hz tables with the 4 states and the felt motor command; pitch and cart pieces come from the same rows
    out = []
    names = [n for g in groups for n in (GROUPS[2][g] if g in GROUPS[2] else OLD[2][g])]
    for n in names:
        for p, c in zip(pieces(2, 'pitch', n), pieces(2, 'cart', n)):
            out.append(pd.DataFrame(dict(t=p.t, th=p.z, q=p.v, x=c.z, v=c.v, u=p.u)))
    return out


def accel_chain(S, u, P, C, lib=np):
    th, q, x, v = S[:, 0], S[:, 1], S[:, 2], S[:, 3]
    cart = accel_cart_torch if lib is torch else accel_cart
    return th, q, x, v, accel_pitch(th, q, u, **P), cart(x, v, th, **C)


class ChainNet(torch.nn.Module):
    # Network: (theta, q, x, v, u, u_before, dt) -> the 4 states after time dt
    def __init__(self, mean, std, change):
        super().__init__()
        self.mean, self.std, self.change = mean, std, change
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(7, 64), torch.nn.Tanh(),   # 7 inputs: 4 states, u, u_before, dt
            torch.nn.Linear(64, 64), torch.nn.Tanh(),  # hidden layer 2
            torch.nn.Linear(64, 64), torch.nn.Tanh(),  # hidden layer 3
            torch.nn.Linear(64, 4))                    # 4 outputs: change of each state

    def forward(self, s, u, ub, dt):
        x = torch.cat([(s - self.mean[:4]) / self.std[:4], (u - self.mean[4]) / self.std[4],
                       (ub - self.mean[5]) / self.std[5], dt / DT], dim=1)
        return s + self.change * self.layers(x)


def train_chain(tables, P, C, seed=0, epochs=EPOCHS, lr=1e-3, w_phys=1.0, n_phys=2000):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = []
    for f in tables:
        S, u = f[['th', 'q', 'x', 'v']].values, f.u.values
        rows.append(np.column_stack([S[1:-1], u[1:-1], u[:-2], S[2:]]))
    A = np.vstack(rows)
    s0, u0, ub0, s1 = [torch.tensor(a, dtype=torch.float32) for a in [A[:, :4], A[:, 4:5], A[:, 5:6], A[:, 6:10]]]
    d = torch.tensor((A[:, 6:10] - A[:, :4]).std(0) + 1e-9, dtype=torch.float32)
    low, high = A[:, :6].min(0), A[:, :6].max(0)
    pad = 0.2 * (high - low)
    net = ChainNet(torch.tensor(A[:, :6].mean(0), dtype=torch.float32), torch.tensor(A[:, :6].std(0) + 1e-6, dtype=torch.float32), d)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 20)
    for i in range(epochs):
        opt.zero_grad()
        s = net(s0, u0, ub0, torch.full_like(u0, DT))
        data = (((s - s1) / d)**2).mean()
        s = net(s0, u0, ub0, torch.zeros_like(u0))
        start = (((s - s0) / d)**2).mean()
        physics = torch.tensor(0.0)
        if w_phys > 0:
            made = torch.tensor(np.column_stack([rng.uniform(low[j] - pad[j], high[j] + pad[j], n_phys) for j in range(6)]), dtype=torch.float32)
            dt = torch.tensor(rng.uniform(0, DT, n_phys), dtype=torch.float32).view(-1, 1).requires_grad_(True)
            s = net(made[:, :4], made[:, 4:5], made[:, 5:6], dt)
            ds = torch.cat([derivative(s[:, j:j + 1], dt) for j in range(4)], dim=1)
            th, q, x, v, aq, av = accel_chain(s, made[:, 4], P, C, torch)
            target = torch.stack([q, aq, v, av], dim=1)
            physics = (((ds - target) * DT / d)**2).mean()
        loss = data + start + w_phys * physics
        loss.backward()
        opt.step()
        sched.step()
    return net


def chain_windows(tables):
    return [f.iloc[i0:i0 + CHAIN_WIN] for f in tables for i0 in range(0, len(f), CHAIN_WIN) if len(f.iloc[i0:i0 + CHAIN_WIN]) >= 50]


def play_chain(wins, step):
    # free-run every window from its measured first state; step(S, u, ub) -> next S (all windows of one length at once)
    out = [None] * len(wins)
    by_len = {}
    for i, w in enumerate(wins):
        by_len.setdefault(len(w), []).append(i)
    for n, idx in by_len.items():
        U = np.array([wins[i].u.values for i in idx])
        S = np.array([wins[i][['th', 'q', 'x', 'v']].values[0] for i in idx])
        Z = [S]
        for k in range(n - 1):
            S = step(S, U[:, k], U[:, k - 1] if k > 0 else U[:, 0])
            Z.append(S)
        Z = np.stack(Z, axis=1)
        for j, i in enumerate(idx):
            out[i] = Z[j]
    return out


def chain_scores(play, train):
    rows = []
    for g in test_groups(2, train):
        wins = chain_windows(chain_tables([g]))
        pred = np.vstack(play(wins))
        meas = np.vstack([w[['th', 'q', 'x', 'v']].values for w in wins])
        rows.append(dict(test=g, VAF_theta=vaf(meas[:, 0], pred[:, 0]), VAF=vaf(meas[:, 2], pred[:, 2])))   # VAF = cart x
    return rows


def job_chain(train, model, seed):
    P = output_error(2, 'pitch', train)
    C = output_error(2, 'cart', train)
    if model == 'solver (output-error constants)':
        def step(S, u, ub):
            th, q = solver_step(S[:, 0], S[:, 1], u, accel_pitch, P)
            x, v = solver_step(S[:, 2], S[:, 3], S[:, 0], accel_cart, C)          # the cart feels the predicted pitch
            return np.column_stack([th, q, x, v])
    else:
        net = train_chain(chain_tables(train_groups(2, train)), P, C, seed=seed, w_phys=0.0 if model == 'plain NN' else 1.0)

        def step(S, u, ub):
            with torch.no_grad():
                t = lambda a: torch.tensor(a, dtype=torch.float32).view(len(S), -1)
                return net(t(S), t(u), t(ub), torch.full((len(S), 1), DT)).numpy()
    return [dict(model='chain ' + model, **r) for r in chain_scores(lambda w: play_chain(w, step), train)]



# ---- earlier ideas re-run on the new flights (his list of 2026-12-15)
CART_VARIANTS = {'linear': ('kbar', 'cbar'), 'linear + friction': ('kbar', 'cbar', 'Fc'),
                 'linear + offset': ('kbar', 'cbar', 'thb'), 'linear + friction + offset': ('kbar', 'cbar', 'Fc', 'thb')}
for _d in [0.0, 0.01, 0.02, 0.03, 0.04]:                              # delay x lag grid (5 x 5), full equation
    for _m in [0.0, 0.005, 0.01, 0.02, 0.04]:
        LEVELS[f'grid delay {int(1000 * _d)} ms, lag {int(1000 * _m)} ms'] = (('k', 'cd', 'mu', 'b'), _d, _m)
GRID_LEVELS = [k for k in LEVELS if k.startswith('grid')]


def job_option_inverse(dof, part, train, seed, option, value):
    # inverse PINN with one option changed: mask (idea 1) or the data weight w_data
    keys, tau, Tm = setting(part, DEFAULT_LEVEL if part == 'pitch' else 'cart')
    tables = group_pieces(dof, part, train_groups(dof, train), tau, Tm)
    kw = dict(mask=True) if option == 'mask' else dict(w_data=float(value))
    inv = full_constants(inverse_pinn(tables, part, keys, START, seed, **kw), part)
    return [dict(model=f'inverse PINN ({option} {value})', **inv, **r) for r in solver_scores(dof, part, inv, tau, Tm, test_groups(dof, train))]


def job_wphys(dof, part, train, seed, w_phys):
    tables = group_pieces(dof, part, train_groups(dof, train))
    c = output_error(dof, part, train)
    net = train_pinc(tables, EQ[part][1], c, seed=seed, w_phys=w_phys)
    return [dict(model=f'PINC (output-error constants), w_phys {w_phys:g}', **r) for r in scores(dof, part, lambda w: run_windows_net(w, net), groups=test_groups(dof, train))]


def job_cart_variant(variant, seed):
    # cart equation ladder: output error (seed -1) or PINC on its constants
    keys = CART_VARIANTS[variant]
    c = full_constants(output_error(2, 'cart', 'all mixed', None, keys), 'cart')
    if seed < 0:
        return [dict(model=f'output error, cart {variant}', **c, **r) for r in solver_scores(2, 'cart', c, TAU, 0.0)]
    net = train_pinc(group_pieces(2, 'cart', train_groups(2, 'all mixed')), accel_cart_torch, c, seed=seed)
    return [dict(model=f'PINC (output-error constants), cart {variant}', **c, **r) for r in scores(2, 'cart', lambda w: run_windows_net(w, net))]


def job_joint(seed):
    # idea 6: one two-output inverse PINN t -> (theta, x) with both equations vs the separate pitch and cart inverse PINNs
    # (the separate ones are the grid_inverse jobs); scored on the whole chain (solver, 2 s windows)
    tabs = chain_tables(train_groups(2, 'all mixed'))
    cand = [f.iloc[i0:i0 + 250].reset_index(drop=True) for f in tabs for i0 in range(0, len(f) - 249, 125)]
    cand.sort(key=lambda w: -w.x.std())
    Ps, Cs = [], []
    for w in cand[:3]:
        torch.manual_seed(seed)
        t = w.t.values - w.t.values[0]
        tt, uu, th_m, x_m = T_(t), T_(w.u.values), T_(w.th.values), T_(w.x.values - w.x.values[0])
        net = TimeNet(t[-1], SCALE, outputs=2)
        keys = list(KEYS['pitch']) + list(KEYS['cart'])
        hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(START[k]) if k in POSITIVE else START[k]))) for k in keys}
        now = lambda: {k: (p.exp() if k in POSITIVE else p) for k, p in hat.items()}
        opt = torch.optim.Adam(list(net.parameters()) + list(hat.values()), lr=1e-3)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, INV_STEPS, eta_min=1e-3 / 20)
        for i in range(INV_STEPS):
            opt.zero_grad()
            t_phys = tt.clone().requires_grad_(True)
            out = net(t_phys)
            th, x = out[:, 0:1], out[:, 1:2]
            q, xd = derivative(th, t_phys), derivative(x, t_phys)
            qd, xdd = derivative(q, t_phys), derivative(xd, t_phys)
            c = now()
            physics = (((qd - accel_pitch(th, q, uu, *[c[k] for k in KEYS['pitch']])) / SCALE)**2).mean() + \
                      (((xdd - accel_cart_torch(x, xd, th, *[c[k] for k in KEYS['cart']])) / SCALE)**2).mean()
            data = (((th - th_m) / SCALE)**2).mean() + (((x - x_m) / SCALE)**2).mean()
            loss = physics + W_DATA * data
            loss.backward()
            opt.step()
            sched.step()
        c = {k: float(v.detach()) for k, v in now().items()}
        Ps.append({k: c[k] for k in KEYS['pitch']})
        Cs.append({k: c[k] for k in KEYS['cart']})
    P = {k: float(np.mean([d[k] for d in Ps])) for k in KEYS['pitch']}
    C = {k: float(np.mean([d[k] for d in Cs])) for k in KEYS['cart']}

    def step(S, u, ub):
        th, q = solver_step(S[:, 0], S[:, 1], u, accel_pitch, P)
        x, v = solver_step(S[:, 2], S[:, 3], S[:, 0], accel_cart, C)
        return np.column_stack([th, q, x, v])
    return [dict(model='two-output inverse PINN (chain solver)', **P, **C, **r) for r in chain_scores(lambda w: play_chain(w, step), 'all mixed')]


def job_separate_chain(seed):
    # the separate pitch and cart inverse PINNs (all mixed), scored on the same chain as the two-output one
    P = full_constants(inverse_pinn(group_pieces(2, 'pitch', train_groups(2, 'all mixed')), 'pitch', KEYS['pitch'], START, seed), 'pitch')
    C = full_constants(inverse_pinn(group_pieces(2, 'cart', train_groups(2, 'all mixed')), 'cart', KEYS['cart'], START, seed), 'cart')

    def step(S, u, ub):
        th, q = solver_step(S[:, 0], S[:, 1], u, accel_pitch, P)
        x, v = solver_step(S[:, 2], S[:, 3], S[:, 0], accel_cart, C)
        return np.column_stack([th, q, x, v])
    return [dict(model='separate inverse PINNs (chain solver)', **P, **C, **r) for r in chain_scores(lambda w: play_chain(w, step), 'all mixed')]


def job_noise(dof, part, seed, frac):
    # extra measurement noise on the training flights (frac x the signal's spread, new draw per seed); scored on the clean validation flights
    level = DEFAULT_LEVEL if part == 'pitch' else 'cart'
    keys, tau, Tm = setting(part, level)
    clean = group_pieces(dof, part, train_groups(dof, 'all mixed'), tau, Tm)
    rng = np.random.default_rng(1000 + seed)
    sz, sv = np.concatenate([p.z.values for p in clean]).std(), np.concatenate([p.v.values for p in clean]).std()
    tables = [p.assign(z=p.z.values + frac * sz * rng.standard_normal(len(p)), v=p.v.values + frac * sv * rng.standard_normal(len(p))) for p in clean]
    groups = test_groups(dof, 'all mixed')
    oe = full_constants(fit_oe(windows(tables, WIN[(dof, part)]), part, keys, START), part)
    inv = full_constants(inverse_pinn(tables, part, keys, START, seed), part)
    rows = [dict(model='output error', **oe, **r) for r in solver_scores(dof, part, oe, tau, Tm, groups)]
    rows += [dict(model='inverse PINN (equation)', **inv, **r) for r in solver_scores(dof, part, inv, tau, Tm, groups)]
    net = train_pinc(tables, EQ[part][1], oe, seed=seed)
    rows += [dict(model='PINC (output-error constants)', **r) for r in scores(dof, part, lambda w: run_windows_net(w, net), tau, Tm, groups)]
    net = train_pinc(tables, None, {}, seed=seed, w_phys=0.0)
    rows += [dict(model='plain NN', **r) for r in scores(dof, part, lambda w: run_windows_net(w, net), tau, Tm, groups)]
    return rows


def full_jobs():
    jobs = []
    add = lambda **j: jobs.append(j)
    # Part 1 (1-DOF): every equation level x every training input at size 1; data sizes at the default level
    cells = [(lv, tr, 1) for lv in list(LEVELS)[:6] for tr in MAIN_SETS[1]]
    cells += [(DEFAULT_LEVEL, tr, s) for tr in MAIN_SETS[1] for s in SIZES[1:]]
    cells += [(lv, tr, 1) for lv in ['5b + 30 ms motor lag', '5c + 40 ms motor lag'] for tr in ('all mixed', 'hover mixed')]   # item 8
    for lv, tr, s in cells:
        add(kind='grid_classical', dof=1, part='pitch', train=tr, setting=lv, size=s, model='classical', seed=-1, cost=2)
        for seed in SEEDS:
            add(kind='grid_inverse', dof=1, part='pitch', train=tr, setting=lv, size=s, model='inverse PINN', seed=seed, cost=9 if (lv == DEFAULT_LEVEL and s == 1) else 6)
            if lv in list(LEVELS)[:6]:
                add(kind='grid_learn', dof=1, part='pitch', train=tr, setting=lv, size=s, model='PINC learns', seed=seed, cost=4)
    # Part 2/3 on 2-DOF: inverse PINN (+ PINC on its constants) and PINC learns, every training input
    for p in ['pitch', 'cart']:
        lv = DEFAULT_LEVEL if p == 'pitch' else 'cart'
        for tr in MAIN_SETS[2]:
            add(kind='grid_classical', dof=2, part=p, train=tr, setting=lv, size=1, model='classical', seed=-1, cost=2)
            for seed in SEEDS:
                add(kind='grid_inverse', dof=2, part=p, train=tr, setting=lv, size=1, model='inverse PINN', seed=seed, cost=12 if p == 'pitch' else 16)
                add(kind='grid_learn', dof=2, part=p, train=tr, setting=lv, size=1, model='PINC learns', seed=seed, cost=6)
    # items 2-3: bad start guesses (0.1x and 10x) for inverse PINN and PINC learns; output error from 30 random starts
    for scale in [0.1, 10.0]:
        for seed in SEEDS:
            add(kind='bad_inverse', dof=1, part='pitch', train='all mixed', setting=f'start x{scale:g}', size=1, model='inverse PINN', seed=seed, cost=12)
            add(kind='bad_learn', dof=1, part='pitch', train='all mixed', setting=f'start x{scale:g}', size=1, model='PINC learns', seed=seed, cost=4)
    for dof, p in CASES:
        add(kind='oe_multistart', dof=dof, part=p, train='all mixed', setting='30 random starts', size=1, model='output error', seed=-1, cost=16 if p == 'cart' else 2)
        add(kind='oe_initial', dof=dof, part=p, train='all mixed', setting='start state estimated', size=1, model='output error', seed=-1, cost=6)
        add(kind='residuals', dof=dof, part=p, train='all mixed', setting='residuals', size=1, model='output error', seed=-1, cost=1)
    # item 7: gyro timing, then the rate term raw vs shifted
    add(kind='gyro_timing', dof=0, part='pitch', train='-', setting='-', size=1, model='check', seed=-1, cost=1)
    for dof in [1, 2]:
        for shifted in [False, True]:
            for seed in SEEDS:
                add(kind='rate', dof=dof, part='pitch', train='all mixed', setting='shifted' if shifted else 'as logged', size=1, model='inverse PINN + rate', seed=seed, cost=7)
    # item 9: hidden pitch (x only), three variants
    for variant in ['5 s windows', '5 s windows, smoothed x', '10 s windows, 60k steps']:
        for seed in SEEDS:
            add(kind='hidden', dof=2, part='chain', train='all mixed', setting=variant, size=1, model='hidden pitch', seed=seed, cost=32 if variant.startswith('10') else 6)
    # item 11: controller identified and subtracted (indirect approach)
    add(kind='indirect', dof=1, part='pitch', train='hover mixed', setting='indirect', size=1, model='indirect', seed=-1, cost=10)
    # item 12: accelerometer (cart)
    add(kind='accel_oe', dof=2, part='cart', train='all mixed', setting='x + accelerometer', size=1, model='output error', seed=-1, cost=4)
    for seed in SEEDS:
        add(kind='accel', dof=2, part='cart', train='all mixed', setting='x + accelerometer', size=1, model='inverse PINN', seed=seed, cost=14)
    # PINC on the no-spring (hover) equation, every 1-DOF training set
    for tr in MAIN_SETS[1]:
        for seed in SEEDS:
            add(kind='net_level', dof=1, part='pitch', train=tr, setting='4b no spring + 20 ms delay', size=1, model='PINC (output-error constants)', seed=seed, cost=3)
    # fewer data points (idea 5): 300, 75, 20, 8 one-step examples
    for (dof, p), sets in SPARSE_SETS.items():
        for tr in sets:
            for n in SPARSE_PAIRS:
                for m in ['PINC (output-error constants)', 'plain NN', 'PINC (learns its constants)']:
                    for seed in SEEDS:
                        add(kind='sparse', dof=dof, part=p, train=tr, setting=f'{n} pairs', size=n, model=m, seed=seed, cost=2)
    # one PINC for the whole 2-DOF chain (M -> pitch -> cart), every training set incl. new + old
    for tr in MAIN_SETS[2] + ['all mixed, new + old']:
        add(kind='chain', dof=2, part='chain', train=tr, setting='chain', size=1, model='solver (output-error constants)', seed=-1, cost=2)
        for seed in SEEDS:
            for m in ['PINC (output-error constants)', 'plain NN']:
                add(kind='chain', dof=2, part='chain', train=tr, setting='chain', size=1, model=m, seed=seed, cost=8)
    # earlier ideas re-run on the new flights
    for dof, p, tr in [(1, 'pitch', 'all mixed'), (1, 'pitch', 'C chirp'), (1, 'pitch', 'hover mixed'), (2, 'cart', 'all mixed')]:
        for seed in SEEDS:
            add(kind='option_inverse', dof=dof, part=p, train=tr, setting='mask', size=1, model='inverse PINN', seed=seed, cost=9)
    for dof, p, tr in [(1, 'pitch', 'all mixed'), (1, 'pitch', 'C chirp')]:
        for wd in [30, 300, 30000]:                                   # 3000 = the default (grid jobs)
            for seed in SEEDS:
                add(kind='option_inverse', dof=dof, part=p, train=tr, setting=f'w_data {wd}', size=1, model='inverse PINN', seed=seed, cost=9)
    for dof, p in [(1, 'pitch'), (2, 'cart')]:
        for wp in [0.1, 10.0]:                                        # 1 = the default
            for seed in SEEDS:
                add(kind='wphys', dof=dof, part=p, train='all mixed', setting=f'w_phys {wp:g}', size=1, model='PINC (output-error constants)', seed=seed, cost=4)
    for variant in CART_VARIANTS:
        for seed in [-1] + SEEDS:
            add(kind='cart_variant', dof=2, part='cart', train='all mixed', setting=variant, size=1, model='cart ladder', seed=seed, cost=1 if seed < 0 else 5)
    for lv in GRID_LEVELS:
        for tr in ['all mixed', 'hover mixed', 'A impulse']:
            add(kind='grid_classical', dof=1, part='pitch', train=tr, setting=lv, size=1, model='classical', seed=-1, cost=2)
        for seed in SEEDS:
            add(kind='grid_inverse', dof=1, part='pitch', train='all mixed', setting=lv, size=1, model='inverse PINN', seed=seed, cost=6)
    for seed in SEEDS:
        add(kind='joint', dof=2, part='chain', train='all mixed', setting='two-output', size=1, model='inverse PINN', seed=seed, cost=25)
        add(kind='separate_chain', dof=2, part='chain', train='all mixed', setting='separate', size=1, model='inverse PINN', seed=seed, cost=25)
    # new + old flights in every training set that has old flights: all models at the full equation (1-DOF level 4, cart)
    for dof, p in [(1, 'pitch'), (2, 'pitch'), (2, 'cart')]:
        lv = DEFAULT_LEVEL if p == 'pitch' else 'cart'
        for tr in NEW_OLD_SETS[dof]:
            add(kind='grid_classical', dof=dof, part=p, train=tr, setting=lv, size=1, model='classical', seed=-1, cost=3)
            for seed in SEEDS:
                add(kind='grid_inverse', dof=dof, part=p, train=tr, setting=lv, size=1, model='inverse PINN', seed=seed, cost=9 if dof == 1 else 14)
                add(kind='grid_learn', dof=dof, part=p, train=tr, setting=lv, size=1, model='PINC learns', seed=seed, cost=4 if dof == 1 else 6)
                for m in ['PINC (output-error constants)', 'plain NN']:
                    add(kind='old_new_net', dof=dof, part=p, train=tr, setting='new + old', size=1, model=m, seed=seed, cost=3)
    # extra measurement noise on the training data (0 % = the grid jobs): 5 % and 20 % of the signal spread
    for dof, p in [(1, 'pitch'), (2, 'cart')]:
        for frac in [0.05, 0.2]:
            for seed in SEEDS:
                add(kind='noise', dof=dof, part=p, train='all mixed', setting=f'noise {frac * 100:g} %', size=1, model='all four', seed=seed, cost=20)
    # item 13: old vs new vs old + new data
    for dof, p in [(1, 'pitch'), (2, 'cart')]:
        for tr in OLD_SETS[dof]:
            add(kind='grid_classical', dof=dof, part=p, train=tr, setting=DEFAULT_LEVEL if p == 'pitch' else 'cart', size=1, model='classical', seed=-1, cost=2)
            for seed in SEEDS:
                for m in ['PINC (output-error constants)', 'plain NN']:
                    add(kind='old_new_net', dof=dof, part=p, train=tr, setting='old vs new', size=1, model=m, seed=seed, cost=3)
    for j in jobs:
        j['id'] = f"full|{j['dof']}|{j['part']}|{j['kind']}|{j['train']}|{j['setting']}|{j['size']}|{j['model']}|{j['seed']}"
        j['prio'] = priority(j)
    return jobs


def priority(j):
    # 0 = the paper's main results (run first), 1 = Part 1 grid and items, 2 = re-checks of earlier ideas
    k, st = j['kind'], str(j.get('setting', ''))
    if k in ('joint', 'separate_chain', 'option_inverse', 'wphys', 'cart_variant') or st.startswith('grid'):
        return 2
    if k in ('grid_inverse', 'grid_learn', 'grid_classical') and (st in (DEFAULT_LEVEL, 'cart', '4b no spring + 20 ms delay')) and j.get('size', 1) == 1:
        return 0
    if k in ('sparse', 'chain', 'old_new_net', 'net_level'):
        return 0
    return 1


def run_full(job):
    k, dof, part, tr, st, size, seed = job['kind'], job['dof'], job['part'], job['train'], job['setting'], job['size'], job['seed']
    if k == 'grid_classical':
        return job_grid_classical(dof, part, tr, st, size)
    if k == 'grid_inverse':
        return job_grid_inverse(dof, part, tr, st, size, seed)
    if k == 'grid_learn':
        return job_grid_learn(dof, part, tr, st, size, seed)
    if k == 'bad_inverse':
        return job_grid_inverse(dof, part, tr, DEFAULT_LEVEL, 1, seed, float(st.split('x')[1]))
    if k == 'bad_learn':
        return job_grid_learn(dof, part, tr, DEFAULT_LEVEL, 1, seed, float(st.split('x')[1]))
    if k == 'oe_multistart':
        return job_oe_multistart(dof, part)
    if k == 'oe_initial':
        return job_oe_initial(dof, part)
    if k == 'residuals':
        return job_residuals(dof, part)
    if k == 'gyro_timing':
        return job_gyro_timing()
    if k == 'rate':
        return job_rate(dof, seed, st == 'shifted')
    if k == 'hidden':
        return job_hidden(seed, st)
    if k == 'indirect':
        return job_indirect()
    if k == 'accel_oe':
        return job_accel_oe()
    if k == 'accel':
        return job_accel(seed)
    if k == 'option_inverse':
        opt_, val = ('mask', 'on') if st == 'mask' else ('w_data', st.split()[1])
        return job_option_inverse(dof, part, tr, seed, opt_, val)
    if k == 'wphys':
        return job_wphys(dof, part, tr, seed, float(st.split()[1]))
    if k == 'cart_variant':
        return job_cart_variant(st, seed)
    if k == 'joint':
        return job_joint(seed)
    if k == 'separate_chain':
        return job_separate_chain(seed)
    if k == 'net_level':
        return job_net_level(dof, part, tr, job['model'], seed, st)
    if k == 'sparse':
        return job_sparse(dof, part, tr, job['model'], seed, size)
    if k == 'chain':
        return job_chain(tr, job['model'], seed)
    if k == 'noise':
        return job_noise(dof, part, seed, float(st.split()[1]) / 100)
    if k == 'old_new_net':
        return job_old_new_net(dof, part, tr, job['model'], seed)


def all_jobs(part):
    jobs = []
    for dof, p in CASES:
        for train in MAIN_SETS[dof]:
            jobs.append(dict(kind='classical', dof=dof, part=p, train=train, model='output error', seed=-1, cost=2))
        for g, names in GROUPS[dof].items():
            for n in names:
                jobs.append(dict(kind='spread', dof=dof, part=p, train=n, model='output error, one flight', seed=-1, cost=1))
        for train in MAIN_SETS[dof]:
            for seed in SEEDS:
                for model in ['PINC (output-error constants)', 'plain NN']:
                    jobs.append(dict(kind='net', dof=dof, part=p, train=train, model=model, seed=seed, cost=3))
    for j in jobs:
        j['id'] = f"{j['dof']}|{j['part']}|{j['kind']}|{j['train']}|{j['model']}|{j['seed']}"
    order = {(1, 'pitch'): 0, (2, 'pitch'): 1, (2, 'cart'): 2}
    jobs.sort(key=lambda j: (order[(j['dof'], j['part'])], j['kind'] != 'classical', j['seed']))
    if part in ('full', 'test', 'testfull'):
        jobs += full_jobs()
    if part in ('test', 'testfull'):                 # one job of every kind, seed 0 or none
        seen, keep = set(), []
        for j in jobs:
            key = (j['kind'], j.get('setting', '')[:2] if j['kind'] in ('hidden', 'rate') else '', j['dof'], j['part'])
            if key not in seen and j['seed'] in (-1, 0):
                seen.add(key)
                keep.append(j)
        jobs = keep
    return jobs


def run(job):
    try:
        return run_job(job)
    except Exception as e:                       # one failed job must not stop the others; it is not marked done
        import traceback
        return [dict(id='ERROR|' + job['id'], error=repr(e), trace=traceback.format_exc()[-800:])]


def run_job(job):
    started = time.perf_counter()
    if job['id'].startswith('full|'):
        rows = run_full(job)
    elif job['kind'] == 'classical':
        rows = job_classical(job['dof'], job['part'], job['train'])
    elif job['kind'] == 'spread':
        rows = job_spread(job['dof'], job['part'], job['train'])
    else:
        rows = job_net(job['dof'], job['part'], job['train'], job['model'], job['seed'])
    secs = time.perf_counter() - started
    base = dict(id=job['id'], dof=job['dof'], part=job['part'], train=job['train'], seed=job['seed'], secs=round(secs, 1),
                kind=job['kind'], setting=job.get('setting', ''), size=job.get('size', 1))
    return [{**base, **{a: (round(b, 6) if isinstance(b, float) else b) for a, b in r.items()}} for r in rows]


if __name__ == '__main__':
    part, task, ntasks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    jobs = all_jobs(part)
    if task < 0:
        print(len(jobs), 'jobs in part', part, '| about', sum(j['cost'] for j in jobs) // 60, 'core-hours (cost = minutes per job on 1 core)'); sys.exit()
    out_dir = 'results_test' if QUICK else 'results'
    os.makedirs(out_dir, exist_ok=True)
    done = set()
    for fn in glob.glob(f'{out_dir}/*.jsonl'):
        for line in open(fn):
            try:
                done.add(json.loads(line)['id'])
            except Exception:
                pass
    jobs.sort(key=lambda j: (j.get('prio', 0), -j['cost']))   # main results first, longest first inside each priority
    mine = [j for j in jobs[task::ntasks] if j['id'] not in done]
    print('part', part, 'task', task, ':', len(mine), 'jobs to run', flush=True)
    with Pool(int(os.environ.get('NCORES', 4))) as p, open(f'{out_dir}/{part}_task_{task:03d}_{int(time.time())}.jsonl', 'w') as f:
        for rows in p.imap(run, mine):
            for r in rows:
                f.write(json.dumps(r) + '\n')
            f.flush()
            print(rows[0]['id'], rows[0].get('secs', rows[0].get('error')), flush=True)
    print('task', task, 'done', flush=True)
