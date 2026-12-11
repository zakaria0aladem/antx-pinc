# Ideas 1-6 on the ANT-X flights we already have, one change at a time, 20 seeds.
# Run:  python ideas2_hpc.py <part all, A, B or L> <task> <ntasks>
#       python ideas2_hpc.py all -1 15   -> prints how many jobs there are and the core-hours (quick check, no training)
#       python ideas2_hpc.py test 0 1    -> runs a few tiny jobs of every kind (50x shorter trainings)
# Each job writes one line per result to results/<part>_task_<N>.jsonl. Jobs already in results/ are skipped,
# so running the same sbatch again only finishes what is missing.
#
# Part A: 1 inverse PINN -> PINC pipeline, 2 error vs horizon, 3 strict ladder (pitch + cart),
#         5 gyro rate in the inverse-PINN loss, 6 two-output inverse PINN (pitch + cart together)
# Part B: 4 delay x motor-lag grid (5 x 5)
# Part L: 6b ladder of data losses x physics losses (also inside A and all)
import os, sys, json, glob, time
from functools import lru_cache
from multiprocessing import Pool
import numpy as np
import pandas as pd
import torch
from scipy.optimize import least_squares

torch.set_num_threads(1)                    # one core per training; 4 trainings run side by side per task

DATA = 'data/'
DT = 0.02                                   # one model step = 0.02 s (50 Hz)
DT250 = 0.004                               # one logged sample (250 Hz)
TAU = 0.02                                  # default motor delay
SEEDS = list(range(20))                     # 20 seeds for every network result
QUICK = len(sys.argv) > 1 and sys.argv[1] == 'test'
SHORT = 50 if QUICK else 1
INV_STEPS = 30000 // SHORT                  # inverse PINN steps (report setting)
EPOCHS = 10000 // SHORT                     # PINC / plain NN epochs
W_DATA = 3000.0                             # inverse PINN data weight (report setting; the 1D value 1 fails here)
SCALE = 0.3                                 # signal scale used by the losses (as in the report)

vaf = lambda y, y_model: max(1 - np.var(y - y_model) / np.var(y), 0) * 100

# ---------------------------------------------------------------- data
TRAIN_IMP = ['impulse_1', 'impulse_2', 'impulse_3', 'impulse_4']
TEST_IMP = 'impulse_5'
TRAIN_POS, TEST_POS = ['position_1', 'position_3'], 'position_2'
TRAIN_CART, TEST_CART = ['velocity_doublet_2', 'velocity_doublet_3', 'position_1', 'position_3'], ['velocity_doublet_4', 'position_2']
IMP250 = {n: pd.read_csv(f'{DATA}clean/1dof/{n}.csv') for n in TRAIN_IMP + [TEST_IMP]}
F2_250 = {n: pd.read_csv(f'{DATA}clean/2dof/{n}.csv') for n in sorted(set(TRAIN_POS + [TEST_POS] + TRAIN_CART + TEST_CART))}


def every_fifth(f, z_col, v_col, u_col):
    g = f.iloc[::5].reset_index(drop=True)
    return pd.DataFrame(dict(t=g.t, z=g[z_col], v=g[v_col], u=g[u_col]))


POSITION = {n: every_fifth(F2_250[n], 'x', 'v', 'x_sp') for n in TRAIN_POS + [TEST_POS]}
CART = {n: every_fifth(F2_250[n], 'x', 'v', 'theta') for n in TRAIN_CART + TEST_CART}

# ---------------------------------------------------------------- equations
def accel_ladder(z, v, u, k=0.0, cd=0.0, mu=0.0, th0=0.0):
    return -cd * v - k * (z - th0) + mu * u


def accel_cl(z, v, u, wn, xi):
    return wn**2 * (u - z) - 2 * xi * wn * v


def accel_cart(z, v, u, kbar, cbar, Fc=0.0, thb=0.0):
    return -cbar * v - kbar * (u - thb) - Fc * np.tanh(v / 0.01)


def accel_cart_torch(z, v, u, kbar, cbar, Fc=0.0, thb=0.0):
    return -cbar * v - kbar * (u - thb) - Fc * torch.tanh(v / 0.01)


def felt_250(f, tau, Tm=0.0, col='M'):
    # command felt at every 250 Hz sample: delayed by tau, then (Tm > 0) the first-order motor lag
    u = np.interp(f.t.values - tau, f.t.values, f[col].values)
    if Tm > 0:
        a = 1 - np.exp(-DT250 / Tm)
        felt = np.zeros_like(u)
        felt[0] = u[0]
        for k in range(1, len(u)):
            felt[k] = felt[k - 1] + a * (u[k] - felt[k - 1])
        u = felt
    return u


def steps_50hz(f, u250, z_col='theta', v_col='q'):
    n = len(f) // 5
    u = u250[:5 * n].reshape(n, 5).mean(axis=1)
    return pd.DataFrame(dict(t=f.t.values[:5 * n:5], z=f[z_col].values[:5 * n:5], v=f[v_col].values[:5 * n:5], u=u))


# A setting = which constants are in the pitch equation + delay tau + lag Tm (both fixed, in seconds)
FULL = ('k', 'cd', 'mu', 'th0')
LADDER = {   # item 3: remove one term from the default, or add one term to the bare push
    'default (spring, damping, offset, 20 ms delay)': (FULL, TAU, 0.0),
    'remove damping': (('k', 'mu', 'th0'), TAU, 0.0),
    'remove spring': (('cd', 'mu'), TAU, 0.0),
    'remove offset': (('k', 'cd', 'mu'), TAU, 0.0),
    'remove delay': (FULL, 0.0, 0.0),
    'push only': (('mu',), 0.0, 0.0),
    'push + damping': (('cd', 'mu'), 0.0, 0.0),
    'push + spring': (('k', 'mu', 'th0'), 0.0, 0.0),
    'push + delay': (('mu',), TAU, 0.0),
}
DEFAULT = LADDER['default (spring, damping, offset, 20 ms delay)']
GRID = {f'delay {int(1000 * d)} ms, lag {int(1000 * m)} ms': (FULL, d, m)          # item 4
        for d in [0.0, 0.01, 0.02, 0.03, 0.04] for m in [0.0, 0.005, 0.01, 0.02, 0.04]}
CART_VARIANTS = {'linear': ('kbar', 'cbar'), 'linear + friction': ('kbar', 'cbar', 'Fc'),
                 'linear + offset': ('kbar', 'cbar', 'thb'), 'linear + friction + offset': ('kbar', 'cbar', 'Fc', 'thb')}

START = dict(k=9.0, cd=0.6, mu=50.0, th0=0.0, kbar=4.0, cbar=1.0, Fc=0.1, thb=0.0)
LOW = dict(k=0.0, cd=0.0, mu=0.0, th0=-0.3, kbar=0.0, cbar=0.0, Fc=0.0, thb=-0.1)
HIGH = dict(k=200.0, cd=30.0, mu=2000.0, th0=0.3, kbar=20.0, cbar=10.0, Fc=2.0, thb=0.1)
POSITIVE = ['k', 'cd', 'mu', 'wn', 'xi', 'kbar', 'cbar', 'Fc']      # trained as log in the PINNs


@lru_cache(maxsize=None)
def impulse_steps(setting):
    keys, tau, Tm = setting
    return {n: steps_50hz(f, felt_250(f, tau, Tm)) for n, f in IMP250.items()}


def wn_xi(c):
    out = {}
    if c.get('k', 0) > 0:
        out['wn'] = float(np.sqrt(c['k']))
        out['xi'] = float(c.get('cd', 0.0) / (2 * np.sqrt(c['k'])))
    return out


# ---------------------------------------------------------------- solver + classical fits
def solver_step(z, v, u, accel, constants):
    h = DT / 4
    for _ in range(4):
        a1 = accel(z, v, u, **constants)
        a2 = accel(z + h / 2 * v, v + h / 2 * a1, u, **constants)
        a3 = accel(z + h / 2 * (v + h / 2 * a1), v + h / 2 * a2, u, **constants)
        a4 = accel(z + h * (v + h / 2 * a2), v + h * a3, u, **constants)
        z, v = z + h * (v + h / 6 * (a1 + a2 + a3)), v + h / 6 * (a1 + 2 * a2 + 2 * a3 + a4)
    return z, v


def run_open(u_list, z0, v0, accel, constants):
    z, v = z0, v0
    z_list, v_list = [z], [v]
    for k in range(len(u_list) - 1):
        z, v = solver_step(z, v, u_list[k], accel, constants)
        z_list.append(z)
        v_list.append(v)
    return np.array(z_list), np.array(v_list)


@lru_cache(maxsize=None)
def output_error(setting):
    keys = setting[0]
    flights = impulse_steps(setting)

    def errors(values):
        c = dict(zip(keys, values))
        return np.concatenate([run_open(flights[n].u.values, flights[n].z[0], flights[n].v[0], accel_ladder, c)[0] - flights[n].z.values for n in TRAIN_IMP])

    r = least_squares(errors, [START[k] for k in keys], bounds=([LOW[k] for k in keys], [HIGH[k] for k in keys]))
    return dict(zip(keys, map(float, r.x)))


def equation_error(setting):
    keys, tau, Tm = setting
    A, b = [], []
    for n in TRAIN_IMP:
        f = IMP250[n]
        felt = felt_250(f, tau, Tm)
        t, th, q = f.t.values, f.theta.values, f.q.values
        a = (q[2:] - q[:-2]) / (t[2:] - t[:-2])
        cols = {'k': -th[1:-1], 'cd': -q[1:-1], 'mu': felt[1:-1], 'th0': np.ones(len(a))}
        A.append(np.column_stack([cols[k] for k in keys]))
        b.append(a)
    x, *_ = np.linalg.lstsq(np.vstack(A), np.concatenate(b), rcond=None)
    c = dict(zip(keys, map(float, x)))
    if 'th0' in c:
        c['th0'] = c['th0'] / c['k'] if c.get('k', 0) != 0 else 0.0
    return c


def test_constants(setting, c):
    f = impulse_steps(setting)[TEST_IMP]
    return vaf(f.z.values, run_open(f.u.values, f.z[0], f.v[0], accel_ladder, c)[0])


@lru_cache(maxsize=None)
def output_error_cl():
    def errors(values):
        c = dict(wn=values[0], xi=values[1])
        return np.concatenate([run_open(POSITION[n].u.values, POSITION[n].z[0], POSITION[n].v[0], accel_cl, c)[0] - POSITION[n].z.values for n in TRAIN_POS])
    r = least_squares(errors, [2.3, 1.1], bounds=([0.1, 0], [60, 3]))
    return dict(wn=float(r.x[0]), xi=float(r.x[1]))


def test_cl(c):
    f = POSITION[TEST_POS]
    return vaf(f.z.values, run_open(f.u.values, f.z[0], f.v[0], accel_cl, c)[0])


@lru_cache(maxsize=None)
def output_error_cart(keys):
    def errors(values):
        c = dict(zip(keys, values))
        return np.concatenate([run_open(CART[n].u.values, CART[n].z[0], CART[n].v[0], accel_cart, c)[1] - CART[n].v.values for n in TRAIN_CART])
    r = least_squares(errors, [START[k] for k in keys], bounds=([LOW[k] for k in keys], [HIGH[k] for k in keys]))
    return dict(zip(keys, map(float, r.x)))


# ---------------------------------------------------------------- 2-DOF chain (item 6 scoring)
WIN = 100                                   # 2 s windows


def chain_table(name):
    f = F2_250[name]
    n = len(f) // 5
    u = felt_250(f, TAU)[:5 * n].reshape(n, 5).mean(axis=1)
    g = f.iloc[:5 * n:5].reset_index(drop=True)
    return pd.DataFrame(dict(t=g.t, th=g.theta, q=g.q, x=g.x, v=g.v, u=u))


CHAIN = {n: chain_table(n) for n in TRAIN_CART + TEST_CART}


def windows(f):
    return range(0, len(f) - WIN, WIN)


def chain_solver(f, i0, P, C):
    s = f.loc[i0, ['th', 'q', 'x', 'v']].values.astype(float)
    out = [s.copy()]
    for k in range(i0, i0 + WIN - 1):
        th, q = solver_step(s[0], s[1], f.u[k], accel_ladder, P)
        x, v = solver_step(s[2], s[3], s[0], accel_cart, C)
        s = np.array([th, q, x, v])
        out.append(s.copy())
    return np.array(out)


def chain_vaf(P, C):
    out = {}
    for n in TEST_CART:
        f = CHAIN[n]
        pred = np.vstack([chain_solver(f, i0, P, C) for i0 in windows(f)])
        meas = np.vstack([f[['th', 'q', 'x', 'v']].values[i0:i0 + WIN] for i0 in windows(f)])
        out[f'VAF_theta_{n}'] = vaf(meas[:, 0], pred[:, 0])
        out[f'VAF_x_{n}'] = vaf(meas[:, 2], pred[:, 2])
    return out


@lru_cache(maxsize=None)
def output_error_chain_pitch():
    keys = FULL
    def errors(values):
        P = dict(zip(keys, values))
        out = []
        for n in TRAIN_CART:
            f = CHAIN[n]
            for i0 in windows(f):
                th = run_open(f.u.values[i0:i0 + WIN], f.th[i0], f.q[i0], accel_ladder, P)[0]
                out.append(th - f.th.values[i0:i0 + WIN])
        return np.concatenate(out)
    r = least_squares(errors, [16.0, 0.5, 150.0, 0.0], bounds=([0, 0, 0, -0.3], [200, 30, 2000, 0.3]))
    return dict(zip(keys, map(float, r.x)))


def busiest_segment(name, seconds=5.0):
    # the 5 s piece of a 2-DOF flight where the cart moves most (item 6 trains on these)
    f = CHAIN[name]
    n = int(seconds / DT)
    best = max(range(0, len(f) - n, n // 2), key=lambda i: f.x.values[i:i + n].std())
    return f.iloc[best:best + n].reset_index(drop=True)


# ---------------------------------------------------------------- networks
def derivative(y, x):
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


class PitchNet3(torch.nn.Module):
    # Network: time t -> z(t), 3 hidden layers of 32 (the report's inverse PINN)
    def __init__(self, T, scale, outputs=1):
        super().__init__()
        self.T, self.scale = T, scale
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(1, 32), torch.nn.Tanh(),          # hidden layer 1
            torch.nn.Linear(32, 32), torch.nn.Tanh(),         # hidden layer 2
            torch.nn.Linear(32, 32), torch.nn.Tanh(),         # hidden layer 3
            torch.nn.Linear(32, outputs))                     # z (or theta and x for item 6)

    def forward(self, t):
        return self.scale * self.layers(2 * t / self.T - 1)


def T_(a):
    return torch.tensor(np.asarray(a, dtype=float), dtype=torch.float32).view(-1, 1)


def train_inverse_pinn(t, y, u, accel, start, steps=INV_STEPS, w_data=W_DATA, seed=0, rate=None, rate_scale=1.0):
    # report inverse PINN; item 5 option: rate = measured rate, compared with the network's slope
    torch.manual_seed(seed)
    t = t - t[0]
    tt, yy, uu = T_(t), T_(y), T_(u)
    rr = T_(rate) if rate is not None else None
    net = PitchNet3(t[-1], SCALE)
    hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(x) if k in POSITIVE else x))) for k, x in start.items()}
    now = lambda: {k: (p.exp() if k in POSITIVE else p) for k, p in hat.items()}
    opt = torch.optim.Adam(list(net.parameters()) + list(hat.values()), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3 / 20)
    for i in range(steps):
        opt.zero_grad()
        t_phys = tt.clone().requires_grad_(True)
        z = net(t_phys)
        zd = derivative(z, t_phys)
        zdd = derivative(zd, t_phys)
        physics = (((zdd - accel(z, zd, uu, **now())) / SCALE)**2).mean()
        data = (((z - yy) / SCALE)**2).mean()
        if rr is not None:
            data = data + (((zd - rr) / rate_scale)**2).mean()
        loss = physics + w_data * data
        loss.backward()
        opt.step()
        sched.step()
    return {k: float(x.detach()) for k, x in now().items()}


def train_inverse_joint(seg, seed=0, steps=INV_STEPS, w_data=W_DATA):
    # item 6: one network t -> (theta, x); pitch equation driven by M, cart equation driven by the NETWORK's theta
    torch.manual_seed(seed)
    t = seg.t.values - seg.t.values[0]
    tt, th_m, x_m, uu = T_(t), T_(seg.th.values), T_(seg.x.values - seg.x.values[0]), T_(seg.u.values)
    net = PitchNet3(t[-1], SCALE, outputs=2)
    keys = list(FULL) + ['kbar', 'cbar', 'Fc', 'thb']
    start = dict(START, mu=150.0)
    hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(start[k]) if k in POSITIVE else start[k]))) for k in keys}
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
        P = {k: c[k] for k in FULL}
        C = {k: c[k] for k in ['kbar', 'cbar', 'Fc', 'thb']}
        physics = (((qd - accel_ladder(th, q, uu, **P)) / SCALE)**2).mean() + (((xdd - accel_cart_torch(x, xd, th, **C)) / SCALE)**2).mean()
        data = (((th - th_m) / SCALE)**2).mean() + (((x - x_m) / SCALE)**2).mean()
        loss = physics + w_data * data
        loss.backward()
        opt.step()
        sched.step()
    c = {k: float(x.detach()) for k, x in now().items()}
    return {k: c[k] for k in FULL}, {k: c[k] for k in ['kbar', 'cbar', 'Fc', 'thb']}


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


def train_pinc(flights, names, accel, constants, seed=0, epochs=EPOCHS, lr=1e-3, w_phys=1.0, n_phys=2000):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = []
    for n in names:
        z, v, u = flights[n].z.values, flights[n].v.values, flights[n].u.values
        rows.append(np.column_stack([z[1:-1], v[1:-1], u[1:-1], u[:-2], z[2:], v[2:]]))
    A = np.vstack(rows)
    z0, v0, u0, ub0, z1, v1 = [torch.tensor(A[:, i], dtype=torch.float32).view(-1, 1) for i in range(6)]
    d = (A[:, 4:6] - A[:, :2]).std(0) + 1e-9
    low, high = A[:, :4].min(0), A[:, :4].max(0)
    pad = 0.2 * (high - low)
    net = StepNet(mean=A[:, :4].mean(0), std=A[:, :4].std(0) + 1e-6, change=d)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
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
            physics = (((dz - v) * DT / d[0])**2).mean() + (((dv - accel(z, v, made_up[2], **constants)) * DT / d[1])**2).mean()
        loss = data + start + w_phys * physics
        loss.backward()
        opt.step()
        sched.step()
    return net


def run_pinc(net, u_list, z0, v0):
    z, v = z0, v0
    z_list, v_list = [z], [v]
    with torch.no_grad():
        for k in range(len(u_list) - 1):
            ub = u_list[k - 1] if k > 0 else u_list[0]
            one = lambda a: torch.tensor([[float(a)]])
            z, v = net(one(z), one(v), one(u_list[k]), one(ub), one(DT))
            z, v = z.item(), v.item()
            z_list.append(z)
            v_list.append(v)
    return np.array(z_list), np.array(v_list)


# ---------------------------------------------------------------- item 2: error vs horizon
HORIZONS = [5, 10, 25, 50, 100, 200, 250]                     # steps = 0.1, 0.2, 0.5, 1, 2, 4, 5 s (test flight is 6 s long)


def horizon_errors(play, f):
    # start from the measured state every 0.1 s, run alone; RMSE (deg) of the angle exactly H steps later
    errs = {h: [] for h in HORIZONS}
    for i0 in range(0, len(f) - 1, 5):
        n = min(max(HORIZONS), len(f) - 1 - i0)
        z = play(f.u.values[i0:i0 + n + 1], f.z[i0], f.v[i0])
        for h in HORIZONS:
            if h <= n:
                errs[h].append(z[h] - f.z.values[i0 + h])
    return {f'rmse_deg_{h * DT:g}s': float(np.degrees(np.sqrt(np.mean(np.square(e))))) for h, e in errs.items()}


# ---------------------------------------------------------------- the jobs
def setting_name(setting):
    for d in (LADDER, GRID):
        for name, s in d.items():
            if s == setting:
                return name


def job_classical(setting):
    rows = []
    for method, c in [('output error', output_error(setting)), ('equation error', equation_error(setting))]:
        rows.append(dict(method=method, VAF=test_constants(setting, c), **c, **wn_xi(c)))
    if setting == DEFAULT:
        f = impulse_steps(setting)[TEST_IMP]
        c = output_error(setting)
        rows[0].update(horizon_errors(lambda u, z0, v0: run_open(u, z0, v0, accel_ladder, c)[0], f))
    return rows


def job_pitch(setting, seed):
    # 4 inverse PINNs (one per train flight, averaged) + PINC with the output-error constants
    keys, tau, Tm = setting
    fits = [train_inverse_pinn(IMP250[n].t.values, IMP250[n].theta.values, felt_250(IMP250[n], tau, Tm), accel_ladder,
                               {k: START[k] for k in keys}, seed=seed) for n in TRAIN_IMP]
    inv = {k: float(np.mean([f[k] for f in fits])) for k in keys}
    flights = impulse_steps(setting)
    f = flights[TEST_IMP]
    net = train_pinc(flights, TRAIN_IMP, accel_ladder, output_error(setting), seed=seed)
    rows = [dict(method='inverse PINN', VAF=test_constants(setting, inv), **inv, **wn_xi(inv)),
            dict(method='PINC, output-error constants', VAF=vaf(f.z.values, run_pinc(net, f.u.values, f.z[0], f.v[0])[0]))]
    if setting == DEFAULT:                         # items 1 and 2: the pipeline and the horizon curves
        net_inv = train_pinc(flights, TRAIN_IMP, accel_ladder, inv, seed=seed)
        rows.append(dict(method='PINC, inverse-PINN constants', VAF=vaf(f.z.values, run_pinc(net_inv, f.u.values, f.z[0], f.v[0])[0])))
        rows[0].update(horizon_errors(lambda u, z0, v0: run_open(u, z0, v0, accel_ladder, inv)[0], f))
        rows[1].update(horizon_errors(lambda u, z0, v0: run_pinc(net, u, z0, v0)[0], f))
        rows[2].update(horizon_errors(lambda u, z0, v0: run_pinc(net_inv, u, z0, v0)[0], f))
    return rows


def job_plain_nn(seed):
    flights = impulse_steps(DEFAULT)
    f = flights[TEST_IMP]
    net = train_pinc(flights, TRAIN_IMP, accel_ladder, {}, seed=seed, w_phys=0.0)
    row = dict(method='plain NN', VAF=vaf(f.z.values, run_pinc(net, f.u.values, f.z[0], f.v[0])[0]))
    row.update(horizon_errors(lambda u, z0, v0: run_pinc(net, u, z0, v0)[0], f))
    return [row]


def cart_scores(z, v, f, n):
    return {f'VAF_x_{n}': vaf(f.z.values, z), f'VAF_v_{n}': vaf(f.v.values, v)}


def job_cart_classical(variant):
    c = output_error_cart(CART_VARIANTS[variant])
    row = dict(method='output error', **c)
    for n in TEST_CART:
        f = CART[n]
        row.update(cart_scores(*run_open(f.u.values, f.z[0], f.v[0], accel_cart, c), f, n))
    return [row]


def job_cart_net(variant, seed):
    # variant None = plain NN on the cart
    c = output_error_cart(CART_VARIANTS[variant]) if variant else {}
    net = train_pinc(CART, TRAIN_CART, accel_cart_torch, c, seed=seed, w_phys=1.0 if variant else 0.0)
    row = dict(method='PINC' if variant else 'plain NN')
    for n in TEST_CART:
        f = CART[n]
        row.update(cart_scores(*run_pinc(net, f.u.values, f.z[0], f.v[0]), f, n))
    return [row]


def job_rate(case, seed):
    # item 5: add the measured rate to the inverse PINN's data loss (rate scale = SCALE x typical frequency)
    rows = []
    if case == 'motors off':
        keys, tau, Tm = DEFAULT
        fits = [train_inverse_pinn(IMP250[n].t.values, IMP250[n].theta.values, felt_250(IMP250[n], tau, Tm), accel_ladder,
                                   {k: START[k] for k in keys}, seed=seed, rate=IMP250[n].q.values, rate_scale=SCALE * 4.0) for n in TRAIN_IMP]
        inv = {k: float(np.mean([f[k] for f in fits])) for k in keys}
        rows.append(dict(method='inverse PINN + measured rate', VAF=test_constants(DEFAULT, inv), **inv, **wn_xi(inv)))
    else:
        for label, use_rate in [('inverse PINN', False), ('inverse PINN + measured rate', True)]:
            fits = [train_inverse_pinn(POSITION[n].t.values, POSITION[n].z.values, POSITION[n].u.values, accel_cl, dict(wn=1.0, xi=0.5),
                                       seed=seed, rate=POSITION[n].v.values if use_rate else None, rate_scale=SCALE * 2.0) for n in TRAIN_POS]
            c = {k: float(np.mean([f[k] for f in fits])) for k in ['wn', 'xi']}
            rows.append(dict(method=label, VAF=test_cl(c), **c))
    return rows


def job_joint(seed):
    # item 6: separate inverse PINNs (pitch alone, cart alone) vs one two-output PINN, on the busiest 5 s of each train flight
    segs = [busiest_segment(n) for n in TRAIN_CART]
    sep_P, sep_C, joint_P, joint_C = [], [], [], []
    for s in segs:
        t = s.t.values
        sep_P.append(train_inverse_pinn(t, s.th.values, s.u.values, accel_ladder, {k: (150.0 if k == 'mu' else START[k]) for k in FULL}, seed=seed))
        sep_C.append(train_inverse_pinn(t, s.x.values - s.x.values[0], s.th.values, accel_cart_torch,
                                        {k: START[k] for k in ['kbar', 'cbar', 'Fc', 'thb']}, seed=seed))
        P, C = train_inverse_joint(s, seed=seed)
        joint_P.append(P)
        joint_C.append(C)
    mean = lambda L: {k: float(np.mean([d[k] for d in L])) for k in L[0]}
    rows = []
    for label, P, C in [('separate inverse PINNs', mean(sep_P), mean(sep_C)), ('two-output inverse PINN', mean(joint_P), mean(joint_C))]:
        rows.append(dict(method=label, **P, **wn_xi(P), **C, **chain_vaf(P, C)))
    return rows


# item 6b: ladder of data losses x physics losses, one piece added per rung (one network t -> (theta, x) every time)
# data: theta, q (gyro), x, v (cart speed); physics: P = pitch equation (driven by M), C = cart equation
# C is driven by the network's theta, except rung 2 where the measured theta drives it (cart alone)
RUNGS = {
    '1 data theta + P': (('th',), ('P',), False),
    '2 data x + C (measured theta drives C)': (('x',), ('C',), True),
    '3 data x + P + C (theta hidden, kbar fixed)': (('x',), ('P', 'C'), False),
    '4 data theta + P + C (x hidden)': (('th',), ('P', 'C'), False),
    '5 data theta + x + P + C': (('th', 'x'), ('P', 'C'), False),
    '6 rung 5 + gyro q': (('th', 'x', 'q'), ('P', 'C'), False),
    '7 rung 6 + cart speed v': (('th', 'x', 'q', 'v'), ('P', 'C'), False),
}
DATA_SCALE = dict(th=SCALE, x=SCALE, q=SCALE * 4.0, v=SCALE * 2.0)     # each data term divided by its own scale
CART_KEYS = ['kbar', 'cbar', 'Fc', 'thb']


def train_inverse_rung(seg, rung, seed=0, steps=INV_STEPS, w_data=W_DATA):
    data_terms, phys_terms, measured_theta = RUNGS[rung]
    torch.manual_seed(seed)
    t = seg.t.values - seg.t.values[0]
    tt, uu = T_(t), T_(seg.u.values)
    meas = dict(th=T_(seg.th.values), q=T_(seg.q.values), x=T_(seg.x.values - seg.x.values[0]), v=T_(seg.v.values))
    net = PitchNet3(t[-1], SCALE, outputs=2)
    keys = (list(FULL) if 'P' in phys_terms else []) + (CART_KEYS if 'C' in phys_terms else [])
    fixed = {}
    if rung.startswith('3'):                          # x alone only fixes mu * kbar, so kbar is held at the output-error value
        keys.remove('kbar')
        fixed['kbar'] = output_error_cart(CART_VARIANTS['linear + friction + offset'])['kbar']
    start = dict(START, mu=150.0)
    hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(start[k]) if k in POSITIVE else start[k]))) for k in keys}
    now = lambda: {**fixed, **{k: (p.exp() if k in POSITIVE else p) for k, p in hat.items()}}
    opt = torch.optim.Adam(list(net.parameters()) + list(hat.values()), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3 / 20)
    for i in range(steps):
        opt.zero_grad()
        t_phys = tt.clone().requires_grad_(True)
        out = net(t_phys)
        th, x = out[:, 0:1], out[:, 1:2]
        q, xd = derivative(th, t_phys), derivative(x, t_phys)
        qd, xdd = derivative(q, t_phys), derivative(xd, t_phys)
        net_sig = dict(th=th, q=q, x=x, v=xd)
        c = now()
        physics = torch.tensor(0.0)
        if 'P' in phys_terms:
            physics = physics + (((qd - accel_ladder(th, q, uu, **{k: c[k] for k in FULL})) / SCALE)**2).mean()
        if 'C' in phys_terms:
            drive = meas['th'] if measured_theta else th
            physics = physics + (((xdd - accel_cart_torch(x, xd, drive, **{k: c[k] for k in CART_KEYS})) / SCALE)**2).mean()
        data = torch.tensor(0.0)
        for s_ in data_terms:
            data = data + (((net_sig[s_] - meas[s_]) / DATA_SCALE[s_])**2).mean()
        loss = physics + w_data * data
        loss.backward()
        opt.step()
        sched.step()
    with torch.no_grad():
        out = net(tt)
    hidden = {}
    if 'th' not in data_terms and 'P' in phys_terms:
        hidden['VAF_hidden_theta'] = vaf(seg.th.values, out[:, 0].numpy())
    if 'x' not in data_terms and 'C' in phys_terms and not measured_theta:
        hidden['VAF_hidden_x'] = vaf(seg.x.values, out[:, 1].numpy())
    return {k: float(x.detach()) if torch.is_tensor(x) else float(x) for k, x in now().items()}, hidden


def job_rung(rung, seed):
    # 4 busiest 5 s segments, constants averaged; missing equation filled with its output-error constants for the chain score
    fits = [train_inverse_rung(busiest_segment(n), rung, seed=seed) for n in TRAIN_CART]
    c = {k: float(np.mean([f[0][k] for f in fits])) for k in fits[0][0]}
    hidden = {k: float(np.mean([f[1][k] for f in fits])) for k in fits[0][1]}
    P = {k: c[k] for k in FULL} if 'k' in c else output_error_chain_pitch()
    C = {k: c[k] for k in CART_KEYS} if 'cbar' in c else output_error_cart(CART_VARIANTS['linear + friction + offset'])
    filled = ' (pitch from output error)' if 'k' not in c else (' (cart from output error)' if 'cbar' not in c else '')
    return [dict(method='inverse PINN rung' + filled, **c, **wn_xi(c), **hidden, **chain_vaf(P, C))]


def job_chain_reference():
    P, C = output_error_chain_pitch(), output_error_cart(CART_VARIANTS['linear + friction + offset'])
    return [dict(method='output error (2 s windows pitch, whole-flight cart)', **P, **wn_xi(P), **C, **chain_vaf(P, C))]


def all_jobs(part):
    jobs = []
    if part in ('all', 'A', 'test'):
        for name, s in LADDER.items():
            jobs.append(dict(item='3 ladder', kind='classical', setting=name, seed=-1, cost=1))
            for seed in SEEDS:
                jobs.append(dict(item='3 ladder', kind='pitch', setting=name, seed=seed, cost=16 + (3 if s == DEFAULT else 0)))
        for seed in SEEDS:
            jobs.append(dict(item='1-2 pipeline', kind='plain_nn', setting='default (spring, damping, offset, 20 ms delay)', seed=seed, cost=2))
        for v in CART_VARIANTS:
            jobs.append(dict(item='3 cart ladder', kind='cart_classical', setting=v, seed=-1, cost=1))
            for seed in SEEDS:
                jobs.append(dict(item='3 cart ladder', kind='cart_net', setting=v, seed=seed, cost=5))
        for seed in SEEDS:
            jobs.append(dict(item='3 cart ladder', kind='cart_net', setting='plain NN', seed=seed, cost=5))
            jobs.append(dict(item='5 rate', kind='rate', setting='motors off', seed=seed, cost=16))
            jobs.append(dict(item='5 rate', kind='rate', setting='CL position', seed=seed, cost=16))
            jobs.append(dict(item='6 joint', kind='joint', setting='2-DOF', seed=seed, cost=16))
        jobs.append(dict(item='6 joint', kind='chain_reference', setting='2-DOF', seed=-1, cost=1))
    if part in ('all', 'A', 'L', 'test'):
        for rung in RUNGS:
            for seed in SEEDS:
                jobs.append(dict(item='6b loss ladder', kind='rung', setting=rung, seed=seed, cost=8))
    if part in ('all', 'B', 'test'):
        for name, s in GRID.items():
            jobs.append(dict(item='4 delay x lag', kind='classical', setting=name, seed=-1, cost=1))
            for seed in SEEDS:
                jobs.append(dict(item='4 delay x lag', kind='pitch', setting=name, seed=seed, cost=16))
    for j in jobs:
        j['id'] = f"{j['item']}|{j['kind']}|{j['setting']}|{j['seed']}"
    if part == 'test':                                          # one job of every kind, seed 0
        seen, keep = set(), []
        for j in jobs:
            key = (j['item'], j['kind'], j['setting'] == 'default (spring, damping, offset, 20 ms delay)', j['setting'] if j['kind'] == 'rung' else '')
            if key not in seen and j['seed'] in (-1, 0):
                seen.add(key)
                keep.append(j)
        jobs = keep
    return jobs


def run(job):
    started = time.perf_counter()
    k, name, seed = job['kind'], job['setting'], job['seed']
    setting = LADDER.get(name) or GRID.get(name)
    if k == 'classical':
        rows = job_classical(setting)
    elif k == 'pitch':
        rows = job_pitch(setting, seed)
    elif k == 'plain_nn':
        rows = job_plain_nn(seed)
    elif k == 'cart_classical':
        rows = job_cart_classical(name)
    elif k == 'cart_net':
        rows = job_cart_net(None if name == 'plain NN' else name, seed)
    elif k == 'rate':
        rows = job_rate(name, seed)
    elif k == 'joint':
        rows = job_joint(seed)
    elif k == 'rung':
        rows = job_rung(name, seed)
    else:
        rows = job_chain_reference()
    secs = time.perf_counter() - started
    out = []
    for r in rows:
        base = dict(id=job['id'], item=job['item'], setting=name, seed=seed, secs=round(secs, 1))
        if setting is not None:
            base.update(keys=' '.join(setting[0]), delay_ms=1000 * setting[1], lag_ms=1000 * setting[2])
        out.append({**base, **{a: (round(b, 6) if isinstance(b, float) else b) for a, b in r.items()}})
    return out


if __name__ == '__main__':
    part, task, ntasks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    jobs = all_jobs(part)
    if task < 0:
        print(len(jobs), 'jobs in part', part, '| about', sum(j['cost'] for j in jobs) // 60, 'core-hours (cost = minutes per job, timed on 1 core)'); sys.exit()
    os.makedirs('results', exist_ok=True)
    done = set()
    for fn in glob.glob('results/*.jsonl'):
        for line in open(fn):
            try:
                done.add(json.loads(line)['id'])
            except Exception:
                pass
    jobs.sort(key=lambda j: -j['cost'])
    mine = [j for j in jobs[task::ntasks] if j['id'] not in done]
    print('part', part, 'task', task, ':', len(mine), 'jobs to run', flush=True)
    # warm the shared output-error fits once, before the workers start (the workers inherit them)
    output_error(DEFAULT)
    with Pool(int(os.environ.get('SLURM_CPUS_PER_TASK', 4))) as p, open(f'results/{part}_task_{task:03d}_{int(time.time())}.jsonl', 'w') as f:
        for rows in p.imap_unordered(run, mine):
            for r in rows:
                f.write(json.dumps(r) + '\n')
            f.flush()
            print(rows[0]['id'], rows[0]['secs'], 's', flush=True)
    print('task', task, 'done', flush=True)
