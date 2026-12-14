# Dec 2026 rig flights: train on ONE input type, test on every other type and on the validation flights V1-V7.
# Run:  python dec2026_study.py <part> <task> <ntasks>      part = core (tonight's cut) or test (tiny check)
#       part seeds20 = the same study with 20 seeds (its first 5 seeds are the core jobs, so core results are reused)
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
QUICK = len(sys.argv) > 1 and sys.argv[1] == 'test'
SEEDS = list(range(20 if len(sys.argv) > 1 and sys.argv[1] == 'seeds20' else 5))   # part core: 5 seeds; part seeds20: 20 seeds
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
WIN = {(1, 'pitch'): 50, (2, 'pitch'): 50, (2, 'cart'): 250}                         # score window in steps (pitch 1 s, cart 5 s)
HORIZONS = [5, 25, 50, 100, 250]                                                     # 0.1, 0.5, 1, 2, 5 s
CASES = [(1, 'pitch'), (2, 'pitch'), (2, 'cart')]


def felt_250(t, u, tau):
    # command felt at every 250 Hz sample: the command sent tau seconds before
    return np.interp(t - tau, t, u)


@lru_cache(maxsize=None)
def pieces(dof, part, name):
    # one flight -> list of 50 Hz tables (z, v, u), one per gap-free piece longer than 1 s
    f = pd.read_csv(f'{DATA}{dof}dof/{name}.csv')
    out = []
    for _, g in f.groupby('seg'):
        if len(g) < 250:
            continue
        t = g.t.values
        if part == 'pitch':
            z, v, u = g.theta.values, g.q.values, felt_250(t, g.M.values, TAU)
        else:
            z, v, u = g.x.values, g.v.values, g.theta.values
        n = len(g) // 5
        out.append(pd.DataFrame(dict(t=t[:5 * n:5], z=z[:5 * n:5], v=v[:5 * n:5], u=u[:5 * n].reshape(n, 5).mean(axis=1))))
    return out


def group_pieces(dof, part, groups):
    return [p for g in groups for n in GROUPS[dof][g] for p in pieces(dof, part, n)]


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


@lru_cache(maxsize=None)
def output_error(dof, part, train, flights=None):
    # constants that make the free-run equation match the training windows (flights = one flight only, for the spread table)
    tables = [p for n in flights for p in pieces(dof, part, n)] if flights else group_pieces(dof, part, TRAIN_SETS[dof][train])
    wins = windows(tables, WIN[(dof, part)])
    keys = KEYS[part]
    meas = np.concatenate([w.z.values for w in wins])

    def errors(values):
        return np.concatenate(run_windows_solver(wins, EQ[part][0], dict(zip(keys, values)))) - meas

    r = least_squares(errors, [START[k] for k in keys], bounds=([LOW[k] for k in keys], [HIGH[k] for k in keys]))
    return dict(zip(keys, map(float, r.x)))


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


def train_pinc(tables, accel, constants, seed=0, epochs=EPOCHS, lr=1e-3, w_phys=1.0, n_phys=2000):
    # w_phys = 0 -> plain NN (data only)
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    rows = []
    for p in tables:
        z, v, u = p.z.values, p.v.values, p.u.values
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
def scores(dof, part, play):
    # play(windows) -> list of free-run predictions; one row of scores per test group
    rows = []
    for g in GROUPS[dof]:
        tables = group_pieces(dof, part, [g])
        wins = windows(tables, WIN[(dof, part)])
        pred = play(wins)
        meas = np.concatenate([w.z.values for w in wins])
        row = dict(test=g, VAF=vaf(meas, np.concatenate(pred)))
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


def all_jobs(part):
    jobs = []
    for dof, p in CASES:
        for train in TRAIN_SETS[dof]:
            jobs.append(dict(kind='classical', dof=dof, part=p, train=train, model='output error', seed=-1, cost=2))
        for g, names in GROUPS[dof].items():
            for n in names:
                jobs.append(dict(kind='spread', dof=dof, part=p, train=n, model='output error, one flight', seed=-1, cost=1))
        for train in TRAIN_SETS[dof]:
            for seed in SEEDS:
                for model in ['PINC (output-error constants)', 'plain NN']:
                    jobs.append(dict(kind='net', dof=dof, part=p, train=train, model=model, seed=seed, cost=10))
    for j in jobs:
        j['id'] = f"{j['dof']}|{j['part']}|{j['kind']}|{j['train']}|{j['model']}|{j['seed']}"
    if part == 'test':
        jobs = [j for j in jobs if j['seed'] in (-1, 0) and j['train'] in ('all mixed', 'A impulse', 'D attitude doublet', 'B_steps')]
    # 1-DOF first (the headline), then 2-DOF pitch, then cart
    order = {(1, 'pitch'): 0, (2, 'pitch'): 1, (2, 'cart'): 2}
    jobs.sort(key=lambda j: (order[(j['dof'], j['part'])], j['kind'] != 'classical', j['seed']))
    return jobs


def run(job):
    started = time.perf_counter()
    if job['kind'] == 'classical':
        rows = job_classical(job['dof'], job['part'], job['train'])
    elif job['kind'] == 'spread':
        rows = job_spread(job['dof'], job['part'], job['train'])
    else:
        rows = job_net(job['dof'], job['part'], job['train'], job['model'], job['seed'])
    secs = time.perf_counter() - started
    base = dict(id=job['id'], dof=job['dof'], part=job['part'], train=job['train'], seed=job['seed'], secs=round(secs, 1))
    return [{**base, **{a: (round(b, 6) if isinstance(b, float) else b) for a, b in r.items()}} for r in rows]


if __name__ == '__main__':
    part, task, ntasks = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
    jobs = all_jobs(part)
    if task < 0:
        print(len(jobs), 'jobs in part', part); sys.exit()
    out_dir = 'results_test' if QUICK else 'results'
    os.makedirs(out_dir, exist_ok=True)
    done = set()
    for fn in glob.glob(f'{out_dir}/*.jsonl'):
        for line in open(fn):
            try:
                done.add(json.loads(line)['id'])
            except Exception:
                pass
    mine = [j for j in jobs[task::ntasks] if j['id'] not in done]
    print('part', part, 'task', task, ':', len(mine), 'jobs to run', flush=True)
    with Pool(int(os.environ.get('NCORES', 4))) as p, open(f'{out_dir}/{part}_task_{task:03d}_{int(time.time())}.jsonl', 'w') as f:
        for rows in p.imap(run, mine):
            for r in rows:
                f.write(json.dumps(r) + '\n')
            f.flush()
            print(rows[0]['id'], rows[0]['secs'], 's', flush=True)
    print('task', task, 'done', flush=True)
