# report_plots.py
# Makes every plot of the final report from the flight files, with the same code as final_code.ipynb.
# Put this file next to final_code.ipynb (folder final_code/) and run:   python report_plots.py
# Needs: numpy, pandas, scipy, torch, matplotlib.  Takes about 1 hour on a 4-core CPU (training the networks).
# Output: the figures in report_figures/, and the numbers in final_vaf.csv, final_hover_vaf.csv,
#         final_cart_vaf.csv and report_bar_values.csv.


# ======================================================================
# Batch 1: Setup
# ======================================================================
import os                                      # to make the output folder
import time                                    # to measure how long training takes
import numpy as np                             # arrays and maths
import pandas as pd                            # tables (the flight files are csv)
import torch                                   # neural networks + automatic derivatives (autograd)
import matplotlib.pyplot as plt                # plots
import scipy.io                                # reads the ANT-X .mat log
from scipy.integrate import solve_ivp          # ODE solver: the "equation" simulator
from scipy.optimize import least_squares       # finds the constants in the simulation fit
from scipy.signal import savgol_filter         # smoothed slope (for the acceleration score)

torch.set_num_threads(4)                       # use up to 4 CPU cores

DATA = '../data/'         # folder with the flight files
OUT = 'report_figures/'   # the report figures are saved here
os.makedirs(OUT, exist_ok=True)
DT = 0.02                 # one step = 0.02 s (50 Hz)
TAU = 0.02                # motor delay of the rig = exactly one step
SEEDS = [0, 1, 2, 3, 4]   # every network is trained 5 times, from 5 random starts
EPOCHS = 10000            # training steps for each PINC / feed-forward NN with delay

# VAF score in %: 100 = perfect, 0 = no better than a flat line
vaf = lambda y, y_model: max(1 - np.var(y - y_model) / np.var(y), 0) * 100

# acceleration from a speed signal: the slope, smoothed over 0.5 s (25 samples)
acc = lambda v: savgol_filter(v, 25, 2, deriv=1, delta=DT)


# ======================================================================
# Batch 2: The flight data
# ======================================================================
def load_clean(kind, name, z_col, v_col, u_col):
    # read one cleaned flight (250 Hz) and keep every 5th row, so one row = one step of DT
    f = pd.read_csv(f'{DATA}clean/{kind}/{name}.csv')
    f = f.iloc[::5].reset_index(drop=True)
    return pd.DataFrame(dict(t=f.t, z=f[z_col], v=f[v_col], u=f[u_col]))


# motors off: pitch theta [rad], pitch rate q [rad/s], motor command M
IMPULSE = {}
for i in range(1, 6):
    name = f'impulse_{i}'
    IMPULSE[name] = load_clean('1dof', name, 'theta', 'q', 'M')

# closed-loop position: cart x [m], speed v [m/s], position setpoint x_sp [m]
POSITION = {}
for name in ['position_1', 'position_2', 'position_3']:
    POSITION[name] = load_clean('2dof', name, 'x', 'v', 'x_sp')

# cart driven by pitch: cart x [m], speed v [m/s], measured pitch theta [rad]
CART = {}
for name in ['velocity_doublet_2', 'velocity_doublet_3', 'velocity_doublet_4', 'position_1', 'position_2', 'position_3']:
    CART[name] = load_clean('2dof', name, 'x', 'v', 'theta')

for group in [IMPULSE, POSITION, CART]:
    print({name: len(f) for name, f in group.items()}, 'rows')


# ======================================================================
# Batch 3: The physics equations
# ======================================================================
def accel_pitch(z, v, u, wn, xi, mu, th0):
    # pitch acceleration: damping + spring back to th0 + motor push
    return -2 * xi * wn * v - wn**2 * (z - th0) + mu * u


def accel_cl(z, v, u, wn, xi):
    # closed-loop position: the controller pulls x to the setpoint u, with damping
    return wn**2 * (u - z) - 2 * xi * wn * v


def accel_cart(z, v, u, kbar, cbar, Fc=0.0, thb=0.0):
    # cart: pitch u pushes, drag cbar, rubbing force Fc, rig tilt thb
    return -cbar * v - kbar * (u - thb) - Fc * np.tanh(v / 0.01)


# ======================================================================
# Batch 4: The equation as a simulator
# ======================================================================
def felt_command(u, u_before, s, tau):
    # command felt by the rig at time s (0 .. DT) inside a step, for a delay tau (up to one step)
    w = min(tau / DT, 1.0)                              # tau = DT -> w = 1 (full slide), tau = 0 -> w = 0 (just u)
    return u - w * (1 - s / DT) * (u - u_before)        # s = 0 -> u_before, s = DT -> u


def solver_step(z, v, u, u_before, accel, constants, tau):
    # Move the rig forward by one step (DT = 0.02 s) by solving the equation accel(...)
    def rates(s, state):
        u_s = felt_command(u, u_before, s, tau)                   # command felt at time s
        return [state[1], accel(state[0], state[1], u_s, **constants)]   # z' = v,  v' = accel
    end = solve_ivp(rates, (0, DT), [z, v], max_step=DT / 4).y[:, -1]   # state at the end of the step
    return end[0], end[1]                                          # z and v one step later


def run_open(u_list, z0, v0, accel, constants, tau):
    # OPEN LOOP: play a list of inputs, one per step, starting from (z0, v0)
    z, v = z0, v0
    z_list, v_list = [z], [v]
    for k in range(len(u_list) - 1):
        u_before = u_list[k - 1] if k > 0 else u_list[0]            # the input one step earlier
        z, v = solver_step(z, v, u_list[k], u_before, accel, constants, tau)   # one step
        z_list.append(z)
        v_list.append(v)
    return np.array(z_list), np.array(v_list)


# ======================================================================
# Batch 5: Simulation fit, the constants of the equation
# ======================================================================
def train_sim_fit(accel, tau, flights, names, x0, lo, hi, match='z'):
    keys = list(x0)                                    # names of the constants, e.g. wn, xi, mu, th0
    start = time.perf_counter()

    def errors(values):
        # error for one guess of the constants: simulated - measured, all train flights joined
        constants = dict(zip(keys, values))
        out = []
        for n in names:
            f = flights[n]
            z, v = run_open(f.u.values, f.z[0], f.v[0], accel, constants, tau)
            out.append((z if match == 'z' else v) - f[match].values)
        return np.concatenate(out)

    r = least_squares(errors, list(x0.values()), bounds=(lo, hi))   # move the constants until the error is smallest
    return dict(zip(keys, r.x)), time.perf_counter() - start

TRAIN_IMP, TEST_IMP = ['impulse_1', 'impulse_2', 'impulse_3', 'impulse_4'], ['impulse_5']
TRAIN_POS, TEST_POS = ['position_1', 'position_3'], ['position_2']

# motors off: pitch equation, with the motor delay
P_IMP, secs = train_sim_fit(accel_pitch, TAU, IMPULSE, TRAIN_IMP,
                            x0=dict(wn=4.0, xi=0.2, mu=80, th0=0), lo=[0.5, 0, 0, -0.3], hi=[20, 2, 2000, 0.3])
print('motors off, simulation fit:', {k: round(float(x), 4) for k, x in P_IMP.items()}, f'({secs:.0f} s)')

# closed-loop position: no delay
P_POS, secs = train_sim_fit(accel_cl, 0.0, POSITION, TRAIN_POS, x0=dict(wn=2.3, xi=1.1), lo=[0.5, 0], hi=[60, 3])
print('CL position, simulation fit:', {k: round(float(x), 4) for k, x in P_POS.items()}, f'({secs:.0f} s)')


# ======================================================================
# Batch 6: The inverse PINN
# ======================================================================
class PitchNet(torch.nn.Module):
    # Network: time t  ->  pitch theta(t)
    def __init__(self, T, scale):
        super().__init__()
        self.T, self.scale = T, scale              # for input/output scaling
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(1, 32), torch.nn.Tanh(),   # 1 input (t) -> 32 neurons
            torch.nn.Linear(32, 32), torch.nn.Tanh(),  # hidden layer 2
            torch.nn.Linear(32, 32), torch.nn.Tanh(),  # hidden layer 3
            torch.nn.Linear(32, 1))                    # 32 -> 1 output (theta)

    def forward(self, t):
        return self.scale * self.layers(2 * t / self.T - 1)   # scale input to -1..1, output to radians


def derivative(y, x):
    # dy/dx using autograd (create_graph=True so we can differentiate again for theta'')
    return torch.autograd.grad(y, x, torch.ones_like(y), create_graph=True)[0]


def train_inverse_pinn(f, steps=30000, lr=1e-3, w_data=3000.0, seed=0):
    torch.manual_seed(seed)                                     # same starting network every run
    T, S = f.t.values[-1], 0.3                                  # flight length [s], pitch scale [rad]
    t = torch.tensor(f.t.values, dtype=torch.float32).view(-1, 1)      # column of times
    y = torch.tensor(f.theta.values, dtype=torch.float32).view(-1, 1)  # measured pitch
    M_felt = np.interp(f.t.values - TAU, f.t.values, f.M.values)       # command delayed by TAU
    M_felt = torch.tensor(M_felt, dtype=torch.float32).view(-1, 1)

    net = PitchNet(T, S)
    log_wn = torch.nn.Parameter(torch.tensor(float(np.log(3.0))))    # start guess wn = 3
    log_xi = torch.nn.Parameter(torch.tensor(float(np.log(0.1))))    # start guess xi = 0.1
    log_mu = torch.nn.Parameter(torch.tensor(float(np.log(50.0))))   # start guess mu = 50
    th0 = torch.nn.Parameter(torch.tensor(0.0))                      # start guess th0 = 0
    opt = torch.optim.Adam(list(net.parameters()) + [log_wn, log_xi, log_mu, th0], lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 20)   # lr falls to lr/20
    start = time.perf_counter()
    for i in range(steps):
        opt.zero_grad()                                         # clear old gradients
        t_phys = t.clone().requires_grad_(True)                 # same times, but we need d/dt here
        th = net(t_phys)                                        # predicted pitch
        q = derivative(th, t_phys)                              # theta'  (pitch rate)
        a = derivative(q, t_phys)                               # theta'' (pitch acceleration)
        physics = (((a - accel_pitch(th, q, M_felt, log_wn.exp(), log_xi.exp(), log_mu.exp(), th0)) / S)**2).mean()
        data = (((th - y) / S)**2).mean()                       # mismatch with the measured pitch
        loss = physics + w_data * data
        loss.backward()                                         # gradients for weights and constants
        opt.step()                                              # one Adam update
        sched.step()                                            # lower the learning rate a little
    found = dict(wn=float(log_wn.exp().detach()), xi=float(log_xi.exp().detach()),
                 mu=float(log_mu.exp().detach()), th0=float(th0.detach()))
    return found, time.perf_counter() - start


# ======================================================================
# Batch 7: Train the inverse PINN and compare the constants
# ======================================================================
INV = {}
for n in TRAIN_IMP:
    f = pd.read_csv(f'{DATA}clean/1dof/{n}.csv')            # full 250 Hz flight
    INV[n], secs = train_inverse_pinn(f)
    print(n, {k: round(x, 3) for k, x in INV[n].items()}, f'({secs:.0f} s)')

P_INV = {k: np.mean([INV[n][k] for n in TRAIN_IMP]) for k in ['wn', 'xi', 'mu', 'th0']}   # mean of the 4
ANTX = dict(wn=3.437, xi=0.0836, mu=358.5, th0=0.0)

table = pd.DataFrame({'ANT-X published': ANTX, 'simulation fit': P_IMP, 'inverse PINN (mean of 4)': P_INV}).T
spread = {k: np.std([INV[n][k] for n in TRAIN_IMP]) for k in ['wn', 'xi', 'mu']}
table['inverse PINN spread (std)'] = ['', '', f"wn {spread['wn']:.3f}, xi {spread['xi']:.3f}, mu {spread['mu']:.1f}"]
print(table.round(4))


# ======================================================================
# Batch 8: The PINC (and the feed-forward NN with delay)
# ======================================================================
class StepNet(torch.nn.Module):
    # Network: (z, v, u, u_before, dt)  ->  (z, v) after time dt inside one step
    def __init__(self, mean, std, change):
        super().__init__()
        self.mean, self.std, self.change = mean, std, change   # scales from the train data
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(5, 32), torch.nn.Tanh(),   # 5 inputs: z, v, u, u_before, dt
            torch.nn.Linear(32, 32), torch.nn.Tanh(),  # hidden layer 2
            torch.nn.Linear(32, 32), torch.nn.Tanh(),  # hidden layer 3
            torch.nn.Linear(32, 2))                    # 2 outputs: change of z, change of v

    def forward(self, z, v, u, u_before, dt):
        x = torch.cat([(z - self.mean[0]) / self.std[0],             # glue 5 inputs side by side,
                       (v - self.mean[1]) / self.std[1],             # each scaled to about -1..1
                       (u - self.mean[2]) / self.std[2],
                       (u_before - self.mean[3]) / self.std[3],
                       dt / DT], dim=1)
        out = self.layers(x)
        z_new = z + self.change[0] * out[:, 0:1]     # new z = z + change of z
        v_new = v + self.change[1] * out[:, 1:2]     # new v = v + change of v
        return z_new, v_new


POSITIVE = ['wn', 'xi', 'mu']       # constants that must stay positive (trained as log)


def train_pinc(flights, names, accel, constants, tau, seed=0, epochs=EPOCHS, lr=1e-3, w_phys=1.0, learn=False, n_phys=2000):
    torch.manual_seed(seed)                     # same starting network for a given seed
    rng = np.random.default_rng(seed)           # random made-up states
    # data: one-step examples (z_k, v_k, u_k, u_k-1) -> (z_k+1, v_k+1) from every train flight
    rows = []
    for n in names:
        z, v, u = flights[n].z.values, flights[n].v.values, flights[n].u.values
        rows.append(np.column_stack([z[1:-1], v[1:-1], u[1:-1], u[:-2], z[2:], v[2:]]))
    A = np.vstack(rows)
    z0, v0, u0, ub0, z1, v1 = [torch.tensor(A[:, i], dtype=torch.float32).view(-1, 1) for i in range(6)]
    d = (A[:, 4:6] - A[:, :2]).std(0)           # typical change of z and v in one step
    low, high = A[:, :4].min(0), A[:, :4].max(0)
    pad = 0.2 * (high - low)                    # made-up states: train range + 20 %

    net = StepNet(mean=A[:, :4].mean(0), std=A[:, :4].std(0) + 1e-6, change=d)
    hat = {}                                    # the constants as trainable numbers (wn, xi, mu as log)
    for k, x in constants.items():
        hat[k] = torch.nn.Parameter(torch.tensor(float(np.log(max(x, 1e-3)) if k in POSITIVE else x)))

    def constants_now():
        # fixed constants, or the trained ones (exp for wn, xi, mu)
        if not learn:
            return constants
        return {k: (x.exp() if k in POSITIVE else x) for k, x in hat.items()}

    params = list(net.parameters()) + (list(hat.values()) if learn else [])
    opt = torch.optim.Adam(params, lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 20)   # lr falls to lr/20
    start_time = time.perf_counter()
    for i in range(epochs):                     # full batch: one update per step
        opt.zero_grad()                         # clear old gradients
        z, v = net(z0, v0, u0, ub0, torch.full_like(z0, DT))               # one step from the measured states
        data = (((z - z1) / d[0])**2).mean() + (((v - v1) / d[1])**2).mean()
        z, v = net(z0, v0, u0, ub0, torch.zeros_like(z0))                   # dt = 0 -> nothing may change
        start = (((z - z0) / d[0])**2).mean() + (((v - v0) / d[1])**2).mean()
        physics = torch.tensor(0.0)
        if w_phys > 0:
            mz = torch.tensor(rng.uniform(low[0] - pad[0], high[0] + pad[0], n_phys), dtype=torch.float32).view(-1, 1)   # made-up z
            mv = torch.tensor(rng.uniform(low[1] - pad[1], high[1] + pad[1], n_phys), dtype=torch.float32).view(-1, 1)   # made-up v
            mu_ = torch.tensor(rng.uniform(low[2] - pad[2], high[2] + pad[2], n_phys), dtype=torch.float32).view(-1, 1)  # made-up u
            mub = torch.tensor(rng.uniform(low[3] - pad[3], high[3] + pad[3], n_phys), dtype=torch.float32).view(-1, 1)  # made-up u_before
            dt = torch.tensor(rng.uniform(0, DT, n_phys), dtype=torch.float32).view(-1, 1).requires_grad_(True)       # time inside the step
            z, v = net(mz, mv, mu_, mub, dt)
            dz, dv = derivative(z, dt), derivative(v, dt)                   # slopes inside the step
            u_s = felt_command(mu_, mub, dt, tau)                           # command felt at time dt
            physics = (((dz - v) * DT / d[0])**2).mean() + (((dv - accel(z, v, u_s, **constants_now())) * DT / d[1])**2).mean()
        loss = data + start + w_phys * physics
        loss.backward()                         # gradients
        opt.step()                              # one Adam update
        sched.step()                            # lower the learning rate a little
    found = {k: float(x.detach()) if torch.is_tensor(x) else float(x) for k, x in constants_now().items()}
    return net, found, time.perf_counter() - start_time


def pinc_step(net, z, v, u, u_before):
    # Use the trained network for ONE step of DT, like solver_step does.
    with torch.no_grad():                                        # no training here, just prediction
        T = lambda a: torch.tensor([[float(a)]])                 # number -> 1x1 tensor
        z_new, v_new = net(T(z), T(v), T(u), T(u_before), T(DT))   # dt = DT: the END of the step
    return z_new.item(), v_new.item()


def run_pinc(net, u_list, z0, v0):
    # Run the network for a whole flight, autoregressively (output -> next input), like run_open
    z, v = z0, v0
    z_list, v_list = [z], [v]
    for k in range(len(u_list) - 1):
        u_before = u_list[k - 1] if k > 0 else u_list[0]
        z, v = pinc_step(net, z, v, u_list[k], u_before)
        z_list.append(z)
        v_list.append(v)
    return np.array(z_list), np.array(v_list)


# ======================================================================
# Batch 9: Train the PINC and the feed-forward NN with delay, test them on unseen flights
# ======================================================================
CASES = {
    'motors off': dict(flights=IMPULSE, train=TRAIN_IMP, test=TEST_IMP, accel=accel_pitch, tau=TAU, constants=P_IMP),
    'CL position': dict(flights=POSITION, train=TRAIN_POS, test=TEST_POS, accel=accel_cl, tau=0.0, constants=P_POS),
}
NETWORKS = {
    'feed-forward NN with delay': dict(w_phys=0.0),
    'PINC': dict(w_phys=1.0),
    'PINC, learned constants': dict(w_phys=1.0, learn=True),
}

RUNS = {}                                       # RUNS[(case, network)] = list of (net, constants), one per seed
for case, c in CASES.items():
    for label, options in NETWORKS.items():
        RUNS[(case, label)] = []
        for s in SEEDS:
            net, found, secs = train_pinc(c['flights'], c['train'], c['accel'], c['constants'], c['tau'], seed=s, **options)
            RUNS[(case, label)].append((net, found))
            print(f'{case:12s} {label:24s} seed {s}  [{secs:.0f} s]')

def scores(f, z, v, case):
    # VAF of the position, plus VAF of the acceleration for CL position
    out = dict(VAF_z=vaf(f.z.values, z))
    if case == 'CL position':
        out['VAF_acc'] = vaf(acc(f.v.values), acc(v))
    return out


# the equation with different constants: (accel, constants, tau)
SOLVERS = {
    'motors off': {'solver, simulation-fit constants': (accel_pitch, P_IMP, TAU),
                   'solver, inverse-PINN constants': (accel_pitch, P_INV, TAU),
                   'solver, ANT-X published constants': (accel_pitch, ANTX, TAU)},
    'CL position': {'solver, simulation-fit constants': (accel_cl, P_POS, 0.0),
                    'solver, thesis constants (Ghezzi)': (accel_cl, dict(wn=3.47, xi=0.84), 0.0)},
}

rows = []
for case, c in CASES.items():
    for n in c['test']:
        f = c['flights'][n]
        for label, (accel, constants, tau) in SOLVERS[case].items():
            z, v = run_open(f.u.values, f.z[0], f.v[0], accel, constants, tau)
            rows.append(dict(case=case, test=n, model=label, **scores(f, z, v, case)))
        for label in NETWORKS:
            s = pd.DataFrame([scores(f, *run_pinc(net, f.u.values, f.z[0], f.v[0]), case) for net, _ in RUNS[(case, label)]])
            text = {k: f'{s[k].mean():.1f} ± {s[k].std():.1f} (median {s[k].median():.1f})' for k in s}
            rows.append(dict(case=case, test=n, model=label + ' (5 seeds)', **text))

VAF_TABLE = pd.DataFrame(rows).round(1)
VAF_TABLE.to_csv('final_vaf.csv', index=False)
pd.set_option('display.width', 200)
print(VAF_TABLE)


# constants the PINC learned (mean ± std over the 5 seeds), next to the simulation fit
rows = []
for case, c in CASES.items():
    learned = [found for _, found in RUNS[(case, 'PINC, learned constants')]]
    rows.append(dict(case=case, model='simulation fit', **{k: f'{x:.3f}' for k, x in c['constants'].items()}))
    rows.append(dict(case=case, model='PINC, learned',
                     **{k: f"{np.mean([r[k] for r in learned]):.3f} ± {np.std([r[k] for r in learned]):.3f}" for k in c['constants']}))
print(pd.DataFrame(rows).fillna(''))


# ======================================================================
# Batch 10: Hover, unseen flights and commands never flown
# ======================================================================
FLIGHTS_1DOF = pd.read_csv(DATA + '1dof/flights_1dof.csv').set_index('file')    # when each doublet starts


def load_hover_raw(name):
    # 250 Hz window: from 0.1 s before the doublet to just before the pilot's motor kick-back
    info = FLIGHTS_1DOF.loc[name + '.csv']
    df = pd.read_csv(DATA + '1dof/' + name + '.csv')
    after = df[df.t > info.inj_start_s + 0.7]
    end = after.t[after.M.abs() > 0.12].iloc[0] - 0.05
    f = df[(df.t >= info.inj_start_s - 0.1 - TAU) & (df.t < end)].reset_index(drop=True)
    f['t'] = f.t - f.t[0] - TAU                  # time 0 = 0.1 s before the doublet (TAU extra kept for the delay)
    return f


def to_steps(f):
    # one row per DT; u = command felt during the step = M(t - TAU) averaged over the step
    t = np.arange(0, f.t.iloc[-1] - DT, DT)
    u = [np.mean(np.interp(np.linspace(ti, ti + DT, 6)[:-1] - TAU, f.t, f.M)) for ti in t]
    return pd.DataFrame(dict(t=t, z=np.interp(t, f.t, f.theta), v=np.interp(t, f.t, f.q), u=u))


HOVER_RAW, HOVER = {}, {}
for i in range(1, 7):
    name = f'doublet_{i}'
    HOVER_RAW[name] = load_hover_raw(name)
    HOVER[name] = to_steps(HOVER_RAW[name])
TRAIN_HOV, TEST_HOV = ['doublet_1', 'doublet_2', 'doublet_3', 'doublet_4'], ['doublet_5', 'doublet_6']


def solve_whole_flight(f, wn, xi, mu, th0):
    # solver over a whole 250 Hz flight from t = 0, with the measured M delayed by TAU (used for the fit)
    t, M = f.t.values, f.M.values
    i0 = np.searchsorted(t, 0.0)
    rates = lambda s, state: [state[1], accel_pitch(state[0], state[1], np.interp(s - TAU, t, M), wn, xi, mu, th0)]
    return solve_ivp(rates, (t[i0], t[-1]), [f.theta[i0], f.q[i0]], t_eval=t[i0:], max_step=0.004).y[0], i0


def errors(values):
    # simulated - measured pitch, all hover train flights joined
    out = []
    for n in TRAIN_HOV:
        theta, i0 = solve_whole_flight(HOVER_RAW[n], *values)
        out.append(theta - HOVER_RAW[n].theta.values[i0:])
    return np.concatenate(out)


r = least_squares(errors, [3.8, 0.15, 180, -0.15], bounds=([0.5, 0, 0, -0.5], [20, 2, 2000, 0.5]))
P_HOV = dict(zip(['wn', 'xi', 'mu', 'th0'], r.x))
print('hover simulation fit:', {k: round(float(x), 4) for k, x in P_HOV.items()})

Z_SCALE, V_SCALE, U_SCALE = 0.3, 4.0, 0.06      # fixed scales: inputs and outputs about -1..1


class HoverNet(torch.nn.Module):
    # Network: (z, v, u, dt)  ->  (z, v) after time dt inside one step
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(4, 32), torch.nn.Tanh(),   # 4 inputs: z, v, u, dt
            torch.nn.Linear(32, 32), torch.nn.Tanh(),  # hidden layer 2
            torch.nn.Linear(32, 32), torch.nn.Tanh(),  # hidden layer 3
            torch.nn.Linear(32, 2))                    # 2 outputs: z and v after dt

    def forward(self, z, v, u, u_before, dt):          # u_before is not used: the delay is already inside u
        x = torch.cat([z / Z_SCALE, v / V_SCALE, u / U_SCALE, dt / DT], dim=1)   # glue 4 inputs, scaled to about -1..1
        out = self.layers(x)
        return Z_SCALE * out[:, 0:1], V_SCALE * out[:, 1:2]                      # back to rad and rad/s


def train_pinc_hover(constants, seed=0, epochs=20000, lr=1e-3, w_phys=1.0, n_phys=2000):
    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    # data: one-step examples (z_k, v_k, u_k) -> (z_k+1, v_k+1) from the 4 train flights
    train = [HOVER[n] for n in TRAIN_HOV]
    z0, v0, u0 = [torch.tensor(np.concatenate([f[k].values[:-1] for f in train]), dtype=torch.float32).view(-1, 1) for k in ['z', 'v', 'u']]
    z1, v1 = [torch.tensor(np.concatenate([f[k].values[1:] for f in train]), dtype=torch.float32).view(-1, 1) for k in ['z', 'v']]

    net = HoverNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 20)   # lr falls to lr/20
    start_time = time.perf_counter()
    for i in range(epochs):                     # full batch: one update per step
        opt.zero_grad()
        z, v = net(z0, v0, u0, None, torch.full_like(z0, DT))                # one step from the measured states
        data = (((z - z1) / Z_SCALE)**2).mean() + (((v - v1) / V_SCALE)**2).mean()
        z, v = net(z0, v0, u0, None, torch.zeros_like(z0))                   # dt = 0 -> same state
        start = (((z - z0) / Z_SCALE)**2).mean() + (((v - v0) / V_SCALE)**2).mean()
        physics = torch.tensor(0.0)
        if w_phys > 0:
            mz = torch.tensor(rng.uniform(-0.35, 0.35, n_phys), dtype=torch.float32).view(-1, 1)    # made-up pitch
            mv = torch.tensor(rng.uniform(-4, 4, n_phys), dtype=torch.float32).view(-1, 1)          # made-up pitch rate
            mu_ = torch.tensor(rng.uniform(-0.06, 0.06, n_phys), dtype=torch.float32).view(-1, 1)   # made-up command
            dt = torch.tensor(rng.uniform(0, DT, n_phys), dtype=torch.float32).view(-1, 1).requires_grad_(True)
            z, v = net(mz, mv, mu_, None, dt)
            dz, dv = derivative(z, dt), derivative(v, dt)
            physics = (((dz - v) / V_SCALE)**2).mean() + (((dv - accel_pitch(z, v, mu_, **constants)) / (V_SCALE / DT))**2).mean()
            z, v = net(mz, mv, mu_, None, torch.zeros_like(mz))              # dt = 0 on made-up states too
            start = start + (((z - mz) / Z_SCALE)**2).mean() + (((v - mv) / V_SCALE)**2).mean()
        loss = data + start + w_phys * physics
        loss.backward()
        opt.step()
        sched.step()
    return net, time.perf_counter() - start_time


RUNS_HOV = {'PINC': [], 'feed-forward NN with delay': []}
for s in SEEDS:
    for label, w in [('PINC', 1.0), ('feed-forward NN with delay', 0.0)]:
        net, secs = train_pinc_hover(P_HOV, seed=s, w_phys=w)
        RUNS_HOV[label].append(net)
        print(label, 'seed', s, f'[{secs:.0f} s]')

f6 = HOVER['doublet_6']
M = f6.u.values
NEW = {'doublet x1.5': M[0] + 1.5 * (M - M[0]),                                        # doublet 1.5 times bigger
       'hold 0.03 for 1 s': np.where((f6.t > 0.1) & (f6.t < 1.1), M[0] + 0.03, M[0])}  # hold 0.03 above trim for 1 s

HAND = dict(wn=4.08, xi=0.3962, mu=81.2953)     # hand method on impulse_1..4 (Amr; results/baseline_constants.csv)


def run_open_from_rest(u_list, f, constants):
    # solver for a hover flight with constants that have no rest angle / trim (ANT-X, hand method):
    # rest angle = first measured pitch, command = change from the first command (trim)
    return run_open(u_list - u_list[0], f.z[0], f.v[0], accel_pitch, dict(constants, th0=f.z[0]), 0.0)[0]


rows = []
for n in TEST_HOV:
    f = HOVER[n]
    z = run_open(f.u.values, f.z[0], f.v[0], accel_pitch, P_HOV, 0.0)[0]     # delay is already inside u
    rows.append(dict(test=n, model='solver, simulation-fit constants', VAF=vaf(f.z.values, z), std=0.0))
    for label, constants in [('solver, ANT-X published constants', dict(wn=3.437, xi=0.0836, mu=358.5)),
                             ('solver, hand-method constants', HAND)]:
        rows.append(dict(test=n, model=label, VAF=vaf(f.z.values, run_open_from_rest(f.u.values, f, constants)), std=0.0))
    for label in ['PINC', 'feed-forward NN with delay']:
        v = [vaf(f.z.values, run_pinc(net, f.u.values, f.z[0], f.v[0])[0]) for net in RUNS_HOV[label]]
        rows.append(dict(test=n, model=label + ' (5 seeds)', VAF=np.mean(v), std=np.std(v)))
for name, u_new in NEW.items():
    reference = run_open(u_new, f6.z[0], f6.v[0], accel_pitch, P_HOV, 0.0)[0]   # no flight: the equation is the reference
    for label in ['PINC', 'feed-forward NN with delay']:
        v = [vaf(reference, run_pinc(net, u_new, f6.z[0], f6.v[0])[0]) for net in RUNS_HOV[label]]
        rows.append(dict(test='new command: ' + name, model=label + ' (5 seeds)', VAF=np.mean(v), std=np.std(v)))

HOVER_TABLE = pd.DataFrame(rows).round(1)
HOVER_TABLE.to_csv('final_hover_vaf.csv', index=False)
print(HOVER_TABLE)


# ======================================================================
# Batch 11: Cart friction
# ======================================================================
TRAIN_CART, TEST_CART = ['velocity_doublet_2', 'velocity_doublet_3', 'position_1', 'position_3'], ['velocity_doublet_4', 'position_2']

P_LIN, secs = train_sim_fit(accel_cart, 0.0, CART, TRAIN_CART, x0=dict(kbar=4.748, cbar=1.168), lo=[0, 0], hi=[50, 20], match='v')
print('linear  ', {k: round(float(x), 3) for k, x in P_LIN.items()}, f'({secs:.0f} s)')
P_FRIC, secs = train_sim_fit(accel_cart, 0.0, CART, TRAIN_CART,
                             x0=dict(kbar=P_LIN['kbar'], cbar=P_LIN['cbar'], Fc=0.01, thb=0.0),
                             lo=[0, 0, 0, -0.1], hi=[50, 20, 1, 0.1], match='v')
print('friction', {k: round(float(x), 3) for k, x in P_FRIC.items()}, f'({secs:.0f} s)')

CART_MODELS = {'ANT-X published': dict(kbar=4.748, cbar=1.168),
               'linear (no friction)': P_LIN,
               'friction + level offset': P_FRIC}
rows = []
for n in TEST_CART:
    f = CART[n]
    for label, constants in CART_MODELS.items():
        x, v = run_open(f.u.values, f.z[0], f.v[0], accel_cart, constants, 0.0)
        rows.append(dict(test=n, model=label, VAF_x=vaf(f.z.values, x), VAF_v=vaf(f.v.values, v)))
CART_TABLE = pd.DataFrame(rows).round(1)
CART_TABLE.to_csv('final_cart_vaf.csv', index=False)
print(CART_TABLE)


# ======================================================================
# Batch 12: The report figures
# ======================================================================
def number(table, test, model, column='VAF_z'):
    # one VAF from VAF_TABLE; the network rows are text 'mean ± std (median ..)', keep the mean
    x = table[(table.test == test) & (table.model == model)][column].iloc[0]
    return float(str(x).split(' ')[0])


# ---- Figure 1: the rig and its dynamics ----
fig, ax = plt.subplots(2, 1, figsize=(6.5, 7.5))
a = ax[0]
th = np.radians(15)                                    # pitch angle used for the drawing
R = np.array([[np.cos(th), -np.sin(th)], [np.sin(th), np.cos(th)]])     # rotation by theta
pivot = np.array([0.0, 0.6])                           # bearing on the bar
a.plot([-1.6, 1.6], [0.6, 0.6], 'k', lw=3)             # the bar (rail) the drone slides on
a.plot(pivot[0], pivot[1], 'ko', ms=8)                 # bearing: the pivot of the pitch
frame = np.array([[-0.75, 0.75, 0.75, -0.75, -0.75], [0.06, 0.06, -0.06, -0.06, 0.06]])   # drone frame (rectangle)
frame = R @ (frame + np.array([[0], [-0.6]])) + pivot.reshape(2, 1)                        # hangs 0.6 below the pivot
a.plot(frame[0], frame[1], 'k', lw=2)
link = R @ [0, -0.54] + pivot                                             # link from the pivot to the frame
a.plot([pivot[0], link[0]], [pivot[1], link[1]], 'k', lw=2)
for side, name in [(-1, 'back motor'), (1, 'front motor')]:
    p = R @ [0.65 * side, -0.54] + pivot                                  # motor on top of the frame
    d = R @ [0, 0.35]                                                     # thrust: up, tilted with the drone
    a.annotate('', xy=(p[0] + d[0], p[1] + d[1]), xytext=(p[0], p[1]), arrowprops=dict(arrowstyle='->', lw=1.5))
    q = R @ [0.65 * side, -0.85] + pivot                                  # label under the frame
    a.text(q[0], q[1], name, ha='center')
a.plot([0, 0], [0.6, -0.3], 'k:', lw=1)                                   # vertical line
a.plot([0, (R @ [0, -0.9])[0]], [0.6, (R @ [0, -0.9])[1] + 0.6], 'k:', lw=1)   # drone axis
a.text(0.1, -0.5, r'$\theta$ (pitch)', ha='center')
a.annotate('', xy=(1.5, 0.78), xytext=(0.6, 0.78), arrowprops=dict(arrowstyle='->', lw=1.5))
a.text(1.05, 0.85, r'$x$ (cart position)', ha='center')
a.text(-1.6, -0.75, 'M = front motors - back motors', fontsize=9)
a.set(xlim=(-1.8, 1.8), ylim=(-0.85, 1.05), aspect='equal', title='(a) the rig: pitch and slide')
a.axis('off')

f = IMPULSE['impulse_1']                                 # a push with the motors off
z, v = run_open(f.u.values, f.z[0], f.v[0], accel_pitch, P_IMP, TAU)
ax[1].plot(f.t, np.degrees(f.z), 'k', lw=2, label='measured (impulse_1)')
ax[1].plot(f.t, np.degrees(z), '--', label='equation (3), simulation-fit constants')
ax[1].plot(f.t, f.u * 100, color='gray', lw=1, label='command M x 100')
ax[1].set(xlabel='t [s]', ylabel='pitch [deg]', title='(b) its dynamics: one push, motors off')
ax[1].legend()
plt.tight_layout(); plt.savefig(OUT + 'fig_system.png', dpi=200); plt.close()

# ---- Figure 2: the same push on the ANT-X lab rig and on our rig (raw samples, no model) ----
d = scipy.io.loadmat(DATA + 'antx/X0038_2020-07-10-10-30-29.mat', squeeze_me=True, struct_as_record=False)
a_t, a_th = np.asarray(d['theta'].timestamp, float), np.asarray(d['theta'].value, float)
a_tM, a_M = np.asarray(d['M'].timestamp, float), np.asarray(d['M'].value, float)
o = pd.read_csv(DATA + 'clean/1dof/impulse_1.csv')       # our rig, 250 Hz
a0 = a_tM[np.argmax(a_M > 0.09)]                          # t = 0 at the start of the push
o0 = o.t.values[np.argmax(o.M.values > 0.09)]
rest = np.mean(a_th[(a_t > a0 - 0.5) & (a_t < a0)])       # ANT-X rest angle before the push
plt.figure(figsize=(6, 4))
plt.plot(a_t - a0, np.degrees(a_th - rest), '.', ms=2, label='ANT-X lab rig, 2020 (their log)')
plt.plot(o.t - o0, np.degrees(o.theta), 'k', lw=2, label='our rig (impulse_1)')
plt.xlim(-0.5, 8)
plt.xlabel('time after the push [s]'); plt.ylabel('pitch [deg]')
plt.title('Same push: M = 0.1 for 0.2 s, motors off')
plt.legend()
plt.tight_layout(); plt.savefig(OUT + 'fig_same_push.png', dpi=200); plt.close()

# ---- Figure: motors off, VAF on the unseen flight impulse_5 ----
z_hand = run_open(IMPULSE['impulse_5'].u.values, IMPULSE['impulse_5'].z[0], IMPULSE['impulse_5'].v[0],
                  accel_pitch, dict(HAND, th0=0.0), TAU)[0]
labels = ['solver, ANT-X published', 'solver, hand method', 'solver, inverse PINN', 'solver, simulation fit', 'PINC (5 seeds)', 'feed-forward NN with delay (5 seeds)']
values = [number(VAF_TABLE, 'impulse_5', 'solver, ANT-X published constants'),
          vaf(IMPULSE['impulse_5'].z.values, z_hand),
          number(VAF_TABLE, 'impulse_5', 'solver, inverse-PINN constants'),
          number(VAF_TABLE, 'impulse_5', 'solver, simulation-fit constants'),
          number(VAF_TABLE, 'impulse_5', 'PINC (5 seeds)'),
          number(VAF_TABLE, 'impulse_5', 'feed-forward NN with delay (5 seeds)')]
plt.figure(figsize=(6, 4))
bars = plt.barh(labels[::-1], values[::-1])
plt.bar_label(bars, fmt='%.1f')
plt.xlim(0, 110); plt.xlabel('VAF on the unseen flight impulse_5 [%]')
plt.tight_layout(); plt.savefig(OUT + 'fig_motors_off_vaf.png', dpi=200); plt.close()
REPORT = [dict(figure='motors off', model=l, VAF=round(x, 1)) for l, x in zip(labels, values)]

# ---- Figure: hover, VAF on the unseen flights doublet_5 and doublet_6 ----
models = ['solver, ANT-X published constants', 'solver, hand-method constants', 'solver, simulation-fit constants', 'PINC (5 seeds)', 'feed-forward NN with delay (5 seeds)']
fig, ax = plt.subplots(1, 2, figsize=(9, 4), sharey=True)
for a, n in zip(ax, TEST_HOV):
    values = [HOVER_TABLE[(HOVER_TABLE.test == n) & (HOVER_TABLE.model == m)].VAF.iloc[0] for m in models]
    bars = a.barh(models[::-1], values[::-1])
    a.bar_label(bars, fmt='%.1f')
    a.set(xlim=(0, 115), title=n, xlabel='VAF [%]')
    REPORT += [dict(figure='hover ' + n, model=m, VAF=x) for m, x in zip(models, values)]
plt.tight_layout(); plt.savefig(OUT + 'fig_hover_vaf.png', dpi=200); plt.close()

# ---- Figure: hover, commands never flown (reference = the equation) ----
fig, ax = plt.subplots(1, 2, figsize=(10, 3.8))
for a, (name, u_new) in zip(ax, NEW.items()):
    reference = run_open(u_new, f6.z[0], f6.v[0], accel_pitch, P_HOV, 0.0)[0]
    a.plot(f6.t, np.degrees(reference), 'k', lw=2, label='reference: equation')
    for label, style in [('PINC', 'C0-'), ('feed-forward NN with delay', 'C3--')]:
        for i, net in enumerate(RUNS_HOV[label]):
            a.plot(f6.t, np.degrees(run_pinc(net, u_new, f6.z[0], f6.v[0])[0]), style, lw=1,
                   label=label + ' (5 seeds)' if i == 0 else None)
    a.set(title='new command: ' + name, xlabel='t [s]', ylabel='pitch [deg]')
    a.legend()
plt.tight_layout(); plt.savefig(OUT + 'fig_new_commands.png', dpi=200); plt.close()

# ---- Figure: closed-loop position, acceleration VAF on the unseen flight position_2 ----
f = POSITION['position_2']
acc_nn = [vaf(acc(f.v.values), acc(run_pinc(net, f.u.values, f.z[0], f.v[0])[1])) for net, _ in RUNS[('CL position', 'feed-forward NN with delay')]]
x_nn = [vaf(f.z.values, run_pinc(net, f.u.values, f.z[0], f.v[0])[0]) for net, _ in RUNS[('CL position', 'feed-forward NN with delay')]]
good = [a for a, x in zip(acc_nn, x_nn) if x > 50]                # seeds that did not diverge
acc_learn = [vaf(acc(f.v.values), acc(run_pinc(net, f.u.values, f.z[0], f.v[0])[1])) for net, _ in RUNS[('CL position', 'PINC, learned constants')]]
labels = ['thesis, its own flights (reported)', 'solver, thesis constants', 'solver, simulation fit (refit)',
          'PINC (5 seeds)', 'PINC, learned constants (median of 5)', f'feed-forward NN with delay ({len(good)} of 5 seeds)']
values = [58.72,                                                   # quoted from the Ghezzi thesis
          number(VAF_TABLE, 'position_2', 'solver, thesis constants (Ghezzi)', 'VAF_acc'),
          number(VAF_TABLE, 'position_2', 'solver, simulation-fit constants', 'VAF_acc'),
          number(VAF_TABLE, 'position_2', 'PINC (5 seeds)', 'VAF_acc'),
          np.median(acc_learn), np.mean(good)]
plt.figure(figsize=(6, 4))
bars = plt.barh(labels[::-1], values[::-1])
plt.bar_label(bars, fmt='%.1f')
plt.xlim(0, 110); plt.xlabel('acceleration VAF on position_2 [%]')
plt.tight_layout(); plt.savefig(OUT + 'fig_position_acc_vaf.png', dpi=200); plt.close()
REPORT += [dict(figure='CL position acc', model=l, VAF=round(x, 1)) for l, x in zip(labels, values)]

# ---- Figure: closed-loop position, the runs on position_2 ----
plt.figure(figsize=(7, 4))
plt.plot(f.t, f.u, color='gray', lw=1, label='setpoint')
plt.plot(f.t, f.z, 'k', lw=2, label='measured (unseen)')
plt.plot(f.t, run_open(f.u.values, f.z[0], f.v[0], accel_cl, dict(wn=3.47, xi=0.84), 0.0)[0], ':', label='thesis constants')
plt.plot(f.t, run_open(f.u.values, f.z[0], f.v[0], accel_cl, P_POS, 0.0)[0], '--', label='simulation fit (refit)')
for label, style in [('PINC', 'C0-'), ('feed-forward NN with delay', 'C3--')]:
    for i, (net, _) in enumerate(RUNS[('CL position', label)]):
        plt.plot(f.t, run_pinc(net, f.u.values, f.z[0], f.v[0])[0], style, lw=1, label=label + ' (5 seeds)' if i == 0 else None)
plt.xlabel('t [s]'); plt.ylabel('x [m]'); plt.title('closed-loop position: position_2')
plt.legend()
plt.tight_layout(); plt.savefig(OUT + 'fig_position_run.png', dpi=200); plt.close()

# ---- Figure: cart friction on position_2 ----
f = CART['position_2']
plt.figure(figsize=(7, 4))
plt.plot(f.t, f.z, 'k', lw=2, label='measured (unseen)')
for label, style in [('linear (no friction)', '--'), ('friction + level offset', '-')]:
    x = run_open(f.u.values, f.z[0], f.v[0], accel_cart, CART_MODELS[label], 0.0)[0]
    plt.plot(f.t, x, style, label=f'{label}: VAF {vaf(f.z.values, x):.0f} %')
plt.xlabel('t [s]'); plt.ylabel('cart x [m]'); plt.title('cart position from the measured pitch: position_2')
plt.legend()
plt.tight_layout(); plt.savefig(OUT + 'fig_cart_friction.png', dpi=200); plt.close()

REPORT = pd.DataFrame(REPORT)
REPORT.to_csv('report_bar_values.csv', index=False)
print(REPORT)
print('figures saved in', OUT, ':', sorted(os.listdir(OUT)))

