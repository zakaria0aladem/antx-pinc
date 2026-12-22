# Item 19: hybrid model. The solver's constants stay fixed; a small network adds the missing pitch acceleration:
#     th'' = -k th - cd q + mu M(t - 20 ms) + b + f(th, q, M)
# f is trained by free runs of the whole 2-DOF model over 2 s windows (error on pitch, rate, x, speed), either with the known
# controller in the loop ('loop', as the indirect fit) or with the logged M in ('M in'). f starts at zero, so the untrained
# hybrid is the solver. Trained on ONE signal type, scored on the other types (never used) and on the validation flights.
import json, sys, time
from multiprocessing import Pool
sys.argv = [sys.argv[0]]
import numpy as np
import torch
import hidden_pitch_cloud as H
F, I, S = H.F, H.I, H.S
KP, KC, DT = H.KP, H.KC, H.DT
S.accel_cart = lambda z, v, u, kbar=0.0, cbar=0.0, Fc=0.0, thb=0.0: -cbar * v - kbar * (u - thb) - Fc * np.tanh(v / 0.01)      # same x equation as the
S.accel_cart_torch = lambda z, v, u, kbar=0.0, cbar=0.0, Fc=0.0, thb=0.0: -cbar * v - kbar * (u - thb) - Fc * torch.tanh(v / 0.01)   # solver and PINC tables
TYPES = ['attitude doublets', 'position steps', 'position chirp', 'velocity doublets']
IND = json.load(open('indirect_constants.json'))                  # indirect solver constants of every training set (2026-12-20 run)
SCALE = torch.tensor([0.3, 3.0, 0.15])                            # pitch rad, rate rad/s, M
FT = 0.0


class ResidualNet(torch.nn.Module):
    # Network: (pitch, rate, M) -> missing pitch acceleration (rad/s^2)
    def __init__(self):
        super().__init__()
        self.layers = torch.nn.Sequential(
            torch.nn.Linear(3, 16), torch.nn.Tanh(),              # hidden layer 1
            torch.nn.Linear(16, 16), torch.nn.Tanh(),             # hidden layer 2
            torch.nn.Linear(16, 1))                               # missing acceleration / 10
        torch.nn.init.zeros_(self.layers[-1].weight); torch.nn.init.zeros_(self.layers[-1].bias)

    def forward(self, th, q, u):
        return 10.0 * self.layers(torch.stack([th, q, u], 1) / SCALE)[:, 0]


def step_hybrid(net, c):
    # RK4 over 0.02 s; the network's acceleration is held over the step
    P, C = H.split(c)

    def f(s, u, extra):
        th, q, x, v = s[:, 0], s[:, 1], s[:, 2], s[:, 3]
        return torch.stack([q, S.accel_pitch(th, q, u, **P) + extra, v, S.accel_cart_torch(x, v, th, **C)], 1)

    def step(s, u, ub, *a, **kw):
        e = net(s[:, 0], s[:, 1], u)
        h = DT / 2
        for _ in range(2):                                        # 2 sub-steps: the friction tanh is steep
            k1 = f(s, u, e); k2 = f(s + h / 2 * k1, u, e); k3 = f(s + h / 2 * k2, u, e); k4 = f(s + h * k3, u, e)
            s = s + h / 6 * (k1 + 2 * k2 + 2 * k3 + k4)
        return torch.stack([s[:, 0].clamp(-1, 1), s[:, 1].clamp(-20, 20), s[:, 2].clamp(-2, 2), s[:, 3].clamp(-5, 5)], 1)
    return step


def plant_of(net, c):
    st = step_hybrid(net, c)

    def plant(s, u, ub, th_b, **kw):
        with torch.no_grad():
            return st(torch.tensor(s, dtype=torch.float32), torch.tensor(np.asarray(u), dtype=torch.float32), None).numpy().astype(float)
    return plant


def windows(train, L=100, nw=40):
    ws = [w for w in (p.iloc[i:i + L].reset_index(drop=True) for t in (TYPES if train == 'all mixed' else [train]) for p in I.loop_tables(2, t)
                      for i in range(0, len(p) - L + 1, L))]
    ws.sort(key=lambda w: -w.th.std())
    ws = ws[:nw]
    D = {c: np.array([w[c].values for w in ws]) for c in ('th', 'q', 'x', 'vx', 'M', 'Md', 'th_sp', 'x_sp', 'v_sp')}
    D['att'] = np.array([w['mode'].iloc[0] == 'att' for w in ws]); D['I2'] = np.array([w.I2.iloc[0] for w in ws])
    return D


def train_hybrid(D, c, loop, seed, lam, epochs=300, lr=3e-3):
    torch.manual_seed(seed)
    Y = np.stack([D[k] for k in H.COLS], 2); Yt = torch.tensor(Y, dtype=torch.float32)
    sc = torch.tensor(Y.reshape(-1, 4).std(0), dtype=torch.float32)
    net = ResidualNet()
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs, eta_min=lr / 20)
    Md = torch.tensor(D['Md'], dtype=torch.float32)
    hist = []
    for i in range(epochs):
        opt.zero_grad()
        pred = H.rollout(step_hybrid(net, c), Yt[:, 0], D, loop, torch)
        fit = (((pred - Yt) / sc) ** 2).mean()
        size = (net(Yt[:, :, 0].reshape(-1), Yt[:, :, 1].reshape(-1), Md.reshape(-1)) ** 2).mean() / 100      # keeps f small
        (fit + lam * size).backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step(); sched.step()
        hist.append(float(fit.detach()))
    return net, hist


def score(plant, train):
    rows = I.evaluate(2, plant, '', TYPES + H.VAL)
    out = {}
    for name, tests in (('new types', [t for t in TYPES if t != train]), ('validation', H.VAL)):
        for setup, key in (('in', 'loop'), ('direct', 'direct')):
            R = [r for r in rows if r['test'] in tests and r['setup'].startswith(setup)]
            out[f'{name} {key}'] = {k: float(np.mean([r[k] for r in R])) for k in ('VAF_pitch', 'VAF_x', 'rmse_pitch_deg_0.1s', 'rmse_pitch_deg_0.5s', 'rmse_pitch_deg_1.0s')}
    return out


def job(a):
    model, train, loop, seed, lam, epochs = a
    torch.set_num_threads(1); t = time.time()
    c = {**IND[train]['pitch'], **IND[train]['cart']}
    r = dict(model=model, train=train, trained='loop' if loop else 'M in', seed=seed, lam=lam)
    if model == 'solver':
        plant = I.series_solver(*H.split(c))
    else:
        net, h = train_hybrid(windows(train), c, loop, seed, lam, epochs)
        plant = plant_of(net, c)
        g = torch.linspace(-0.35, 0.35, 15)
        r.update(fit_first=h[0], fit_last=h[-1], f_pitch=net(g, 0 * g, 0 * g).tolist(), f_M=net(0 * g, 0 * g, g).tolist(), f_rate=net(0 * g, 10 * g, 0 * g).tolist())
    r.update(score(plant, train), secs=round(time.time() - t))
    return r


if __name__ == '__main__':
    J = [('solver', t, True, 0, 0, 0) for t in TYPES]
    for s in range(5):
        J += [('hybrid', t, loop, s, lam, 300) for t in TYPES for loop, lam in ((True, 0.0), (True, 0.1), (False, 0.1))]
    with Pool(4) as p, open('results_items_18_19/results_hybrid.jsonl', 'w') as f:
        for r in p.imap_unordered(job, J):
            f.write(json.dumps(r) + '\n'); f.flush()
    print('ALLDONE', len(J))
