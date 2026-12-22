# Quick cloud test (2026-12-22): 2-DOF with the pitch hidden. Measured: x (and its speed) only, or x + gyro (pitch rate).
# Input: the logged M ('M in'), or the setpoint with the known controller in the loop ('loop').
#   sys id   = constants found from the limited measurements (solver output error, inverse PINN, PINC learns)
#   forward  = constants known (indirect fit with every signal); only the network is trained on the limited measurements
# Training windows: the 60 busiest 2 s windows of the training flights; the hidden start of every window is estimated.
# Every model is then scored on the validation flights in the loop, from the measured start state (as in the other tables).
# Unlike dec2026_fifth.py (hidden), the PINC here has the start loss: the output after 0 s must be the input state.
import json, sys, time
import numpy as np, torch
from scipy.optimize import least_squares
sys.argv = [sys.argv[0], 'full'] + sys.argv[1:]
import dec2026_fifth as F
I, S, N = F.I, F.S, F.N
KP, KC, DT, LIM = F.KP, F.KC, F.DT, F.LIMITS
KEYS = KP + KC

# translation with the thrust projected as on the board: x'' = -kbar sin(theta - thb) - cbar x' - friction (the main study uses theta itself)
S.accel_cart = lambda z, v, u, kbar=0.0, cbar=0.0, Fc=0.0, thb=0.0: -cbar * v - kbar * np.sin(u - thb) - Fc * np.tanh(v / 0.01)
S.accel_cart_torch = lambda z, v, u, kbar=0.0, cbar=0.0, Fc=0.0, thb=0.0: -cbar * v - kbar * torch.sin(u - thb) - Fc * torch.tanh(v / 0.01)
KNOWN = dict(k=44.315, cd=0.0, mu=207.70, b=0.597, kbar=3.4387, cbar=0.3721, Fc=0.10287, thb=0.004125)   # indirect, all signals, all mixed
CASES = {'all measured': ['th', 'q', 'x', 'vx'], 'x + gyro': ['q', 'x', 'vx'], 'x only': ['x', 'vx']}
COLS = ['th', 'q', 'x', 'vx']
VAL = [t for t in I.TESTS[2] if t.startswith('validation')]
split = lambda c: ({k: c[k] for k in KP}, {k: c[k] for k in KC})


def data(L=100, nw=60):
    ws = [w for w in (p.iloc[i:i + L].reset_index(drop=True) for p in I.train_tables(2, 'all mixed') for i in range(0, len(p) - L + 1, L))]
    ws.sort(key=lambda w: -w.x.std())
    ws = ws[:nw]
    col = lambda c: np.array([w[c].values for w in ws])
    D = {c: col(c) for c in ('th', 'q', 'x', 'vx', 'M', 'Md', 'th_sp', 'x_sp', 'v_sp')}
    D['att'] = np.array([w['mode'].iloc[0] == 'att' for w in ws])
    D['I2'] = np.array([w.I2.iloc[0] for w in ws])                   # position-loop integral: made of x and v only
    D['ws'] = ws
    return D


def ctrl_start(D, xp):
    # controller of every window (attitude or position mode) as arrays
    a, p = I.controller(2, 'att'), I.controller(2, 'pos')
    g = {k: np.where(D['att'], a['G'][k], p['G'][k]) for k in I.CODE}
    g['Mmax'] = np.where(D['att'], a['Mmax'], p['Mmax'])
    return g if xp is np else {k: torch.tensor(v, dtype=torch.float32) for k, v in g.items()}


def rollout(step, s0, D, loop, xp=np):
    # free run of all windows; step(s, u, ub) -> next state; loop: M from the controller on the simulated states
    T = (lambda a: a) if xp is np else (lambda a: torch.tensor(np.asarray(a), dtype=torch.float32))
    L = D['x'].shape[1]
    s, out = s0, [s0]
    if not loop:
        U = T(D['Md'])
        for k in range(L - 1):
            s = step(s, U[:, k], U[:, max(k - 1, 0)])
            out.append(s)
        return (np if xp is np else torch).stack(out, 1)
    g, at = ctrl_start(D, xp), D['att'] if xp is np else torch.tensor(D['att'])
    clip = (lambda a, m: np.clip(a, -m, m)) if xp is np else (lambda a, m: torch.maximum(torch.minimum(a, m if torch.is_tensor(m) else torch.tensor(float(m))), -(m if torch.is_tensor(m) else torch.tensor(float(m)))))
    where = np.where if xp is np else torch.where
    atan = np.arctan if xp is np else torch.atan
    thsp, xsp, vsp, M0, I2 = T(D['th_sp']), T(D['x_sp']), T(D['v_sp']), T(D['M'][:, 0]), T(D['I2'])
    I1, e_prev, m1, m2 = None, None, M0, M0
    for k in range(L - 1):
        ev = clip(g['Kx'] * (xsp[:, k] - s[:, 2]) + vsp[:, k], 3.5) - s[:, 3]
        I2 = I2 + ev * DT
        ths = where(at, thsp[:, k], g['th0'] - atan(clip(g['Kv'] * ev + g['Kiv'] * I2, 14.1) / 3.525))
        e = clip(g['Ka'] * (ths - s[:, 0]), float(np.radians(600))) - s[:, 1]
        if I1 is None:                                             # integral start: the controller's first M is the logged M
            I1, e_prev = (M0 - g['Kp'] * e) / g['Ki'], e
        else:
            I1 = I1 + e * DT
        m = clip(g['Kp'] * e + g['Ki'] * I1 + g['Kd'] * (e - e_prev) / DT, g['Mmax'])
        e_prev = e
        s = step(s, m1, m2)                                        # M felt one step (20 ms) later
        m2, m1 = m1, m
        out.append(s)
    return (np if xp is np else torch).stack(out, 1)


def solver_step(c):
    P, C = split(c)
    plant = I.series_solver(P, C)
    return lambda s, u, ub: I.clip4(plant(s, u, ub, s[:, 0]))


# ---------------------------------------------------------------- solver sys id
def solver_id(D, case, loop, fixed=None, start=None, nfev=40):
    # output error; the start pitch (and rate) of every window is estimated. Jacobian: windows do not affect each other, so
    # the start states of all windows are moved in one run
    meas = CASES[case]
    fixed = fixed or {}
    keys = [k for k in KEYS if k not in fixed]
    hid = [j for j in (0, 1) if COLS[j] not in meas]
    Y = np.stack([D[c] for c in COLS], 2)
    j_m = [COLS.index(c) for c in meas]
    sc = Y.reshape(-1, 4).std(0)
    nw, nk = len(Y), len(keys)
    q0 = np.zeros(nw)

    def res(a):
        c = {**fixed, **dict(zip(keys, a[:nk]))}
        s0 = Y[:, 0].copy()
        for i, j in enumerate(hid):
            s0[:, j] = a[nk + i * nw:nk + (i + 1) * nw]
        return ((rollout(solver_step(c), s0, D, loop) - Y)[:, :, j_m] / sc[j_m])          # (windows, steps, signals)

    def jac(a):
        r0 = res(a)
        J = np.zeros((r0.size, len(a)))
        for i in range(nk):
            h = 1e-4 * max(abs(a[i]), 0.01); b = a.copy(); b[i] += h if a[i] + h < hi[i] else -h
            J[:, i] = ((res(b) - r0) / (b[i] - a[i])).ravel()
        n1 = r0[0].size
        for i in range(len(hid)):
            b = a.copy(); b[nk + i * nw:nk + (i + 1) * nw] += 1e-5
            d = ((res(b) - r0) / 1e-5).reshape(nw, n1)
            for w in range(nw):
                J[w * n1:(w + 1) * n1, nk + i * nw + w] = d[w]
        return J

    lo, hi = I.bounds(keys)
    st = start or S.START
    a0 = np.r_[np.clip([st[k] for k in keys], np.array(lo) + 1e-6, hi), np.zeros(nw * len(hid))]
    lo, hi = np.r_[lo, np.repeat([[-0.8, -10.0][j] for j in hid], nw)], np.r_[hi, np.repeat([[0.8, 10.0][j] for j in hid], nw)]
    r = least_squares(lambda a: res(a).ravel(), a0, jac=jac, bounds=(lo, hi), x_scale='jac', max_nfev=nfev)
    H = np.linalg.pinv(r.jac.T @ r.jac)[:nk, :nk] * 2 * r.cost / (r.fun.size - len(a0))
    sd = np.sqrt(np.maximum(np.diag(H), 0))
    corr = H[keys.index('mu'), keys.index('kbar')] / (sd[keys.index('mu')] * sd[keys.index('kbar')] + 1e-12) if 'kbar' in keys else np.nan
    c = {**fixed, **dict(zip(keys, map(float, r.x[:nk])))}
    return c, dict(cost=float(r.cost), nfev=int(r.nfev), sd=dict(zip(keys, map(float, sd))), corr_mu_kbar=float(corr))


# ---------------------------------------------------------------- inverse PINN sys id (one network t -> pitch, x per window)
def inverse_pinn(D, case, loop, seed, steps, windows=3, w_data=S.W_DATA):
    # the constants are shared by the windows; pitch never given; gyro = data on d(pitch)/dt
    torch.manual_seed(seed)
    L = D['x'].shape[1]
    T = lambda a: torch.tensor(a, dtype=torch.float32)
    t = torch.arange(L, dtype=torch.float32).view(-1, 1) * DT
    nets = [S.TimeNet(float(t[-1]), S.SCALE, outputs=2) for _ in range(windows)]
    hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(max(S.START[k], 1e-3)) if k in S.POSITIVE else S.START[k]))) for k in KEYS}
    now = lambda: {k: (p.exp() if k in S.POSITIVE else p) for k, p in hat.items()}
    opt = torch.optim.Adam([p for n in nets for p in n.parameters()] + list(hat.values()), lr=1e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=1e-3 / 20)
    ctr = [(I.controller(2, 'att' if D['att'][w] else 'pos'), 'att' if D['att'][w] else 'pos') for w in range(windows)]
    for _ in range(steps):
        opt.zero_grad()
        c = now(); P, C = split(c); loss = 0.0
        for w in range(windows):
            tp = t.clone().requires_grad_(True)
            o = nets[w](tp); th = o[:, :1]; x = o[:, 1:2] + float(D['x'][w, 0])
            q, v = S.derivative(th, tp), S.derivative(o[:, 1:2], tp)
            qd, vd = S.derivative(q, tp), S.derivative(v, tp)
            if loop:
                (Cc, mode), W_ = ctr[w], D['ws'][w].copy()
                G = Cc['G']
                W_['I1'], W_['e_prev'] = 0.0, 0.0
                M = ctrl_torch0(G, mode, W_, th, q, x, v, Cc['Mmax'], float(D['M'][w, 0]))
                M = torch.cat([T(D['M'][w, :1]).view(1, 1), M[:-1]], 0)
            else:
                M = T(D['Md'][w]).view(-1, 1)
            phys = (((qd - S.accel_pitch(th, q, M, **P)) / S.SCALE) ** 2).mean() + (((vd - S.accel_cart_torch(x, v, th, **C)) / S.SCALE) ** 2).mean()
            d = (((x - T(D['x'][w]).view(-1, 1)) / S.SCALE) ** 2).mean()
            if 'q' in CASES[case]:
                d = d + (((q - T(D['q'][w]).view(-1, 1)) / (4 * S.SCALE)) ** 2).mean()
            if 'th' in CASES[case]:
                d = d + (((th - T(D['th'][w]).view(-1, 1)) / S.SCALE) ** 2).mean()
            loss = loss + (phys + w_data * d) / windows
        loss.backward(); opt.step(); sched.step()
    return {k: float(p.detach()) for k, p in now().items()}


def ctrl_torch0(G, mode, w, th, q, x, v, Mmax, M0):
    # N.ctrl_torch with the integral started so that the first M is the logged one (no measured pitch used)
    T = lambda c: torch.tensor(w[c].values, dtype=torch.float32).view(-1, 1)
    if mode == 'att':
        ths = T('th_sp')
    else:
        ev = torch.clamp(G['Kx'] * (T('x_sp') - x) + T('v_sp'), -3.5, 3.5) - v
        ths = G['th0'] - torch.atan(torch.clamp(G['Kv'] * ev + G['Kiv'] * (float(w.I2.iloc[0]) + torch.cumsum(ev, 0) * DT), -14.1, 14.1) / 3.525)
    e = torch.clamp(G['Ka'] * (ths - th), -np.radians(600), np.radians(600)) - q
    I1 = (M0 - G['Kp'] * e[:1]) / G['Ki'] + torch.cumsum(e, 0) * DT - e[:1] * DT
    return torch.clamp(G['Kp'] * e + G['Ki'] * I1 + G['Kd'] * torch.cat([0 * e[:1], e[1:] - e[:-1]], 0) / DT, -Mmax, Mmax)


# ---------------------------------------------------------------- PINC / FNN, trained by free runs over the windows
def train_net(D, case, loop, seed, consts=None, learn=False, w_phys=1.0, epochs=1500, pre=1500, lr=1e-3, n_phys=1000, start_loss=True):
    # pre = first epochs with physics + start loss only (PINC); then + data loss on the measured signals
    torch.manual_seed(seed); rng = np.random.default_rng(seed)
    meas = CASES[case]; j_m = [COLS.index(c) for c in meas]
    Y = np.stack([D[c] for c in COLS], 2)
    Yt = torch.tensor(Y, dtype=torch.float32)
    lp, lc = LIM['pitch'], LIM['cart']
    # scales: measured signals from the data, hidden ones from the system limits (their data is never looked at)
    lim = np.array([lp['z'], lp['v'], lc['z'], lc['v']])
    sd = np.array([Y[:, :, j].std() if j in j_m else lim[j] / 6 for j in range(4)])
    ch = np.array([np.diff(Y[:, :, j], axis=1).std() if j in j_m else [lp['v'] / 6 * DT, 0.4][j] for j in range(4)])
    us = float(D['Md'].std())
    net = S.ChainNet(torch.zeros(6), torch.tensor(np.r_[sd, us, us], dtype=torch.float32), torch.tensor(ch, dtype=torch.float32))
    sc = torch.tensor(Y.reshape(-1, 4).std(0)[j_m], dtype=torch.float32)
    h0 = torch.nn.Parameter(torch.zeros(len(Y), 2))
    hat = {k: torch.nn.Parameter(torch.tensor(float(np.log(max(S.START[k], 1e-3)) if k in S.POSITIVE else S.START[k]))) for k in KEYS} if learn else {}
    now = lambda: {k: (p.exp() if k in S.POSITIVE else p) for k, p in hat.items()} if learn else consts
    groups = [dict(params=list(net.parameters()), lr=lr), dict(params=[h0], lr=5 * lr)] + ([dict(params=list(hat.values()), lr=5 * lr)] if learn else [])
    opt = torch.optim.Adam(groups)
    if w_phys == 0:
        pre = 0
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, epochs + pre, eta_min=lr / 20)
    hid0 = [j for j in (0, 1) if j not in j_m]
    for i in range(epochs + pre):
        opt.zero_grad(); loss = torch.tensor(0.0)
        if w_phys > 0:
            P, C = split(now())
            s0 = torch.tensor(rng.uniform(-lim, lim, (n_phys, 4)), dtype=torch.float32)
            half = n_phys // 2                                     # half of the points at normal flight size, half over the limits
            s0[:half] = torch.tensor(rng.normal(0, 1, (half, 4)) * lim / 6, dtype=torch.float32)
            uu = torch.tensor(rng.uniform(-lp['u'], lp['u'], (n_phys, 2)), dtype=torch.float32)
            dt = torch.tensor(rng.uniform(0, DT, n_phys), dtype=torch.float32).view(-1, 1).requires_grad_(True)
            s = net(s0, uu[:, :1], uu[:, 1:], dt)
            ds = torch.cat([S.derivative(s[:, j:j + 1], dt) for j in range(4)], 1)
            th, q, x, v, aq, av = S.accel_chain(s, uu[:, 0], P, C, torch)
            loss = loss + w_phys * (((ds - torch.stack([q, aq, v, av], 1)) * DT / net.change) ** 2).sum(1).mean()
            if start_loss:
                loss = loss + (((net(s0, uu[:, :1], uu[:, 1:], torch.zeros_like(dt)) - s0) / net.change) ** 2).sum(1).mean()
        if i >= pre:
            s0 = torch.cat([h0[:, j:j + 1] * (1.0 if j == 0 else 5.0) if j in hid0 else Yt[:, 0, j:j + 1] for j in range(4)], 1)
            f = lambda s, u, ub: torch.clamp(net(s, u.view(-1, 1), ub.view(-1, 1), torch.full((len(s), 1), DT)), -30, 30)
            pred = rollout(f, s0, D, loop, torch)
            loss = loss + (((pred[:, :, j_m] - Yt[:, :, j_m]) / sc) ** 2).mean() * len(j_m)
        if not torch.isfinite(loss):
            break
        loss.backward()
        torch.nn.utils.clip_grad_norm_([p for g in groups for p in g['params']], 5.0)
        opt.step(); sched.step()
    return net, ({k: float(p.detach()) for k, p in now().items()} if learn else consts)


def score(plant):
    rows = [r for r in I.evaluate(2, plant, '', VAL) if r['setup'].startswith('in')]
    return dict(pitch=float(np.mean([r['VAF_pitch'] for r in rows])), x=float(np.mean([r['VAF_x'] for r in rows])),
                **{f'pitch {r["test"][11:]}': r['VAF_pitch'] for r in rows})


# ---------------------------------------------------------------- the cloud run: 3 seeds (inverse PINN 2), 600 epochs of free runs
def job(a):
    kind, case, loop, seed, D = a
    torch.set_num_threads(1); t = time.time()
    r = dict(kind=kind, case=case, input='loop' if loop else 'M in', seed=seed)
    try:
        kw = dict(epochs=600, pre=1500)
        if kind.startswith('solver'):
            c, i = solver_id(D, case, loop, dict(kbar=KNOWN['kbar']) if 'kbar' in kind else None)
            r.update(c=c, corr=i['corr_mu_kbar'], sd=i['sd'], **score(I.series_solver(*split(c))))
        elif kind == 'inverse PINN':
            c = inverse_pinn(D, case, loop, seed, 6000)
            r.update(c=c, **score(I.series_solver(*split(c))))
        else:
            c = KNOWN
            if kind == 'PINC (sys-id constants)':
                c, _ = solver_id(D, case, loop)
            net, c = train_net(D, case, loop, seed, c, learn=kind == 'PINC (learns)', w_phys=0.0 if kind == 'FNN' else 1.0,
                               start_loss='no start loss' not in kind, **kw)
            r.update(c=None if kind == 'FNN' else c, **score(I.chain_net(net)))
    except Exception as e:
        r['error'] = repr(e)
    r['secs'] = round(time.time() - t)
    return r


if __name__ == '__main__':
    from multiprocessing import Pool
    torch.set_num_threads(1)
    D = data()
    two = ['x + gyro', 'x only']
    J = [('solver', c, l, 0, D) for l in (True, False) for c in CASES] + [('solver, kbar known', 'x only', l, 0, D) for l in (True, False)]
    for s in range(3):
        J += [(k, c, True, s, D) for k in ('PINC (known constants)', 'PINC (learns)', 'FNN') for c in two]
    J += [('PINC (known constants), no start loss', c, True, 0, D) for c in two]
    J += [('inverse PINN', c, l, s, D) for s in range(2) for l in (True, False) for c in two]
    for s in range(3):
        J += [(k, c, False, s, D) for k in ('PINC (known constants)', 'PINC (learns)', 'FNN') for c in two]
    J += [('PINC (sys-id constants)', c, True, s, D) for s in range(3) for c in two]
    with Pool(4) as p, open('results_hidden_pitch/results.jsonl', 'w') as f:
        for r in p.imap_unordered(job, J):
            f.write(json.dumps(r) + '\n'); f.flush()
            print(r['kind'], r['case'], r['input'], r['seed'], r.get('error', ''), 'pitch %.0f x %.0f' % (r.get('pitch', -1), r.get('x', -1)), r['secs'], flush=True)
    print('ALLDONE')
