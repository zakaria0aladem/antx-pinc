"""Step 1 of the indirect study, done the ANT-X way (Panza 2021), on the 2-DOF attitude-doublet flights.

ANT-X models the 2-DOF rig as two blocks in series:
    pitch setpoint theta_sp --[closed attitude loop T_att]--> theta --[translation: v' = -cbar v - kbar theta]--> x
Here the closed attitude loop is built four ways and compared on the validation flight (attitude doublet 12.5 deg):
    A  ANT-X style: one 2nd-order + delay block from theta_sp to theta (constants wn, zeta, gain, delay fitted by output error)
    B  indirect grey box: our pitch equation + the controller identified from the logs, constants fitted with the loop closed
    C  direct constants in the closed loop: pitch constants from output error on M (as in the main study) + the same controller
    D  direct, no loop: pitch equation driven by the logged M (the main-study test, for reference)
Then theta from each is fed into the translation equation to predict x (5 s windows).
Train = D attitude doublets (5 flights), test = V5 attitude doublet (never trained on).
"""
import numpy as np
import pandas as pd
from scipy.optimize import least_squares

import dec2026_study as S

TRAIN, TEST = ['D attitude doublet'], ['V5 attitude doublet']
W = 250                                                     # 5 s windows (closed loop stays stable, so long windows are fair)


def tables(groups):
    # pitch pieces (u = M as sent, no delay: the controller output) and cart pieces of the same flights, same 50 Hz grid
    names = [n for g in groups for n in S.GROUPS[2][g]]
    out = []
    for n in names:
        for p, c in zip(S.pieces(2, 'pitch', n, 0.0), S.pieces(2, 'cart', n)):
            out.append(pd.DataFrame(dict(th=p.z.values, q=p.v.values, M=p.u.values, th_sp=p.th_sp.values, x=c.z.values, vx=c.v.values)))
    return out


def wins(tabs):
    return [w.reset_index(drop=True) for w in S.windows(tabs, W)]


# ---------------------------------------------------------------- controller from the logs
def fit_controller(tabs):
    # ANT-X default controller = P on attitude -> PID on pitch rate, so in one line:
    # M = Kp e - Kd q + Ki int(e) + Kth theta + Kde de/dt + Kdq dq/dt + M0   (e = theta_sp - theta), by linear least squares
    A, y = [], []
    for p in tabs:
        e = p.th_sp.values - p.th.values
        de, dq = np.r_[0, np.diff(e)] / S.DT, np.r_[0, np.diff(p.q.values)] / S.DT
        A.append(np.column_stack([e, -p.q.values, np.cumsum(e) * S.DT, p.th.values, de, dq, np.ones(len(e))]))
        y.append(p.M.values)
    A, y = np.vstack(A), np.concatenate(y)
    g, *_ = np.linalg.lstsq(A, y, rcond=None)
    return dict(zip(['Kp', 'Kd', 'Ki', 'Kth', 'Kde', 'Kdq', 'M0'], g)), S.vaf(y, A @ g)


# ---------------------------------------------------------------- the four attitude models (each returns predicted theta per window)
def run_tatt(ws, c):
    # A: theta'' = -2 zeta wn theta' - wn^2 theta + gain wn^2 theta_sp(t - delay)   (delay in whole 20 ms steps, fitted on a grid)
    out = []
    for w in ws:
        sp = np.r_[np.full(c['nd'], w.th_sp.values[0]), w.th_sp.values][:len(w)]
        z, v, Z = w.th.values[0], w.q.values[0], [w.th.values[0]]
        acc = lambda z, v, u, wn, ze, gain, nd: -2 * ze * wn * v - wn ** 2 * z + gain * wn ** 2 * u
        for k in range(len(w) - 1):
            z, v = S.solver_step(z, v, sp[k], acc, c)
            Z.append(z)
        out.append(np.array(Z))
    return out


def run_loop(ws, c, g):
    # B / C: pitch equation + identified controller; M reaches the motors one step (20 ms) later
    out = []
    for w in ws:
        z, v = w.th.values[0], w.q.values[0]
        e0 = w.th_sp.values[0] - z
        ie = (w.M.values[0] - g['Kp'] * e0 + g['Kd'] * v - g['Kth'] * z - g['M0']) / g['Ki']   # start integral so M matches the log
        m_prev, e_prev, v_prev, Z = w.M.values[0], e0, v, [z]
        for k in range(len(w) - 1):
            e = w.th_sp.values[k] - z
            ie += e * S.DT
            m = (g['Kp'] * e - g['Kd'] * v + g['Ki'] * ie + g['Kth'] * z + g['Kde'] * (e - e_prev) / S.DT
                 + g['Kdq'] * (v - v_prev) / S.DT + g['M0'])
            e_prev, v_prev = e, v
            z, v = S.solver_step(z, v, m_prev, S.accel_pitch, c)
            m_prev = m
            Z.append(z)
        out.append(np.array(Z))
    return out


def run_direct(ws, c):
    # D: pitch equation driven by the logged M (delayed 20 ms), no controller
    out = []
    for w in ws:
        u = np.r_[w.M.values[0], w.M.values[:-1]]
        z, v, Z = w.th.values[0], w.q.values[0], [w.th.values[0]]
        for k in range(len(w) - 1):
            z, v = S.solver_step(z, v, u[k], S.accel_pitch, c)
            Z.append(z)
        out.append(np.array(Z))
    return out


def run_x(ws, th_pred, c):
    # translation: v' = -cbar v - kbar (theta - thb) - Fc tanh(v / 0.01), x' = v, driven by a theta signal (measured or predicted)
    out = []
    for w, th in zip(ws, th_pred):
        z, v, Z = w.x.values[0], w.vx.values[0], [w.x.values[0]]
        for k in range(len(w) - 1):
            z, v = S.solver_step(z, v, th[k], S.accel_cart, c)
            Z.append(z)
        out.append(np.array(Z))
    return out


def fit(errors, x0, lo, hi):
    return least_squares(errors, x0, bounds=(lo, hi)).x


def main():
    tr, te = tables(TRAIN), tables(TEST)
    wtr, wte = wins(tr), wins(te)
    meas = lambda ws, col: np.concatenate([w[col].values for w in ws])
    g, ctrl_vaf = fit_controller(tr)

    # A: ANT-X style closed-loop attitude block; delay chosen on a grid 0..5 steps (0..100 ms)
    best = None
    for nd in range(6):
        r = least_squares(lambda x: np.concatenate(run_tatt(wtr, dict(wn=x[0], ze=x[1], gain=x[2], nd=nd))) - meas(wtr, 'th'),
                          [8.0, 0.7, 1.0], bounds=([0.5, 0.05, 0.2], [60, 3, 3]))
        if best is None or r.cost < best[0]:
            best = (r.cost, dict(wn=r.x[0], ze=r.x[1], gain=r.x[2], nd=nd))
    tatt = best[1]

    keys = S.KEYS['pitch']
    lo, hi = [S.LOW[k] for k in keys], [S.HIGH[k] for k in keys]
    start = [S.START[k] for k in keys]
    # B: indirect (loop closed during the fit)
    ind = dict(zip(keys, fit(lambda x: np.concatenate(run_loop(wtr, dict(zip(keys, x)), g)) - meas(wtr, 'th'), start, lo, hi)))
    # C/D: direct output error on M (1 s windows, as in the main study)
    w1 = [w.reset_index(drop=True) for w in S.windows(tr, 50)]
    dire = dict(zip(keys, fit(lambda x: np.concatenate(run_direct(w1, dict(zip(keys, x)))) - meas(w1, 'th'), start, lo, hi)))

    # translation constants from measured theta -> x on the same training flights (ANT-X: kbar, cbar from attitude doublets)
    ck = S.KEYS['cart']
    cart = dict(zip(ck, fit(lambda x: np.concatenate(run_x(wtr, [w.th.values for w in wtr], dict(zip(ck, x)))) - meas(wtr, 'x'),
                            [S.START[k] for k in ck], [S.LOW[k] for k in ck], [S.HIGH[k] for k in ck])))
    antx_cart = dict(kbar=4.748, cbar=1.168, Fc=0.0, thb=0.0)  # ANT-X greyest constants (Panza 2021)

    models = {'A ANT-X style block (setpoint -> pitch)': lambda ws: run_tatt(ws, tatt),
              'B indirect: our equation + controller, fitted in the loop': lambda ws: run_loop(ws, ind, g),
              'C direct constants put in the loop with the controller': lambda ws: run_loop(ws, dire, g),
              'D direct, no loop (logged M in), main-study test': lambda ws: run_direct(ws, dire)}
    rows = []
    for split, ws in [('train (attitude doublets)', wtr), ('validation (attitude doublet 12.5 deg)', wte)]:
        y_th, y_x = meas(ws, 'th'), meas(ws, 'x')
        x_meas_th = run_x(ws, [w.th.values for w in ws], cart)
        rows.append(dict(split=split, model='x from MEASURED pitch (our cart constants)', VAF_pitch=np.nan,
                         VAF_x=S.vaf(y_x, np.concatenate(x_meas_th))))
        rows.append(dict(split=split, model='x from MEASURED pitch (ANT-X kbar, cbar)', VAF_pitch=np.nan,
                         VAF_x=S.vaf(y_x, np.concatenate(run_x(ws, [w.th.values for w in ws], antx_cart)))))
        for name, f in models.items():
            th = f(ws)
            rows.append(dict(split=split, model=name, VAF_pitch=S.vaf(y_th, np.concatenate(th)),
                             VAF_x=S.vaf(y_x, np.concatenate(run_x(ws, th, cart))),
                             RMSE_pitch_deg=np.degrees(np.sqrt(np.mean((y_th - np.concatenate(th)) ** 2)))))
    res = pd.DataFrame(rows)
    consts = pd.DataFrame([dict(block='controller (from logs)', **{k: round(float(v), 4) for k, v in g.items()}, fit_VAF=round(ctrl_vaf, 1)),
                           dict(block='A ANT-X style T_att', wn=tatt['wn'], zeta=tatt['ze'], gain=tatt['gain'], delay_ms=20 * tatt['nd']),
                           dict(block='B indirect pitch constants', **ind),
                           dict(block='C/D direct pitch constants', **dire),
                           dict(block='translation (ours)', **cart),
                           dict(block='translation (ANT-X greyest)', **antx_cart)])
    res.to_csv('results/indirect_antx_scores.csv', index=False)
    consts.to_csv('results/indirect_antx_constants.csv', index=False)
    pd.set_option('display.width', 200)
    print(consts.round(3).to_string(index=False))
    print(res.round(1).to_string(index=False))


if __name__ == '__main__':
    main()
