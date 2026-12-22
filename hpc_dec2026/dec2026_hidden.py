# Hidden-state run (2026-12-22, item 17 redone): 2-DOF with the pitch never measured, and 1-DOF with the pitch rate never measured.
#   2-DOF  input M ('M in') or the setpoint with the known controller ('loop'); measured x + speed ('x only') or also the gyro
#          ('x + gyro'); translation equation with sin(theta). Forward = constants known, sys id = constants from the same data
#   1-DOF  the item 17 test of dec2026_fifth.py with the start loss that was missing there
# Run: python dec2026_hidden.py test|full <task> <ntasks>     seeds: NSEEDS (default 20); finished jobs are skipped
import glob, json, os, sys, time
from multiprocessing import Pool
MODE, TASK, NTASKS = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
QUICK = MODE == 'test'
sys.argv = [sys.argv[0]]
import numpy as np
import torch
import hidden_pitch_cloud as H
F, I, S = H.F, H.I, H.S
SEEDS = range(1 if QUICK else int(os.environ.get('NSEEDS', 20)))
PRE, ROLL, INV = (30, 3, 30) if QUICK else (5000, 2000, 20000)
NEV = 2 if QUICK else 60
TWO = ['x + gyro', 'x only']
ONE = ['solver (output error, start state estimated)', 'PINC (output-error constants)', 'PINC (learns its constants)', 'FNN']
if QUICK:
    F.H_EPOCHS = 3
_data, _ids = [], {}


def D():
    if not _data:
        _data.append(H.data())
    return _data[0]


def sys_id(case, loop, fixed=None):
    k = (case, loop, bool(fixed))
    if k not in _ids:
        _ids[k] = H.solver_id(D(), case, loop, fixed, nfev=NEV)
    return _ids[k]


def rows_1dof(model, seed):
    # as job_hidden in dec2026_fifth.py (that function trains with the default number of epochs)
    ws = F.hidden_windows(1)
    P, _ = F.solver_hidden(1, ws)
    if model == ONE[0]:
        plant, c = I.series_solver(P), P
    else:
        kw = dict(learn=True) if 'learns' in model else (dict(w_phys=0.0) if model == 'FNN' else {})
        net, c = F.train_hidden(1, ws, None if 'learns' in model else P, None, seed, epochs=F.H_EPOCHS, **kw)
        plant = I.series_net(net)
    val = [t for t in I.TESTS[1] if t.startswith('validation')]
    return [dict(r, constants=json.dumps(c)) for r in I.evaluate(1, plant, model, val)]


def rows_2dof(model, case, loop, seed):
    c, info = H.KNOWN, {}
    if model.startswith('solver'):
        if 'known constants' not in model:
            c, info = sys_id(case, loop, dict(kbar=H.KNOWN['kbar']) if 'kbar' in model else None)
        plant = I.series_solver(*H.split(c))
    elif model == 'inverse PINN':
        c = H.inverse_pinn(D(), case, loop, seed, INV)
        plant = I.series_solver(*H.split(c))
    else:
        if 'sys-id' in model:
            c, _ = sys_id(case, loop)
        net, c = H.train_net(D(), case, loop, seed, c, learn='learns' in model, w_phys=0.0 if model == 'FNN' else 1.0, epochs=ROLL, pre=PRE)
        plant = I.chain_net(net)
    return [dict(r, constants=json.dumps(c), **{k: v for k, v in info.items() if k == 'corr_mu_kbar'}) for r in I.evaluate(2, plant, model, H.VAL)]


def all_jobs():
    J = [dict(dof=1, model=m, case='angle only', loop=0, seed=s, cost=5) for m in ONE for s in ([-1] if m == ONE[0] else SEEDS)]
    J.append(dict(dof=2, model='solver (known constants)', case='-', loop=1, seed=-1, cost=1))
    for loop in (0, 1):
        for case in ['all measured'] + TWO:
            J.append(dict(dof=2, model='solver (sys id)', case=case, loop=loop, seed=-1, cost=5))
        J.append(dict(dof=2, model='solver (sys id, kbar known)', case='x only', loop=loop, seed=-1, cost=5))
        for case in TWO:
            for m in ('PINC (known constants)', 'PINC (sys-id constants)', 'PINC (learns its constants)', 'FNN', 'inverse PINN'):
                J += [dict(dof=2, model=m, case=case, loop=loop, seed=s, cost=8) for s in SEEDS]
    for j in J:
        j['id'] = '|'.join(['hidden2', str(j['dof']), j['model'], j['case'], 'loop' if j['loop'] else 'M in', str(j['seed'])])
    return J


def run_job(j):
    t0 = time.perf_counter()
    torch.set_num_threads(1)
    try:
        rows = rows_1dof(j['model'], max(j['seed'], 0)) if j['dof'] == 1 else rows_2dof(j['model'], j['case'], bool(j['loop']), max(j['seed'], 0))
    except Exception as e:
        import traceback
        return [dict(id='ERROR|' + j['id'], error=repr(e), trace=traceback.format_exc()[-1500:])]
    base = dict(id=j['id'], kind='hidden2', dof=j['dof'], case=j['case'], trained='loop' if j['loop'] else 'M in', seed=j['seed'], secs=round(time.perf_counter() - t0, 1))
    return [{**base, **{a: (round(float(b), 6) if isinstance(b, float) else b) for a, b in r.items()}} for r in rows]


if __name__ == '__main__':
    out = 'results_test_hidden' if QUICK else 'results_hidden'
    os.makedirs(out, exist_ok=True)
    done = set()
    for fn in glob.glob(f'{out}/*.jsonl'):
        for line in open(fn):
            try:
                done.add(json.loads(line)['id'])
            except Exception:
                pass
    jobs = sorted(all_jobs(), key=lambda j: -j['cost'])
    if TASK < 0:
        print(len(jobs), 'jobs | about', round(sum(j['cost'] for j in jobs) / 60), 'core-hours'); sys.exit()
    mine = [j for j in jobs[TASK::NTASKS] if j['id'] not in done]
    print('hidden task', TASK, ':', len(mine), 'jobs to run', flush=True)
    with Pool(int(os.environ.get('NCORES', 4))) as p, open(f'{out}/hidden_task_{TASK:03d}_{int(time.time())}.jsonl', 'w') as f:
        for rows in p.imap(run_job, mine):
            for r in rows:
                f.write(json.dumps(r) + '\n')
            f.flush()
            print(rows[0]['id'], rows[0].get('secs', rows[0].get('error')), flush=True)
    print('hidden task', TASK, 'done', flush=True)
