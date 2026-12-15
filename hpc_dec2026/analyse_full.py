# Tables and figures for the full study:  python analyse_full.py dec2026_results.csv  ->  full_results.md + figures_full/*.png
import sys, os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
sys.argv = [sys.argv[0], 'full'] + sys.argv[1:]
import dec2026_study as S

path = sys.argv[2] if len(sys.argv) > 2 else 'dec2026_results.csv'
R = pd.read_csv(path, low_memory=False)
os.makedirs('figures_full', exist_ok=True)
errors = R[R.id.astype(str).str.startswith('ERROR')]
R = R[~R.id.astype(str).str.startswith('ERROR')].copy()
R['setting'] = R['setting'].fillna('')
R['kind'] = R['kind'].fillna('')
CASES = [(1, 'pitch', '1-DOF pitch'), (2, 'pitch', '2-DOF pitch'), (2, 'cart', '2-DOF cart')]
CONST = ['k', 'cd', 'mu', 'b', 'kbar', 'cbar', 'Fc', 'thb']
out = []


def seen(dof, train, test):
    # True when the test group was in the training data (not a fair test)
    try:
        return test in S.train_groups(int(dof), train)
    except Exception:
        return False


def where(r):
    t = str(r.test)
    if t.startswith('V'):
        return 'V flights'
    if t.startswith('old'):
        return 'old held-out'
    return 'trained on' if seen(r.dof, r.train, t) else 'other input types'


has_test = R.test.notna()
R.loc[has_test, 'where'] = R[has_test].apply(where, axis=1)


def summary(df, by, col='VAF', where_=('other input types', 'V flights')):
    # mean over test groups per seed, then mean ± std over seeds
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        for w in where_:
            per_seed = g[g['where'] == w].groupby('seed')[col].mean()
            row[w] = (per_seed.mean(), per_seed.std() if len(per_seed) > 1 else np.nan, len(per_seed))
        rows.append(row)
    return rows


fmt = lambda t: '' if t is None or (isinstance(t, tuple) and np.isnan(t[0])) else (f'{t[0]:.0f}' + (f' ± {t[1]:.0f}' if not np.isnan(t[1]) else ''))


def table(rows, cols, title, note=''):
    global out
    out += [f'### {title}', ''] + ([note, ''] if note else [])
    out += ['| ' + ' | '.join(cols) + ' |', '|---' * len(cols) + '|']
    for r in rows:
        out.append('| ' + ' | '.join(fmt(r[c]) if isinstance(r.get(c), tuple) else ('' if r.get(c) is None else str(r.get(c))) for c in cols) + ' |')
    out.append('')


def consts(df, by):
    # constants mean ± spread (std as % of the mean) over seeds
    rows = []
    for key, g in df.groupby(by, sort=False):
        key = key if isinstance(key, tuple) else (key,)
        row = dict(zip(by, key))
        g = g.drop_duplicates('seed')
        for k in CONST:
            if k in g and g[k].notna().any():
                m, s = g[k].mean(), g[k].std()
                row[k] = f'{m:.3g}' + (f' ({100 * s / abs(m):.0f}%)' if len(g) > 1 and m != 0 and not np.isnan(s) else '')
        rows.append(row)
    return rows


out += ['# Dec 2026 full study: results', '',
        f'{R.id.nunique()} jobs, {len(R)} rows. Failed jobs: {errors.id.nunique()}.', '',
        'Scores: free-run VAF % (100 = perfect). Pitch 1 s windows, cart 5 s windows, each started from the measured state.',
        '"other input types" = test groups of an input type the model was NOT trained on (new inputs).',
        '"V flights" = validation flights V1-V7, never used for training. Networks: mean ± std over the 20 seeds.',
        'Constants: mean (spread over seeds as % of the mean).', '']

# ------------------------------------------------------------------ 1. main comparison (every model, full equation, data size 1)
MAIN = ['output error', 'equation error', 'M1 ANT-X constants', 'inverse PINN (equation)', 'plain NN',
        'PINC (output-error constants)', 'PINC (inverse-PINN constants)', 'PINC (learns its constants)']
NICK = {'inverse PINN (equation)': 'M4 inverse-PINN constants in the equation', 'PINC (inverse-PINN constants)': 'M2 PINC (inverse-PINN constants)',
        'PINC (learns its constants)': 'M3 PINC (learns its constants)', 'M1 ANT-X constants': 'M1 ANT-X constants'}
main = R[((R.kind == 'net') | (R.kind.isin(['grid_classical', 'grid_inverse', 'grid_learn']) & R.setting.isin([S.DEFAULT_LEVEL, 'cart']) & (R['size'] == 1)))
         & R.model.isin(MAIN)]
out += ['## 1. Main comparison: train on one input type, test on the others and on V1-V7', '']
fig, axes = plt.subplots(1, 3, figsize=(16, 4))
for ax, (dof, part, title) in zip(axes, CASES):
    T = main[(main.dof == dof) & (main.part == part) & main.train.isin(S.MAIN_SETS[dof])]
    if T.empty:
        continue
    trains = [t for t in S.MAIN_SETS[dof] if t in set(T.train)]
    for w in ['other input types', 'V flights']:
        rows = []
        for m in MAIN:
            M = T[T.model == m]
            if M.empty:
                continue
            row = {'model': NICK.get(m, m)}
            for tr in trains:
                row[tr] = summary(M[M.train == tr], ['model'], where_=(w,))[0][w] if not M[M.train == tr].empty else None
            rows.append(row)
        table(rows, ['model'] + trains, f'{title}: VAF on {w}, per training input')
    for col, lab in [('VAF_long', 'long rollout VAF (pitch 5 s windows, cart whole pieces)')]:
        rows = [{**summary(T[T.model == m], ['model'], col)[0], 'model': NICK.get(m, m)} for m in MAIN if not T[T.model == m].empty]
        table(rows, ['model', 'other input types', 'V flights'], f'{title}: {lab}, averaged over training inputs')
    # horizon on V, trained on all mixed
    hc = [c for c in R.columns if c.startswith('rmse_')]
    V = T[(T.train == 'all mixed') & (T['where'] == 'V flights')]
    rows = []
    for m in MAIN:
        M = V[V.model == m]
        if not M.empty:
            ps = M.groupby('seed')[hc].mean()
            rows.append(dict(model=NICK.get(m, m), **{c[5:]: f'{ps[c].mean():.2f}' for c in hc}))
    table(rows, ['model'] + [c[5:] for c in hc], f'{title}: RMSE ({"deg" if part == "pitch" else "cm"}) after a horizon, V flights, trained on all mixed')
    # figure: mean VAF on other input types per model (averaged over single-type training sets)
    single = [t for t in trains if 'mixed' not in t]
    vals = []
    for m in MAIN:
        M = T[(T.model == m) & T.train.isin(single) & (T['where'] == 'other input types')]
        if M.empty:
            continue
        ps = M.groupby('seed').VAF.mean()
        vals.append((NICK.get(m, m).replace(' in the equation', ''), ps.mean(), ps.std() if len(ps) > 1 else 0))
    ax.barh([v[0] for v in vals], [v[1] for v in vals], xerr=[v[2] for v in vals], color='tab:blue', capsize=2)
    ax.set_xlim(0, 100); ax.set_title(f'{title}\nVAF on input types not trained on', fontsize=9); ax.tick_params(labelsize=7)
plt.tight_layout(); plt.savefig('figures_full/main_new_inputs.png', dpi=150); plt.close()
out += ['![main](figures_full/main_new_inputs.png)', '']
rows = consts(main[main.train == 'all mixed'], ['dof', 'part', 'model'])
table(rows, ['dof', 'part', 'model'] + CONST, 'Constants found from the all-mixed flights')

# ------------------------------------------------------------------ 2. Part 1: equation levels (1-DOF)
G = R[(R.dof == 1) & R.kind.isin(['grid_classical', 'grid_inverse', 'grid_learn']) & R.setting.isin(list(S.LEVELS)[:8]) & (R['size'] == 1)
      & R.train.isin(S.MAIN_SETS[1]) & R.model.isin(['output error', 'equation error', 'transient-response analysis (hand)', 'inverse PINN (equation)', 'PINC (learns its constants)'])]
out += ['## 2. Part 1 (1-DOF): equation levels x training input x method', '']
for w in ['V flights', 'other input types']:
    rows = []
    for (lv, m), g in G.groupby(['setting', 'model'], sort=True):
        row = dict(level=lv, model=m)
        for tr in S.MAIN_SETS[1]:
            gg = g[g.train == tr]
            row[tr] = summary(gg, ['model'], where_=(w,))[0][w] if not gg.empty else None
        rows.append(row)
    table(rows, ['level', 'model'] + S.MAIN_SETS[1], f'VAF on {w}')
table(consts(G[G.train == 'all mixed'], ['setting', 'model']), ['setting', 'model', 'k', 'cd', 'mu', 'b'], 'Constants per level (all mixed)')
table(consts(G[G.setting == S.DEFAULT_LEVEL], ['train', 'model']), ['train', 'model', 'k', 'cd', 'mu', 'b'], 'Constants per training input (full equation): does the input type change the constants?')

# ------------------------------------------------------------------ 3. data size
D = R[(R.dof == 1) & R.kind.isin(['grid_classical', 'grid_inverse', 'grid_learn']) & (R.setting == S.DEFAULT_LEVEL) & R.train.isin(S.MAIN_SETS[1])]
rows = []
for (tr, m), g in D.groupby(['train', 'model'], sort=False):
    row = dict(train=tr, model=m)
    for s_ in [1, 2, 4, 8]:
        gg = g[g['size'] == s_]
        row[f'1/{s_}'] = summary(gg, ['model'], where_=('V flights',))[0]['V flights'] if not gg.empty else None
    rows.append(row)
out += ['## 3. Data size (1-DOF, full equation): every k-th sample', '']
table(rows, ['train', 'model', '1/1', '1/2', '1/4', '1/8'], 'VAF on V flights vs data size')

# ------------------------------------------------------------------ 4. sparse data (one-step examples)
SP = R[R.kind == 'sparse']
out += ['## 4. Few data points: networks trained on 300 / 75 / 20 / 8 one-step examples', '']
fig, axes = plt.subplots(1, 3, figsize=(13, 3.6))
for ax, (dof, part, title) in zip(axes, CASES):
    T = SP[(SP.dof == dof) & (SP.part == part)]
    rows = []
    for (tr, m), g in T.groupby(['train', 'model'], sort=False):
        row = dict(train=tr, model=m)
        for n in S.SPARSE_PAIRS:
            gg = g[g['size'] == n]
            w = 'V flights' if tr == 'all mixed' else 'other input types'
            row[str(n)] = summary(gg, ['model'], where_=(w,))[0][w] if not gg.empty else None
        rows.append(row)
        if tr == 'all mixed':
            ys = [row[str(n)][0] if row[str(n)] else np.nan for n in S.SPARSE_PAIRS]
            es = [row[str(n)][1] if row[str(n)] else 0 for n in S.SPARSE_PAIRS]
            ax.errorbar(S.SPARSE_PAIRS, ys, yerr=es, marker='o', capsize=2, label=m)
    if rows:
        table(rows, ['train', 'model'] + [str(n) for n in S.SPARSE_PAIRS], f'{title}: VAF (all mixed: on V flights; single type: on other input types)')
    ax.set_xscale('log'); ax.set_ylim(-5, 100); ax.set_xlabel('one-step examples'); ax.set_ylabel('VAF % on V flights'); ax.set_title(title, fontsize=9); ax.legend(fontsize=6)
plt.tight_layout(); plt.savefig('figures_full/sparse.png', dpi=150); plt.close()
out += ['![sparse](figures_full/sparse.png)', '']

# ------------------------------------------------------------------ 5. whole chain
CH = R[R.kind.isin(['chain', 'joint', 'separate_chain'])]
out += ['## 5. Whole 2-DOF chain M -> pitch -> cart (2 s windows): cart x VAF and pitch VAF', '']
for col in ['VAF', 'VAF_theta']:
    rows = []
    for m, g in CH.groupby('model', sort=False):
        row = dict(model=m)
        for tr in list(dict.fromkeys(g.train)):
            gg = g[g.train == tr]
            w = 'V flights' if 'mixed' in tr else 'other input types'
            row[tr] = summary(gg, ['model'], col, where_=(w,))[0][w]
        rows.append(row)
    trs = list(dict.fromkeys(CH.train))
    table(rows, ['model'] + trs, f'{"cart x" if col == "VAF" else "pitch"} VAF (mixed sets: V flights; single type: other input types)')

# ------------------------------------------------------------------ 6. new + old and old vs new flights
NO = R[(R.kind.isin(['grid_classical', 'grid_inverse', 'grid_learn', 'old_new_net', 'net'])) & (R.train.str.contains('old') | R.train.isin(sum([S.OLD_SETS[d] for d in S.OLD_SETS], [])))
       & (R.setting.isin([S.DEFAULT_LEVEL, 'cart', 'new + old', 'old vs new', '']))]
out += ['## 6. November (old) flights: old only vs new vs old + new', '']
for dof, part, title in CASES:
    T = NO[(NO.dof == dof) & (NO.part == part)]
    if T.empty:
        continue
    rows = summary(T, ['train', 'model'], where_=('other input types', 'V flights', 'old held-out'))
    table(rows, ['train', 'model', 'other input types', 'V flights', 'old held-out'], title)

# ------------------------------------------------------------------ 7. measurement noise
NZ = R[R.kind == 'noise']
base = main[(main.train == 'all mixed') & main.model.isin(['output error', 'inverse PINN (equation)', 'PINC (output-error constants)', 'plain NN'])].copy()
base['setting'] = 'noise 0 %'
out += ['## 7. Extra measurement noise on the training data (all mixed; tested on clean flights)', '']
for dof, part, title in [(1, 'pitch', '1-DOF pitch'), (2, 'cart', '2-DOF cart')]:
    T = pd.concat([base[(base.dof == dof) & (base.part == part)], NZ[(NZ.dof == dof) & (NZ.part == part)]])
    if NZ[(NZ.dof == dof) & (NZ.part == part)].empty:
        continue
    rows = []
    for m, g in T.groupby('model', sort=False):
        row = dict(model=m)
        for s_ in ['noise 0 %', 'noise 5 %', 'noise 20 %']:
            row[s_] = summary(g[g.setting == s_], ['model'], where_=('V flights',))[0]['V flights'] if not g[g.setting == s_].empty else None
        rows.append(row)
    table(rows, ['model', 'noise 0 %', 'noise 5 %', 'noise 20 %'], f'{title}: VAF on V flights')
    table(consts(T[T.model.isin(['output error', 'inverse PINN (equation)'])], ['setting', 'model']),
          ['setting', 'model'] + (['k', 'cd', 'mu', 'b'] if part == 'pitch' else ['kbar', 'cbar', 'Fc', 'thb']), f'{title}: constants vs noise')

# ------------------------------------------------------------------ 8. the 13 next-run items and the re-checks
out += ['## 8. Items and re-checks (all mixed unless said)', '']
ITEMS = [('bad_inverse', 'Item 2: inverse PINN from bad start guesses'), ('bad_learn', 'Item 1/2: PINC learns its constants from bad start guesses'),
         ('oe_multistart', 'Item 3: output error from 30 random starts'), ('oe_initial', 'Item 4: output error that also estimates the start states'),
         ('rate', 'Item 7: inverse PINN with the gyro rate term, raw vs time-shifted'), ('hidden', 'Item 9: hidden pitch (cart x only)'),
         ('indirect', 'Item 11: controller identified from the logs (indirect approach)'), ('accel', 'Item 12: accelerometer in the inverse PINN (cart)'),
         ('accel_oe', 'Item 12: accelerometer in output error (cart)'), ('net_level', 'PINC on the no-spring (hover) equation'),
         ('option_inverse', 'Re-check: masking jumps, w_data 30 / 300 / 30000 (3000 = default)'), ('wphys', 'Re-check: w_phys 0.1 / 10 (1 = default)'),
         ('cart_variant', 'Re-check: cart equation ladder')]
for kind, title in ITEMS:
    T = R[R.kind == kind]
    if T.empty:
        continue
    by = ['dof', 'part', 'train', 'setting', 'model']
    rows = summary(T, by, where_=('other input types', 'V flights'))
    cr = consts(T, by)
    for r, c in zip(rows, cr):
        r.update({k: v for k, v in c.items() if k in CONST})
    keys = [k for k in CONST if any(k in r for r in rows)]
    extra = [c for c in ['gyro_lag_ms', 'VAF_hidden_theta', 'kbar_fixed', 'Kp', 'Kd', 'Ki', 'M0', 'VAF_closed_loop'] if c in T and T[c].notna().any()]
    for r in rows:
        g = T[(T.dof == r['dof']) & (T.part == r['part']) & (T.train == r['train']) & (T.setting == r['setting']) & (T.model == r['model'])]
        for c in extra:
            r[c] = f'{g[c].mean():.3g}'
    table(rows, ['dof'] + by[1:] + ['other input types', 'V flights'] + extra + keys, title)
# delay x lag grid
GL = R[R.setting.str.startswith('grid') & (R.kind.isin(['grid_classical', 'grid_inverse']))]
if not GL.empty:
    rows = summary(GL[GL.train == 'all mixed'], ['setting', 'model'], where_=('V flights',))
    table(rows, ['setting', 'model', 'V flights'], 'Re-check: delay x lag grid (1-DOF, all mixed)')
# gyro timing and residuals
GT = R[R.kind == 'gyro_timing']
if not GT.empty:
    out += ['### Item 7: gyro timing (ms the gyro lags the slope of the angle; per flight)', '',
            ', '.join(f'{r.flight}: {r.gyro_lag_ms:.1f}' for _, r in GT.iterrows()), '']
RS = R[R.kind == 'residuals']
if not RS.empty:
    cols = [c for c in RS.columns if c.startswith('residual') or c.startswith('share') or c.startswith('cross')]
    cols = [c for c in cols if RS[c].notna().any()]
    out += ['### Residual analysis (output error, all mixed; share inside the 95 % band ~ 95 % means white)', '',
            '| case | test | ' + ' | '.join(cols) + ' |', '|---' * (len(cols) + 2) + '|']
    for _, r in RS.iterrows():
        out.append(f'| {r.dof}-DOF {r.part} | {r.test} | ' + ' | '.join(f'{r[c]:.3g}' for c in cols) + ' |')
    out.append('')
# single-flight constants
SF = R[R.model == 'output error, one flight']
if not SF.empty:
    for dof, part, title in CASES:
        s = SF[(SF.dof == dof) & (SF.part == part)]
        keys = [k for k in CONST if k in s and s[k].notna().any()]
        out += [f'### Output-error constants of every single flight, {title}', '', '| flight | fit VAF | ' + ' | '.join(keys) + ' |', '|---' * (len(keys) + 2) + '|']
        for _, r in s.iterrows():
            out.append(f'| {r.flight} | {r.train_VAF:.0f} | ' + ' | '.join(f'{r[k]:.3g}' for k in keys) + ' |')
        out.append('')
if not errors.empty:
    out += ['## Failed jobs', ''] + [f'- {i}: {e}' for i, e in zip(errors.id, errors.get('error', ''))][:50]
open('full_results.md', 'w').write('\n'.join(out))
print(len(out), 'lines -> full_results.md')
