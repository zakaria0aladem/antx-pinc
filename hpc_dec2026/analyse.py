# Tables and figures from results/*.jsonl  ->  results_summary.md + figures/*.png
import glob, json, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
rows = [json.loads(l) for f in sorted(glob.glob('results/*.jsonl')) for l in open(f) if l.strip()]
R = pd.DataFrame(rows)
R.to_csv('dec2026_results.csv', index=False)
MODELS = ['output error', 'plain NN', 'PINC (output-error constants)']
COL = {'output error': 'tab:gray', 'plain NN': 'tab:red', 'PINC (output-error constants)': 'tab:blue', 'M1 ANT-X constants': 'k'}
CASES = [(1, 'pitch', '1-DOF pitch'), (2, 'pitch', '2-DOF pitch'), (2, 'cart', '2-DOF cart')]
out = ['# Dec 2026 flights: train on one input type, test on the others', '',
       'Free-run VAF % (pitch: 1 s windows from the measured state; cart: 5 s windows). Networks: mean ± spread (std) over seeds.',
       '**bold** = trained on this group (training data, not a fair test). V groups are never trained on.', '']
first = lambda s: s.split(' ')[0]
for dof, part, title in CASES:
    T = R[(R.dof == dof) & (R.part == part) & R.model.isin(MODELS + ['M1 ANT-X constants'])]
    if T.empty:
        continue
    tests = list(dict.fromkeys(T.test))
    trains = list(dict.fromkeys(T.train))
    nseed = T[T.model == 'plain NN'].groupby('train').seed.nunique().to_dict()
    out += [f'## {title}', '', f'seeds done per train set (plain NN): {nseed}', '']
    for m in MODELS:
        M = T[T.model == m]
        if M.empty:
            continue
        out += [f'### {m}', '', '| trained on | ' + ' | '.join(tests) + ' | mean of the other types + V |', '|---' * (len(tests) + 2) + '|']
        for tr in trains:
            cells, other = [], []
            for te in tests:
                v = M[(M.train == tr) & (M.test == te)].VAF
                if v.empty:
                    cells.append('')
                    continue
                own = (tr not in ('all mixed', 'hover mixed') and first(te) == first(tr)) or (tr == 'all mixed' and not te.startswith('V')) or (tr == 'hover mixed' and te[0] in 'BCH')
                txt = f'{v.mean():.0f}' + (f' ± {v.std():.0f}' if len(v) > 1 else '')
                cells.append(f'**{txt}**' if own else txt)
                if not own:
                    other.append(v.mean())
            out.append(f'| {tr} | ' + ' | '.join(cells) + f' | {np.mean(other):.0f} |' if other else f'| {tr} | ' + ' | '.join(cells) + ' | |')
        out.append('')
    # figure 1: new-input test, mean VAF over the groups the model did not train on, per train set and model
    fig, ax = plt.subplots(figsize=(9, 3.6))
    w = 0.27
    for j, m in enumerate(MODELS):
        means, sds = [], []
        for tr in trains:
            M = T[(T.model == m) & (T.train == tr)]
            keep = [te for te in tests if not ((tr not in ('all mixed', 'hover mixed') and first(te) == first(tr)) or (tr == 'all mixed' and not te.startswith('V')) or (tr == 'hover mixed' and te[0] in 'BCH'))]
            per_seed = M[M.test.isin(keep)].groupby('seed').VAF.mean()
            means.append(per_seed.mean() if len(per_seed) else np.nan)
            sds.append(per_seed.std() if len(per_seed) > 1 else 0)
        ax.bar(np.arange(len(trains)) + (j - 1) * w, means, w, yerr=sds, color=COL[m], label=m, capsize=2)
    ax.set_xticks(range(len(trains)), [t if 'mixed' in t else t + ' only' for t in trains], fontsize=8)
    ax.set_ylabel('VAF % on inputs not trained on'); ax.set_ylim(0, 100); ax.legend(fontsize=7, ncol=3, loc='upper left')
    ax.set_title(f'{title}: train on one input type, test on the others (+ validation flights)', fontsize=10)
    plt.tight_layout(); plt.savefig(f'figures/new_inputs_{dof}dof_{part}.png', dpi=150); plt.close()
    # figure 2: error vs horizon on the validation flights, trained on all mixed
    hcols = [c for c in T.columns if c.startswith('rmse_')]
    V = T[(T.train == 'all mixed') & T.test.str.startswith('V')]
    if not V.empty:
        fig, ax = plt.subplots(figsize=(6, 3.6))
        hs = [float(c[5:-1]) for c in hcols]
        for m in MODELS + (['M1 ANT-X constants'] if dof == 1 else []):
            M = V[V.model == m]
            if M.empty: continue
            per_seed = M.groupby('seed')[hcols].mean()
            ax.errorbar(hs, per_seed.mean().values, yerr=per_seed.std().fillna(0).values, marker='o', color=COL[m], label=m, capsize=2)
        ax.set_xscale('log'); ax.set_yscale('log'); ax.set_xlabel('prediction horizon (s)')
        ax.set_ylabel('RMSE (deg)' if part == 'pitch' else 'RMSE (cm)'); ax.legend(fontsize=7)
        ax.set_title(f'{title}: error vs horizon on V flights (trained on all mixed)', fontsize=9)
        plt.tight_layout(); plt.savefig(f'figures/horizon_{dof}dof_{part}.png', dpi=150); plt.close()
        out += ['RMSE vs horizon on the V flights (trained on all mixed, mean over V groups and seeds):', '',
                '| model | ' + ' | '.join(c[5:] for c in hcols) + ' |', '|---' * (len(hcols) + 1) + '|']
        for m in MODELS + (['M1 ANT-X constants'] if dof == 1 else []):
            M = V[V.model == m]
            if not M.empty:
                out.append(f'| {m} | ' + ' | '.join(f'{M[c].mean():.2f}' for c in hcols) + ' |')
        out.append('')
# constants per single flight (spread) and per train set
S = R[R.model == 'output error, one flight']
for dof, part, title in CASES:
    s = S[(S.dof == dof) & (S.part == part)].dropna(axis=1, how='all')
    if s.empty: continue
    keys = [k for k in ['k', 'cd', 'mu', 'b', 'kbar', 'cbar', 'Fc', 'thb'] if k in s]
    out += [f'## Output-error constants of every single flight, {title}', '', '| flight | fit VAF | ' + ' | '.join(keys) + ' |', '|---' * (len(keys) + 2) + '|']
    for _, r in s.iterrows():
        out.append(f'| {r.flight} | {r.train_VAF:.0f} | ' + ' | '.join(f'{r[k]:.3g}' for k in keys) + ' |')
    C = R[(R.dof == dof) & (R.part == part) & (R.model == 'output error')].drop_duplicates('train')
    out += ['', 'Output-error constants per training set:', '', '| trained on | ' + ' | '.join(keys) + ' |', '|---' * (len(keys) + 1) + '|']
    for _, r in C.iterrows():
        out.append(f'| {r.train} | ' + ' | '.join(f'{r[k]:.3g}' for k in keys) + ' |')
    out.append('')
open('results_summary.md', 'w').write('\n'.join(out))
print('\n'.join(out[:60]))
