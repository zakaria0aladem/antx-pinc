# Analysis of the fourth study (job run 2026-12-20): prints every table
import pandas as pd, numpy as np
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); pd.set_option('display.max_rows', 500)
t = pd.read_csv('results_next_full/dec2026_next_results.csv', low_memory=False)
b = pd.read_csv('results_indirect_full/dec2026_indirect_results.csv', low_memory=False)
L = 'in the loop (setpoint in)'
TR = {'attitude doublets': ['attitude doublets'], 'position steps': ['position steps'], 'position chirp': ['position chirp'],
      'velocity doublets': ['velocity doublets'], 'all mixed': ['attitude doublets', 'position steps', 'position chirp', 'velocity doublets'],
      'steps + chirps + doublets': ['steps', 'chirps', 'doublets: closed-loop parts', 'doublets: open-loop M injections'],
      'open loop only (impulses + doublet M injections)': ['impulses (motors off)', 'doublets: open-loop M injections']}
def tag(d):
    d = d.copy()
    d['val'] = d.test.astype(str).str.startswith('validation')
    d['newin'] = [(te not in TR.get(tr, [])) and not v for tr, te, v in zip(d.train, d.test, d.val)]
    return d
t, b = tag(t), tag(b)
def newin(d, keys, dof=2):
    s = d[(d.dof == dof) & (d.setup == L) & d.newin & ~d.train.isin(['all mixed'])]
    g = s.groupby(keys + ['seed'])[['VAF_pitch', 'VAF_x']].mean().groupby(keys).agg(['mean', 'std']).round(1)
    return g
def val(d, keys, train='all mixed', dof=2, setup=L):
    s = d[(d.dof == dof) & (d.setup == setup) & d.val & (d.train == train)]
    return s.groupby(keys + ['seed'])[['VAF_pitch', 'VAF_x']].mean().groupby(keys).agg(['mean', 'std']).round(1)
base_models = ['solver (indirect constants)', 'solver (output-error constants)', 'PINC (indirect constants)', 'PINC (output-error constants)',
               'PINC (learns its constants)', 'FNN', 'solver (inverse-PINN constants)']
B = b[b.kind.isin(['net', 'classical']) & b.model.isin(base_models)]
print('=== BASELINE (indirect run) 2-DOF new input types, loop'); print(newin(B, ['model']))
print('=== 1 WIDE 2-DOF new input types, loop'); print(newin(t[t.kind == 'wide'], ['model']))
print('=== 1 WIDE 2-DOF per training set (pitch)'); 
w = pd.concat([t[t.kind == 'wide'], B[B.model.str.startswith('PINC')]])
s = w[(w.dof == 2) & (w.setup == L) & w.newin & (w.train != 'all mixed')]
print(s.groupby(['train', 'model']).VAF_pitch.mean().unstack(0).round(1))
print('=== 1 WIDE all-mixed validation, loop'); print(val(w, ['model']))
print('=== 1 WIDE 1-DOF validation (loop), per train set')
o = pd.concat([t[(t.kind == 'wide') & (t.dof == 1)], b[(b.dof == 1) & b.kind.isin(['net', 'classical']) & b.model.isin(base_models)]])
print(o[o.val & o.setup.isin([L, 'direct (logged M in)'])].groupby(['train', 'setup', 'model', 'test']).VAF_pitch.mean().unstack().round(0).to_string())
print('=== 2 INDIRECT INVERSE PINN 2-DOF new input types, loop'); print(newin(t[t.kind == 'ind_ipinn'], ['model']))
print('=== 2 all mixed validation'); print(val(t[t.kind == 'ind_ipinn'], ['model']))
print('=== 2 learned delay (indirect inverse PINN)'); 
d = t[(t.kind == 'ind_ipinn') & t.tau_ms.notna()]
print(d.groupby(['dof', 'train', 'seed']).tau_ms.first().groupby(['dof', 'train']).describe()[['mean', 'std', 'min', 'max']].round(1))
print('=== 2 1-DOF indirect inverse PINN validation (loop)')
print(t[(t.kind == 'ind_ipinn') & (t.dof == 1) & t.val & (t.setup == L)].groupby(['model', 'test']).VAF_pitch.mean().unstack().round(1))
import json
def consts(d, part='pitch'):
    rows = []
    for c in d.drop_duplicates('id').constants.dropna():
        j = json.loads(c); rows.append({**(j.get(part) or {}), 'tau_ms': j.get('tau_ms')})
    return pd.DataFrame(rows).describe().loc[['mean', 'std']].round(2)
for m in ['ind_ipinn']:
    for tr in ['all mixed', 'attitude doublets']:
        print('consts', tr); print(consts(t[(t.kind == m) & (t.dof == 2) & (t.train == tr) & t.model.str.contains('learned delay') & t.model.str.startswith('solver')]))
        print(consts(t[(t.kind == m) & (t.dof == 2) & (t.train == tr) & t.model.str.contains('learned delay') & t.model.str.startswith('solver')], 'cart'))
print('=== 3 few data / noise, indirect inverse PINN (all mixed, validation, loop)')
f = t[t.kind == 'ind_ipinn_few']
print(f[f.val & (f.setup == L)].groupby(['n_pairs', 'noise', 'seed'], dropna=False)[['VAF_pitch', 'VAF_x']].mean().groupby(['n_pairs', 'noise'], dropna=False).agg(['mean', 'std']).round(1))
print('baseline sparse/noise (indirect run)')
v = b[b.val & (b.setup == L)]
print(v[v.kind == 'sparse'].groupby(['n_pairs', 'model', 'seed'])[['VAF_pitch', 'VAF_x']].mean().groupby(['n_pairs', 'model']).agg(['mean', 'std']).round(1))
print(v[v.kind == 'noise'].groupby(['noise', 'model', 'seed'])[['VAF_pitch', 'VAF_x']].mean().groupby(['noise', 'model']).agg(['mean', 'std']).round(1))
print('=== 4 WIDE + FEW DATA (all mixed, validation, loop)')
s = t[(t.kind == 'wide_sparse') & t.val & (t.setup == L)]
print(s.groupby(['n_pairs', 'model', 'seed'])[['VAF_pitch', 'VAF_x']].mean().groupby(['n_pairs', 'model']).agg(['mean', 'std']).round(1))
print('=== 5 RATIO SWEEP (validation mean, loop)')
s = t[(t.kind == 'weights') & t.val & (t.setup == L)]
print(s.groupby(['train', 'model', 'ratio', 'seed'])[['VAF_pitch', 'VAF_x']].mean().groupby(['train', 'model', 'ratio']).agg(['mean', 'std']).round(1))
s = t[(t.kind == 'weights') & t.newin & (t.setup == L) & (t.train != 'all mixed')]
print('ratio, new input types (attitude doublets training)'); print(s.groupby(['model', 'ratio', 'seed'])[['VAF_pitch', 'VAF_x']].mean().groupby(['model', 'ratio']).agg(['mean', 'std']).round(1))
print('=== 6 INCOMPLETE EQUATION')
i = t[t.kind == 'incomplete']
s = i[(i.dof == 2) & (i.setup == L) & i.newin & (i.train != 'all mixed')]
print('2-DOF trained on attitude doublets, new input types'); print(s.groupby(['variant', 'model', 'seed'], dropna=False)[['VAF_pitch', 'VAF_x']].mean().groupby(['variant', 'model']).agg(['mean', 'std']).round(1))
print('2-DOF all mixed validation'); print(val(i, ['variant', 'model']))
s = i[(i.dof == 1) & i.val]
print('1-DOF validation'); print(s.groupby(['variant', 'setup', 'model', 'test']).VAF_pitch.mean().unstack().round(1))
print('=== 7 BIG STEPS 1-DOF (logged M in)')
g = t[t.kind == 'bigstep']
print(g.groupby(['train', 'step_s', 'model', 'test']).VAF_pitch.mean().unstack().round(1).to_string())
print(g.groupby(['train', 'step_s', 'model']).VAF_pitch.agg(['mean']).join(g.groupby(['train', 'step_s', 'model']).ms_per_5s_rollout.mean()).round(2))
print('=== 8 BIG STEPS x (measured pitch in)')
g = t[t.kind == 'bigstep_cart']
print(g.groupby(['step_s', 'model', 'test']).VAF_x.mean().unstack().round(1).to_string())
print(g.groupby(['step_s', 'model'])[['VAF_x', 'ms_per_5s_rollout']].mean().round(2))
print('=== 9 PINC LEARNS DELAY')
d = t[t.kind == 'delay_pinc']
print(d.groupby(['dof', 'train', 'seed']).tau_ms.first().groupby(['dof', 'train']).describe()[['mean', 'std', 'min', 'max']].round(1))
print(newin(d, ['model'])); print(val(d, ['model']))
print(d[(d.dof == 1) & d.val].groupby(['train', 'setup', 'test']).VAF_pitch.mean().unstack().round(1))
