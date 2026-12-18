"""Delay as an identified constant (not fixed at the ANT-X 20 ms): output error refitted for every delay on a 4 ms grid
(one 250 Hz sample), 0-60 ms; the delay with the lowest output error is the estimate (standard grid search for a time delay,
Ljung ch. 4/16). Per training signal, 1-DOF and 2-DOF pitch. Scored also on the validation flights."""
import sys
sys.argv = ['x', 'core']
import numpy as np, pandas as pd
import dec2026_study as S

TAUS = np.arange(0, 0.0641, 0.004)
rows = []
for dof in (1, 2):
    for train in S.MAIN_SETS[dof]:
        for tau in TAUS:
            tabs = S.group_pieces(dof, 'pitch', S.train_groups(dof, train), round(tau, 3))
            ws = S.windows(tabs, S.WIN[(dof, 'pitch')])
            c = S.fit_oe(ws, 'pitch', S.KEYS['pitch'], S.START)
            pred = np.concatenate(S.run_windows_solver(ws, S.accel_pitch, c))
            y = np.concatenate([w.z.values for w in ws])
            vt = [S.vaf(np.concatenate([w.z.values for w in S.windows(S.group_pieces(dof, 'pitch', [g], round(tau, 3)), 50)]),
                        np.concatenate(S.run_windows_solver(S.windows(S.group_pieces(dof, 'pitch', [g], round(tau, 3)), 50), S.accel_pitch, c)))
                  for g in S.GROUPS[dof] if g.startswith('V')]
            rows.append(dict(dof=dof, train=train, tau_ms=round(tau * 1000), rmse_deg=float(np.degrees(np.sqrt(np.mean((y - pred) ** 2)))),
                             VAF_train=S.vaf(y, pred), VAF_validation_mean=float(np.mean(vt)), **c))
        print(dof, train, flush=True)
r = pd.DataFrame(rows)
r.to_csv('results/delay_estimate.csv', index=False)
best = r.loc[r.groupby(['dof', 'train']).rmse_deg.idxmin()]
at20 = r[r.tau_ms == 20].set_index(['dof', 'train'])
best = best.assign(rmse_at_20ms=[at20.loc[(d, t), 'rmse_deg'] for d, t in zip(best.dof, best.train)],
                   VALval_at_20ms=[at20.loc[(d, t), 'VAF_validation_mean'] for d, t in zip(best.dof, best.train)])
print(best[['dof', 'train', 'tau_ms', 'rmse_deg', 'rmse_at_20ms', 'VAF_validation_mean', 'VALval_at_20ms', 'k', 'cd', 'mu']].round(2).to_string(index=False))
