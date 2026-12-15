# Two simple pictures of "new input type" tests (1-DOF pitch), seed 0 of every model:
#   1) trained on C chirps only, tested on V2 steps   2) trained on B steps only, tested on V3 long chirp.
# Each model runs free (simulation) for 1 s from the measured state, then restarts (the same scoring as the tables).
import sys
sys.argv = ['x', 'core']
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import dec2026_study as S

PANELS = [('C chirp', 'V2 steps', (16, 20), 'figures/example_chirp_to_steps.png'),
          ('B steps', 'V3 long chirp', (41, 45), 'figures/example_steps_to_chirp.png')]
MODELS = [('measured', 'k', 2.4), ('solver (output-error constants)', '#7b8290', 1.6),
          ('feedforward NN', '#c0392b', 1.6), ('PINC (output-error constants)', '#1f4e79', 1.8)]
plt.rcParams.update({'font.size': 13})
for train, test, (t_a, t_b), out in PANELS:
    tables = S.group_pieces(1, 'pitch', S.TRAIN_SETS[1][train])
    c = S.output_error(1, 'pitch', train)
    nn = S.train_pinc(tables, None, {}, seed=0, w_phys=0.0)
    pinc = S.train_pinc(tables, S.accel_pitch, c, seed=0)
    pieces = S.group_pieces(1, 'pitch', [test])
    t0 = pieces[0].t.values[0]
    wins = [w for w in S.windows(pieces, 50) if t_a <= w.t.values[0] - t0 < t_b]
    runs = {'measured': [w.z.values for w in wins],
            'solver (output-error constants)': S.run_windows_solver(wins, S.accel_pitch, c),
            'feedforward NN': S.run_windows_net(wins, nn),
            'PINC (output-error constants)': S.run_windows_net(wins, pinc)}
    fig, axes = plt.subplots(3, 1, figsize=(11, 7.5), sharex=True, sharey=True)
    for ax, (name, col, lw) in zip(axes, MODELS[1:]):
        for i, (w, p) in enumerate(zip(wins, runs[name])):
            ax.plot(w.t - t0, np.degrees(w.z), 'k', lw=2.4, label='measured' if i == 0 else None)
            ax.plot(w.t - t0, np.degrees(p), color=col, lw=lw, label=name if i == 0 else None)
            ax.axvline(w.t.values[0] - t0, color='0.85', lw=0.8, zorder=0)
        ax.legend(loc='upper right', fontsize=11, frameon=False)
        ax.set_ylabel('pitch (deg)')
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
    lo = np.degrees(min(w.z.min() for w in wins)); hi = np.degrees(max(w.z.max() for w in wins))
    axes[0].set_ylim(lo - 12, hi + 18)
    axes[0].set_title(f'Trained on {train} only. Tested on {test} (never seen in training).', loc='left', fontsize=14)
    axes[-1].set_xlabel('time (s); grey lines = each model restarts from the measured pitch every 1 s')
    plt.tight_layout(); plt.savefig(out, dpi=150); plt.close()
    print(out)
