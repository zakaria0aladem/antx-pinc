# One picture of "train on chirp, test on steps" (1-DOF) and "train on steps, test on chirp": seed 0 of every model,
# free-run in 1 s windows from the measured state (the same scoring as the tables).
import sys
sys.argv = ['x', 'core']
import numpy as np, matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import dec2026_study as S

PANELS = [('C chirp', 'V2 steps', (14, 26)), ('B steps', 'V3 long chirp', (40, 46))]
fig, axes = plt.subplots(len(PANELS), 1, figsize=(10, 6))
for ax, (train, test, (t_a, t_b)) in zip(axes, PANELS):
    tables = S.group_pieces(1, 'pitch', S.TRAIN_SETS[1][train])
    c = S.output_error(1, 'pitch', train)
    nn = S.train_pinc(tables, None, {}, seed=0, w_phys=0.0)
    pinc = S.train_pinc(tables, S.accel_pitch, c, seed=0)
    wins = [w for w in S.windows(S.group_pieces(1, 'pitch', [test]), 50) if t_a <= w.t.values[0] - S.group_pieces(1, 'pitch', [test])[0].t.values[0] < t_b]
    t0 = S.group_pieces(1, 'pitch', [test])[0].t.values[0]
    for name, play, col in [('output error', lambda w: S.run_windows_solver(w, S.accel_pitch, c), 'tab:gray'),
                            ('feedforward NN', lambda w: S.run_windows_net(w, nn), 'tab:red'),
                            ('PINC (output-error constants)', lambda w: S.run_windows_net(w, pinc), 'tab:blue')]:
        for i, (w, p) in enumerate(zip(wins, play(wins))):
            ax.plot(w.t - t0, np.degrees(p), color=col, lw=1.2, label=name if i == 0 else None)
    for i, w in enumerate(wins):
        ax.plot(w.t - t0, np.degrees(w.z), 'k', lw=1.6, label='measured' if i == 0 else None)
        ax.axvline(w.t.values[0] - t0, color='0.85', lw=0.5)
    ax.set_title(f'trained on {train} only, tested on {test} (never seen)', fontsize=10, loc='left')
    ax.set_ylabel('pitch (deg)')
    ax.set_ylim(np.degrees(min(w.z.min() for w in wins)) - 10, np.degrees(max(w.z.max() for w in wins)) + 10)
axes[0].legend(fontsize=7, ncol=4, loc='upper left')
axes[-1].set_xlabel('time in flight (s); every 1 s each model restarts from the measured state')
plt.tight_layout(); plt.savefig('figures/example_train_chirp_test_steps.png', dpi=150)
