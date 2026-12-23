"""Pressure field of a flat-plate run (drivers/boltzmann_2d --plate).

    python -m src.scripts.plot_plate_field RUN_DIR [--step N] [--cmap viridis] [--out STEM]

p = nT/2 from the cell totals, shown as (p - p_inf)/p_inf in percent. Default:
the time average (average.npz); --step N takes the snapshot U<N>.npy instead.
The default map is ParaView's red-blue (coolwarm), centred on freestream. Cells
are drawn as computed, without smoothing.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('run')
    ap.add_argument('--step', type=int)
    ap.add_argument('--cmap', default='coolwarm')
    ap.add_argument('--vmax', type=float, help='colour limit in percent (use one value to compare runs)')
    ap.add_argument('--out')
    a = ap.parse_args(argv)
    c = json.load(open(os.path.join(a.run, 'config.json')))
    ph, pl = c['PHYS_SPACE'], c['PLATE']
    L = pl['L']
    if a.step:
        U, when = np.load(os.path.join(a.run, f'U{a.step}.npy')), f"snapshot at t = {a.step * c['dt']:.1f}"
    else:
        d = np.load(os.path.join(a.run, 'average.npz'))
        U, when = d['U'], f"time average, {int(d['n'])} steps"
    t = U.sum(axis=2)
    n = t[..., 0]
    T = 2.0 * (t[..., 4] / n - (t[..., 1:4] ** 2).sum(-1) / n ** 2) / 3.0
    n0, _, T0 = c['RESERVOIRS']['x-']
    dp = 100.0 * (n * T / (n0 * T0) - 1.0)
    x = (ph['x0'] + np.arange(ph['Nx'] + 1) * c['dx']) / L
    y = np.arange(ph['Ny'] + 1) * c['dy'] / L
    vm = a.vmax or np.ceil(np.abs(dp).max())
    lim = (-vm, vm) if a.cmap == 'coolwarm' or a.vmax else (dp.min(), dp.max())

    plt.rcParams.update({'font.size': 9, 'mathtext.fontset': 'cm', 'pdf.fonttype': 42})
    fig, ax = plt.subplots(figsize=(7.2, 3.9), layout='constrained')
    m = ax.pcolormesh(x, y, dp.T, cmap=a.cmap, vmin=lim[0], vmax=lim[1])
    ax.add_patch(Rectangle((0, -0.0125 * y[-1]), 1, 0.0125 * y[-1], fc='#222222', ec='none', clip_on=False, zorder=3))
    ax.text(0.5, -0.0225 * y[-1], 'plate', ha='center', va='top', color='#222222')
    ya, w = 0.91 * y[-1], x[-1] - x[0]
    ax.annotate('', (x[0] + 0.14 * w, ya), (x[0] + 0.03 * w, ya), arrowprops=dict(arrowstyle='-|>', color='#222222'))
    ax.text(x[0] + 0.15 * w, ya, r'$u_\infty$', va='center')
    ax.set(aspect='equal', xlabel='$x/L$', ylabel='$y/L$', xlim=(x[0], x[-1]), ylim=(0, y[-1]))
    ax.set_xticks([v for v in np.arange(-20, 21) * 0.5 if x[0] - 1e-9 <= v <= x[-1] + 1e-9 and v != 0.5])   # 0.5: 'plate' label
    name = f"MC, {c['SIMULATION_PARAMS']['n_coll']:,} collisions per cell" if c['SIMULATION_PARAMS']['collisions'] == 'mc' \
        else c['SIMULATION_PARAMS']['collisions']
    ax.set_title(f"Pressure, Ma {pl['mach']:g}, Kn {pl['kn']:g} ({name}; {when})", fontsize=9)
    fig.colorbar(m, ax=ax, shrink=0.8, pad=0.02, label=r'$(p-p_\infty)/p_\infty$  [%]')
    out = a.out or f"plots/plate/pressure_{os.path.basename(os.path.normpath(a.run))}" + (f'_U{a.step}' if a.step else '')
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}.{ext}', dpi=200)
    print(os.path.abspath(out) + '.{pdf,png}', f'range {dp.min():+.2f}% to {dp.max():+.2f}%')


if __name__ == '__main__':
    main()
