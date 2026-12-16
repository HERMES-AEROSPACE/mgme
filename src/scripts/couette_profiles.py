"""Evolution of a wall run's profile, u_y(x) (default), T(x) or n(x), over time.

    python -m src.scripts.couette_profiles simulation_data_couette/Kn0.1_4g_upwind_rest \
        [--times 0,2,5,10,20,50,100,300] [--out plots/couette_uy_evolution.png]

One panel per run directory. Each curve is the snapshot nearest a requested
time (interior cells only), coloured on one light-to-dark ramp because time is
ordinal; the wall velocities are drawn as neutral-ink ticks at x = 0 and
x = gap, so the slip is the gap between a tick and the end of a curve.
Times default to a roughly log-spaced set covering the run.
"""
import argparse
import glob
import json
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

INK = '#0b0b0b'
TEXT2 = '#666666'
# Sequential blue ramp (light = early, dark = late). Violet is reserved for
# the group-count ladder in the paper figures, so time takes another hue.
RAMP = ('#5b8fd6', '#0b2f66')   # light end 3.3:1 on white


def _ramp(n):
    a, b = (np.array([int(h[i:i + 2], 16) for i in (1, 3, 5)]) / 255.0 for h in RAMP)
    return [tuple(a + (b - a) * s) for s in (np.linspace(0, 1, n) if n > 1 else [1.0])]


def load(d):
    cfg = json.load(open(os.path.join(d, 'config.json')))
    x = np.load(os.path.join(d, 'x.npy'))[1:-1]
    steps = sorted(int(re.findall(r'U(\d+)\.npy$', f)[0])
                   for f in glob.glob(os.path.join(d, 'U*.npy')))
    return cfg, x, np.array(steps)


def profile(d, step, q):
    """Interior-cell profile of q: 'uy', 'T' or 'n'."""
    c = np.load(os.path.join(d, f'U{step}.npy'))[1:-1].sum(axis=1)
    n = c[:, 0]
    if q == 'n':
        return n
    if q == 'uy':
        return c[:, 2] / n
    return 2.0 / 3.0 * (c[:, 4] / n - (c[:, 1] ** 2 + c[:, 2] ** 2 + c[:, 3] ** 2) / n ** 2)


LABEL = {'uy': r'$u_y$  [$c_{ref}$]', 'T': r'$T$  [$T_{ref}$]', 'n': r'$n$  [$n_{ref}$]'}
WALL_KEY = {'uy': 'u_w', 'T': 'T_w', 'n': None}


def plot(dirs, times, out, q='uy'):
    fig, axes = plt.subplots(1, len(dirs), figsize=(6.4 * len(dirs), 4.6), squeeze=False,
                             sharey=True)
    for ax, d in zip(axes[0], dirs):
        cfg, x, steps = load(d)
        dt, gap = cfg['dt'], cfg['PHYS_SPACE']['gap']
        t_have = steps * dt
        want = times if times else [t for t in (0, 2, 5, 10, 20, 50, 100, 200, 300) if t <= t_have[-1]]
        pick = sorted({int(np.argmin(np.abs(t_have - t))) for t in want})
        cols = _ramp(len(pick))
        for col, k in zip(cols, pick):
            ax.plot(x, profile(d, steps[k], q), color=col, lw=2.0, label=f't = {t_have[k]:.3g}')
        wk = WALL_KEY[q]
        if wk and cfg['WALLS']['left'].get(wk) is not None and cfg['WALLS']['right'].get(wk) is not None:
            # Wall values as ink ticks: the gap to a curve's end is the slip
            # (uy) or the temperature jump (T).
            uL, uR = cfg['WALLS']['left'][wk], cfg['WALLS']['right'][wk]
            h = 0.04 * max(abs(uR - uL), 0.5)
            ax.plot([0, 0], [uL - h, uL + h], color=INK, lw=2.5, solid_capstyle='butt')
            ax.plot([gap, gap], [uR - h, uR + h], color=INK, lw=2.5, solid_capstyle='butt')
            ax.annotate('wall', (0, uL), xytext=(6, -2), textcoords='offset points',
                        color=TEXT2, fontsize=9, va='center')
            ax.annotate('wall', (gap, uR), xytext=(-6, 2), textcoords='offset points',
                        color=TEXT2, fontsize=9, va='center', ha='right')
        sp = cfg['SIMULATION_PARAMS']
        G = len(np.load(os.path.join(d, 'bounds.npy')))
        ax.set_title(f'{os.path.basename(d.rstrip("/"))}\n'
                     f'Kn_ref {1/gap:g}, {G} groups, {cfg["PHYS_SPACE"]["num_cells"]} cells, '
                     f'{sp.get("flux", "kt")} flux, IC {sp["ic"]}', fontsize=10)
        ax.set_xlabel(r'$x$  [$\lambda_{ref}$]')
        ax.set_xlim(-0.02 * gap, 1.02 * gap)
        ax.grid(color='#e6e6e6', lw=0.8)
        ax.set_axisbelow(True)
        for s in ('top', 'right'):
            ax.spines[s].set_visible(False)
        ax.legend(frameon=False, fontsize=9, loc='best')
    axes[0][0].set_ylabel(LABEL[q])
    fig.tight_layout()
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    fig.savefig(out, dpi=150)
    print(f'wrote {out}')


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--times', default=None, help='comma-separated times (default: log-ish set)')
    ap.add_argument('--out', default=None, help='default plots/couette_<quantity>_evolution.png')
    ap.add_argument('--quantity', choices=['uy', 'T', 'n'], default='uy')
    a = ap.parse_args()
    times = [float(t) for t in a.times.split(',')] if a.times else None
    plot(a.dirs, times, a.out or f'plots/couette_{a.quantity}_evolution.png', a.quantity)


if __name__ == '__main__':
    main()
