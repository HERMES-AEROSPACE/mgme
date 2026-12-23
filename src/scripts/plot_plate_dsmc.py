"""Supersonic flat plate against SPARTA: fields, surface coefficients and cost.

    python -m src.scripts.plot_plate_dsmc SPARTA_DIR RUN_DIR [RUN_DIR ...] [--cost costs.json] [--out plots/plate/ma3]

RUN_DIRs are solver runs of one plate from coarse to fine (config.json, average.npz); the last is used for
the field comparison. SPARTA_DIR holds surf.TAG and grid.TAG of the seeds (--seeds). costs.json: a list of
{label, setup, run, breakdown} in core-hours (breakdown: part -> core-hours, sums to run).
Writes OUT_fields, OUT_mirror, OUT_surface and OUT_cost as pdf and png.
"""
import argparse
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.patches import Rectangle

from ..drivers.boltzmann_2d import plate_surface

INK, MUTED, GRID = '#222222', '#666666', '#dddddd'
RAMP = ['#b9a7e0', '#8461c4', '#4a2191']                 # grid refinement, an ordered series: light to dark
PARTS = {'collisions': '#2a78d6', 'maxent fit': '#eb6834', 'transport': '#1baf7a', 'setup': '#c9c9c9', 'DSMC': INK}   # setup: context grey


def sparta(d, seeds, u0=923.49, n0=2.66502e19, T0=273.0, m=6.63e-26):
    """x of the surface elements, (Cf, Cp, Ch) per element, and x, y, p / p_inf of the field: seed means."""
    q, S, P = 0.5 * n0 * m * u0 ** 2, [], []
    for t in seeds:
        W = []
        for b in open(f'{d}/surf.{t}').read().split('ITEM: TIMESTEP\n')[1:]:
            r = np.array([l.split() for l in b.split('ITEM: SURFS')[1].split('\n')[1:] if l.strip()], float)
            r = r[np.argsort(r[:, 0])]
            if np.abs(r[:, 2:]).sum() > 0.0:
                W.append(r[:, 2:] / [q, q, q * u0])
                xs = r[:, :2].mean(1)
        S.append(np.mean(W, 0))
        r = np.array([l.split() for l in open(f'{d}/grid.{t}').read().split('ITEM: CELLS')[-1].split('\n')[1:] if l.strip()], float)
        r = r[np.lexsort((r[:, 2].round(6), r[:, 1].round(6)))]
        x, y = np.unique(r[:, 1].round(6)), np.unique(r[:, 2].round(6))
        P.append((r[:, 3] / n0 * r[:, 6] / T0).reshape(x.size, y.size))
    return xs, np.mean(S, 0), x, y, np.mean(P, 0)


def solver(d):
    c, a = json.load(open(f'{d}/config.json')), np.load(f'{d}/average.npz')
    L, u, t = c['PLATE']['L'], c['PLATE']['u'], a['U'].sum(2)
    s, n = plate_surface(c, a['y-'], a['xc']), t[..., 0]
    T = 2.0 * (t[..., 4] / n - (t[..., 1:4] ** 2).sum(-1) / n ** 2) / 3.0
    C = np.stack([s['Cf'], s['p'] / (0.5 * u * u), s['q'] / u ** 3], 1)
    return dict(xs=s['x'], C=C, x=a['xc'] / L, y=a['yc'] / L, p=n * T, res=round(L / c['dx']))


def save(fig, out):
    os.makedirs(os.path.dirname(out) or '.', exist_ok=True)
    for ext in ('pdf', 'png'):
        fig.savefig(f'{out}.{ext}', dpi=200)
    plt.close(fig)
    print(os.path.abspath(out) + '.{pdf,png}')


def edges(x):
    h = x[1] - x[0]
    return np.append(x - 0.5 * h, x[-1] + 0.5 * h)


def fields(run, D, out):
    """Pressure of the solver and of DSMC, and their difference on the solver's cells."""
    _, _, x, y, p = D
    k = round((run['x'][1] - run['x'][0]) / (x[1] - x[0]))
    q = p[:len(run['x']) * k, :len(run['y']) * k].reshape(len(run['x']), k, len(run['y']), k).mean((1, 3))
    diff = 100.0 * (run['p'] - q)
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 2.75), layout='constrained', sharey=True)
    vm = np.ceil(max(run['p'].max(), p.max()) * 2) / 2
    for a, X, Y, Z, t in ((ax[0], run['x'], run['y'], run['p'], f"MGME, {run['res']} cells per L"),
                          (ax[1], x, y, p, f'SPARTA (DSMC), {round(1 / (x[1] - x[0]))} cells per L')):
        m = a.pcolormesh(edges(X), edges(Y), Z.T, cmap='Blues', vmin=1.0, vmax=vm, rasterized=True)
        a.contour(X, Y, Z.T, levels=[1.1, 1.5, 2.0, 2.5], colors=INK, linewidths=0.6)
        a.set_title(t, fontsize=9, loc='left')
    fig.colorbar(m, ax=ax[:2], pad=0.01, shrink=0.72, label=r'$p/p_\infty$')
    d = ax[2].pcolormesh(edges(run['x']), edges(run['y']), diff.T, cmap='RdBu_r', vmin=-10, vmax=10, rasterized=True)
    ax[2].set_title('MGME minus SPARTA', fontsize=9, loc='left')
    fig.colorbar(d, ax=ax[2], pad=0.02, shrink=0.72, extend='both', label=r'$\Delta p/p_\infty$  [%]')
    for a in ax:
        a.add_patch(Rectangle((0, -0.02), 1, 0.02, fc=INK, ec='none', clip_on=False, zorder=3))
        a.set(aspect='equal', xlabel='$x/L$', xlim=(run['x'][0], run['x'][-1]), ylim=(0, 1))
    ax[0].set_ylabel('$y/L$')
    save(fig, out)
    print(f"  pressure difference: rms {np.sqrt((diff ** 2).mean()):.2f}% of p_inf, max {np.abs(diff).max():.1f}%")


def mirror(run, D, out):
    """One picture: the solver above the plate, DSMC reflected below it."""
    _, _, x, y, p = D
    fig, a = plt.subplots(figsize=(7.2, 7.0), layout='constrained')
    vm = np.ceil(max(run['p'].max(), p.max()) * 2) / 2
    for X, Y, Z, s in ((run['x'], run['y'], run['p'], 1), (x, y, p, -1)):
        m = a.pcolormesh(edges(X), s * edges(Y), Z.T, cmap='Blues', vmin=1.0, vmax=vm, rasterized=True)
        a.contour(X, s * Y, Z.T, levels=[1.1, 1.5, 2.0, 2.5], colors=INK, linewidths=0.7)
    a.plot([0, 1], [0, 0], color=INK, lw=3, solid_capstyle='butt', zorder=4)
    a.text(-0.26, 0.93, 'MGME', fontsize=15, fontweight='bold', va='top', color=INK)
    a.text(-0.26, -0.93, 'SPARTA (DSMC), mirrored', fontsize=15, fontweight='bold', color=INK)
    a.text(0.70, 0.03, 'plate', ha='center', fontsize=10, color=INK)
    a.annotate('', (-0.06, 0.55), (-0.26, 0.55), arrowprops=dict(arrowstyle='-|>', color=INK))
    a.text(-0.26, 0.58, 'Ma 3', fontsize=10, color=INK)
    a.set(aspect='equal', xlim=(x[0], x[-1]), ylim=(-1, 1), xlabel='$x/L$', yticks=[-1, -0.5, 0, 0.5, 1], ylabel='$y/L$')
    a.set_yticklabels(['1', '0.5', '0', '0.5', '1'])
    fig.colorbar(m, ax=a, shrink=0.5, pad=0.02, label=r'$p/p_\infty$')
    save(fig, out)


def surface(runs, D, out):
    xs, S = D[:2]
    fig, ax = plt.subplots(1, 3, figsize=(10.8, 3.1), layout='constrained')
    for j, (a, t) in enumerate(zip(ax, ('Friction $C_f$', 'Pressure $C_p$', 'Heat flux $C_h$'))):
        a.plot(xs, S[:, j], 'o', ms=3.5, mfc='none', mec=INK, mew=0.8, label='SPARTA', zorder=5)
        for r, c in zip(runs, RAMP[-len(runs):]):
            a.plot(r['xs'], r['C'][:, j], color=c, lw=1.8, label=f"MGME, {r['res']} cells per L")
        a.set_title(t, fontsize=9, loc='left')
        a.set(xlabel='$x/L$', xlim=(0, 1), ylim=(0, 1.12 * S[:, j].max()))
        a.grid(axis='y', color=GRID, lw=0.6)
        a.spines[['top', 'right']].set_visible(False)
    ax[0].legend(frameon=False, fontsize=8, loc='lower left')
    save(fig, out)
    print('  mean over the plate   Cd      Cp      Ch     (difference from SPARTA)')
    print('  SPARTA             ', *(f'{v:.4f} ' for v in S.mean(0)))
    for r in runs:
        print(f"  MGME {r['res']:4d}           ", *(f'{v:.4f} ' for v in r['C'].mean(0)), *(f'{100 * (v / s - 1):+.1f}%' for v, s in zip(r['C'].mean(0), S.mean(0))))


def cost(rows, out):
    fig, a = plt.subplots(figsize=(7.2, 0.55 * len(rows) + 1.1), layout='constrained')
    used, top = [], max(r.get('setup', 0.0) + sum(r['breakdown'].values()) for r in rows)
    for i, r in enumerate(rows):
        left = 0.0
        for k, v in {**r['breakdown'], 'setup': r.get('setup', 0.0)}.items():
            if v > 0.0:
                a.barh(i, v, left=left, height=0.6, color=PARTS[k], ec='white', lw=1.2, label=None if k in used else k)
                used.append(k)
                if v > 0.06 * top:
                    a.text(left + 0.5 * v, i, f'{v:.2f}', ha='center', va='center', fontsize=8, color=INK if k == 'setup' else 'white')
                left += v
        a.text(left, i, f'  {left:.2f}', va='center', color=INK, fontsize=9, fontweight='bold')
    a.set_yticks(range(len(rows)), [r['label'] for r in rows])
    a.invert_yaxis()
    a.set(xlabel='core-hours', xlim=(0, 1.12 * top))
    a.grid(axis='x', color=GRID, lw=0.6)
    a.set_axisbelow(True)
    a.spines[['top', 'right', 'left']].set_visible(False)
    a.tick_params(axis='y', length=0)
    a.legend(frameon=False, fontsize=8, ncol=5, loc='lower left', bbox_to_anchor=(0, 1.0))
    save(fig, out)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('sparta')
    ap.add_argument('runs', nargs='+')
    ap.add_argument('--seeds', default='s1,s2,s3')
    ap.add_argument('--cost')
    ap.add_argument('--out', default='plots/plate/ma3')
    a = ap.parse_args(argv)
    plt.rcParams.update({'font.size': 9, 'mathtext.fontset': 'cm', 'pdf.fonttype': 42, 'axes.edgecolor': MUTED})
    D, runs = sparta(a.sparta, a.seeds.split(',')), [solver(r) for r in a.runs]
    fields(runs[-1], D, a.out + '_fields')
    mirror(runs[-1], D, a.out + '_mirror')
    surface(runs, D, a.out + '_surface')
    if a.cost:
        cost(json.load(open(a.cost)), a.out + '_cost')


if __name__ == '__main__':
    main()
