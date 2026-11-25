"""2-D slices of the equilibrium collision surrogate target: noise vs structure.

Same oracle as tt_equilibrium.py (Maxwellian split at vx = 0, G = 2, inputs
x in [-1, 1]^10 with mu = mu_eq + delta * s * x, output = collide() rate / s).
Two inputs are swept on an m x m grid, the other 8 held at equilibrium, and
every grid point is evaluated R times with fresh random numbers.

FIGURE A  (tt_slices_heatmaps)  rows = delta, columns =
    one MC call | reference (mean of R) | rank-k SVD of the one-call slice | residual
  The residual is (rank-k - reference), on the SAME colour scale as the row,
  so a noise-limited surrogate shows up as a faint panel.

FIGURE B  (tt_slices_svd)  singular values of the m x m slice matrix, one
  call vs reference, with the pure-noise edge sigma * (sqrt(m) + sqrt(m)):
  the largest singular value an m x m matrix of iid noise (per-entry std sigma)
  reaches. Singular values above the edge are structure; below it, noise.
  sigma is measured, pooled over the grid from the R repeats.
  k (the rank used in Figure A) = number of one-call singular values above it.

USAGE
-----
    OMP_NUM_THREADS=1 python3 -m src.collision_table.tt_slices            # compute + plot
    python3 -m src.collision_table.tt_slices --plot-only                  # re-plot from npz
"""
import argparse
import os
import time

import numpy as np

from .tt_equilibrium import NAMES, Oracle, equilibrium_split
from ..physics.collide import seed_collide

RESULTS_DIR = os.path.join(os.path.dirname(__file__), 'results')
NPZ = os.path.join(RESULTS_DIR, 'tt_slices.npz')


def label(i):
    return f'{NAMES[i % 5]}{i // 5}'


def compute(args):
    seed_collide(args.seed)
    leaves = equilibrium_split(args.spacing)
    d = len(leaves) * 5
    grid = np.linspace(-1.0, 1.0, args.m)
    data = np.empty((len(args.deltas), args.m, args.m, args.R, d))
    for a, delta in enumerate(args.deltas):
        oracle = Oracle(leaves, delta, args.n_coll)
        t0 = time.perf_counter()
        for i, xi in enumerate(grid):
            for j, xj in enumerate(grid):
                x = np.zeros(d)
                x[args.pair[0]] = xi
                x[args.pair[1]] = xj
                for r in range(args.R):
                    data[a, i, j, r] = oracle(x)
        print(f'delta={delta:g}: {oracle.calls} calls, {oracle.fails} fit failures, '
              f'{time.perf_counter() - t0:.0f} s', flush=True)
    os.makedirs(RESULTS_DIR, exist_ok=True)
    np.savez(NPZ, data=data, grid=grid, deltas=np.array(args.deltas),
             pair=np.array(args.pair), n_coll=args.n_coll, R=args.R)
    print(f'wrote {NPZ}')


def analyse(data, out):
    """Per delta: one-call slice, reference, sigma, singular values, rank-k fit."""
    rows = []
    for D in data[..., out]:                      # (m, m, R)
        m = D.shape[0]
        R = D.shape[2]
        one = D[..., 0]
        ref = D.mean(axis=2)
        sigma = np.sqrt(np.mean(D.var(axis=2, ddof=1)))
        edge = sigma * 2.0 * np.sqrt(m)
        U, s1, Vt = np.linalg.svd(one)
        s_ref = np.linalg.svd(ref, compute_uv=False)
        k = int(np.sum(s1 > edge))
        lowrank = (U[:, :k] * s1[:k]) @ Vt[:k]
        rows.append(dict(one=one, ref=ref, lowrank=lowrank, resid=lowrank - ref,
                         sigma=sigma, edge=edge, edge_ref=edge / np.sqrt(R),
                         s1=s1, s_ref=s_ref, k=k))
    return rows


def plot(args):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.colors import LinearSegmentedColormap
    from ..scripts.paper_style import INK, RAMP_DARK

    z = np.load(NPZ)
    data, grid, deltas, pair = z['data'], z['grid'], z['deltas'], z['pair']
    R = int(z['R'])
    out = args.output
    rows = analyse(data, out)
    xl, yl, ol = label(pair[0]), label(pair[1]), label(out)

    # Diverging: blue arm <- neutral grey midpoint -> red arm (dataviz palette).
    div = LinearSegmentedColormap.from_list(
        'div', ['#184f95', '#2a78d6', '#f0efec', '#e34948', '#9e2a2a'])
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm',
                         'font.size': 9, 'axes.linewidth': 0.6})
    os.makedirs(args.figdir, exist_ok=True)

    # ---------------- Figure A: heatmaps
    cols = ['one MC call', f'mean of {R} calls', 'rank-$k$ SVD\nof one call',
            'rank-$k$ $-$ mean']
    fig, axes = plt.subplots(len(rows), 4, figsize=(6.2, 1.62 * len(rows) + 0.35),
                             constrained_layout=True)
    ext = [grid[0], grid[-1], grid[0], grid[-1]]
    for a, (row, delta) in enumerate(zip(rows, deltas)):
        vmax = np.max(np.abs(row['ref'])) * 1.05
        vmax = max(vmax, 3 * row['sigma'])
        panels = [row['one'], row['ref'], row['lowrank'], row['resid']]
        for c, P in enumerate(panels):
            ax = axes[a, c]
            # data[i, j]: i = first input (x axis), j = second input (y axis)
            im = ax.imshow(P.T, origin='lower', extent=ext, cmap=div,
                           vmin=-vmax, vmax=vmax, interpolation='nearest')
            ax.set_xticks([-1, 0, 1]); ax.set_yticks([-1, 0, 1])
            if a == 0:
                ax.set_title(cols[c], fontsize=8.5)
            if a == len(rows) - 1:
                ax.set_xlabel(f'$x_{{{xl}}}$')
            else:
                ax.set_xticklabels([])
            if c == 0:
                ax.set_ylabel(f'$\\delta={delta:g}$\n$x_{{{yl}}}$')
            else:
                ax.set_yticklabels([])
        cb = fig.colorbar(im, ax=axes[a, :], shrink=0.9, pad=0.01)
        cb.ax.tick_params(labelsize=7)
        cb.formatter.set_powerlimits((-2, 2))
        cb.ax.yaxis.get_offset_text().set_fontsize(7)
    pa = os.path.join(args.figdir, 'tt_slices_heatmaps.pdf')
    fig.savefig(pa)
    fig.savefig(pa.replace('.pdf', '.png'), dpi=150)
    plt.close(fig)

    # ---------------- Figure B: singular values
    fig, axes = plt.subplots(1, len(rows), figsize=(8.0, 2.6), sharey=True,
                             constrained_layout=True)
    idx = np.arange(1, len(grid) + 1)
    for ax, row, delta in zip(np.atleast_1d(axes), rows, deltas):
        ax.semilogy(idx, row['s_ref'], '-', color=INK, lw=1.4,
                    label=f'reference (mean of {R})')
        ax.semilogy(idx, row['s1'], 'o', mfc='none', mec=RAMP_DARK, ms=4.5, mew=1.0,
                    label='one MC call')
        ax.axhline(row['edge'], color=RAMP_DARK, ls='--', lw=0.9,
                   label=r'noise edge, one call: $2\sigma\sqrt{m}$')
        ax.axhline(row['edge_ref'], color=INK, ls=':', lw=0.9,
                   label=r'noise edge, reference: $2\sigma\sqrt{m}/\sqrt{R}$')
        ax.set_title(f'$\\delta={delta:g}$   ($k$={row["k"]} above edge)', fontsize=9)
        ax.set_xlabel('singular value index')
        ax.set_xticks([1, 5, 10, 15])
        ax.grid(True, which='major', color='#dddddd', lw=0.5)
    np.atleast_1d(axes)[0].set_ylabel(f'singular value ({ol} slice)')
    h, l = np.atleast_1d(axes)[0].get_legend_handles_labels()
    fig.legend(h, l, loc='outside lower center', ncol=2, fontsize=8, frameon=False)
    pb = os.path.join(args.figdir, 'tt_slices_svd.pdf')
    fig.savefig(pb)
    fig.savefig(pb.replace('.pdf', '.png'), dpi=150)
    plt.close(fig)

    for row, delta in zip(rows, deltas):
        print(f'delta={delta:g}: sigma={row["sigma"]:.2e} edge={row["edge"]:.2e} '
              f'k={row["k"]}  s1[:4]={np.array2string(row["s1"][:4], precision=2)}  '
              f's_ref[:4]={np.array2string(row["s_ref"][:4], precision=2)}  '
              f'rms(ref)={np.sqrt(np.mean(row["ref"]**2)):.2e}  '
              f'rms(resid)={np.sqrt(np.mean(row["resid"]**2)):.2e}  '
              f'rms(one-ref)={np.sqrt(np.mean((row["one"]-row["ref"])**2)):.2e}')
    print(f'wrote {pa}\nwrote {pb}')


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--deltas', type=float, nargs='+', default=[1e-3, 1e-2, 1e-1])
    ap.add_argument('--pair', type=int, nargs=2, default=[0, 5],
                    help='swept inputs (group-major: 0=n0, 5=n1, 4=e0, 9=e1)')
    ap.add_argument('--output', type=int, default=0, help='plotted output (0 = rate of n0)')
    ap.add_argument('--m', type=int, default=17, help='grid points per swept axis')
    ap.add_argument('--R', type=int, default=8)
    ap.add_argument('--n-coll', type=int, default=200000)
    ap.add_argument('--spacing', type=float, default=0.1)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--figdir', default=os.path.join('slides', 'review', 'figures'))
    ap.add_argument('--plot-only', action='store_true')
    args = ap.parse_args(argv)
    if not args.plot_only:
        compute(args)
    plot(args)


if __name__ == '__main__':
    main()
