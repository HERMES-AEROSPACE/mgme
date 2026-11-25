"""Animate a G-group relaxation: MC collide() vs pair surrogates.

Left: the closure's x-marginal f(v_x) at time t -- the sum of the groups' maxent
fits, so it jumps at the slab walls (thin grey verticals). Right: each group's
density n_a(t) with a time cursor. Three series:

    MC collide()      mean of the --n-traj runs from mg_surrogate trajectory.
                      The REFERENCE, so neutral ink, solid, drawn underneath.
    pair quadratic    rolled out from f0 with the surrogate replacing collide()
    pair TT rank r    same, functional TT (affine warm start)

Faint grey context lines: the exact f0 marginal and the equilibrium
(drifting Maxwellian with the conserved n, u, e).

Colours: violet #4a3aa7 and orange #eb6834 for the two models, checked with
the dataviz validator (light surface: CVD dE 29.5, normal 37.6, contrast
>= 3:1, all PASS); ink #0b0b0b for the reference as in paper_style. Dash
pattern is the secondary encoding, and a legend is always shown.

Needs mg_surrogate trajectory + sample results for the same --G / --tag.

USAGE
-----
    python3 -m src.collision_table.animate_relaxation --G 3
writes plots/relaxation_<ic>_G<G>.{mp4,gif}
"""
import argparse
import os
import time

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.animation import FFMpegWriter, FuncAnimation, PillowWriter
import numpy as np

from ..physics import initial_conditions as IC
from ..scripts.paper_style import INK, make_style
from .mg_surrogate import Box, Pairs, PolySurrogate, TTModel, f0_of, partition_from_args, path
from .pair_oracle import fit_one

VIOLET = '#4a3aa7'
ORANGE = '#eb6834'
GREY = '#9a9a9a'


def rollout(model, box):
    T = box.T
    mu = T['mu0'].copy()
    hist = [mu.copy()]
    for _ in range(len(T['t']) - 1):
        mu = mu + float(T['dt']) * model(box.x(mu))[0].reshape(box.G, 5) * box.s
        hist.append(mu.copy())
    return np.array(hist)


def marginals(hist, leaves, lam0):
    """(n_t, G, 5) moments -> list over t of (vx nodes, f_x) of the closure.

    f_x at a node = sum of the group's maxent weights over (vy, vz) at that
    vx, divided by the node spacing. Warm start from the previous time.
    """
    out = []
    lam = [l.copy() for l in lam0]
    for mu in hist:
        xs, fs = [], []
        for a, l in enumerate(leaves):
            r = fit_one(mu[a], l.xbounds, l.ybounds, l.zbounds, lam[a])
            if r is None:
                raise RuntimeError(f'fit failed for group {a}')
            w, lam[a], x = r[0], r[1], r[2]
            ux = np.unique(x)
            dx = (l.xbounds[1] - l.xbounds[0]) / len(ux)
            fs.append(np.array([w[x == v].sum() for v in ux]) / dx)
            xs.append(ux)
        out.append((np.concatenate(xs), np.concatenate(fs)))
    return out


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--ic', default='two_temp_beams')
    ap.add_argument('--ic-params', default='{}')
    ap.add_argument('--G', type=int, default=3)
    ap.add_argument('--splits', type=float, nargs='*', default=None)
    ap.add_argument('--tag', default=None)
    ap.add_argument('--spacing', type=float, default=0.1)
    ap.add_argument('--margin', type=float, default=0.1)
    ap.add_argument('--delta', type=float, default=0.1)
    ap.add_argument('--tt-n', type=int, default=4)
    ap.add_argument('--tt-rank', type=int, default=4)
    ap.add_argument('--nswp', type=int, default=20)
    ap.add_argument('--seed', type=int, default=0)
    ap.add_argument('--fps', type=int, default=12)
    ap.add_argument('--outdir', default='plots')
    args = ap.parse_args(argv)

    leaves, splits = partition_from_args(args)
    box = Box(args)
    G = box.G
    S = np.load(path(args, 'samples.npz'))
    t = box.T['t']

    t0 = time.perf_counter()
    quad = Pairs(lambda: PolySurrogate(2), G, box.s).fit(S['X'], S['Yp'])
    tt = Pairs(lambda: TTModel(args.tt_n, args.tt_rank, args.nswp, args.seed), G, box.s).fit(S['X'], S['Yp'])
    print(f'fitted pair surrogates in {time.perf_counter() - t0:.0f} s')
    series = [
        ('MC collide() (mean of %d runs)' % box.T['trajs'].shape[0], box.T['mean'],
         dict(color=INK, lw=3.0, ls='-', zorder=2)),
        ('pair quadratic', rollout(quad, box),
         dict(color=VIOLET, lw=1.8, ls=(0, (6, 3)), zorder=3)),
        (f'pair TT rank {args.tt_rank}', rollout(tt, box),
         dict(color=ORANGE, lw=1.8, ls=(0, (1.2, 2.2)), zorder=4)),
    ]
    lam0 = [l.lam for l in leaves]
    t0 = time.perf_counter()
    margs = [marginals(h, leaves, lam0) for _, h, _ in series]
    # Individual MC runs, for the noise band in the difference panel.
    runs = [marginals(h, leaves, lam0) for h in box.T['trajs']]
    band = np.array([[r[k][1] - margs[0][k][1] for r in runs] for k in range(len(t))])  # (t, K, nodes)
    print(f'refit {len(series)} x {len(t)} states in {time.perf_counter() - t0:.0f} s')

    # Context: exact f0 marginal and the equilibrium the conserved moments imply.
    v = np.linspace(box.T['bounds'][0, 0], box.T['bounds'][-1, 1], 801)
    f0 = f0_of(args)
    beta_perp = 3.0
    f0x = f0(v, 0 * v, 0 * v) / (beta_perp / np.pi)        # separable: strip the transverse factor
    tot = box.T['mu0'].sum(0)
    u = tot[1] / tot[0]
    Teq = 2.0 / 3.0 * (tot[4] / tot[0] - u**2)
    feq = tot[0] / np.sqrt(np.pi * Teq) * np.exp(-(v - u)**2 / Teq)

    style, fs, _, _ = make_style(fontsize=12)
    plt.rcParams.update(style)
    fig = plt.figure(figsize=(12, 6.4))
    gs = fig.add_gridspec(2, 2, width_ratios=[1.6, 1], height_ratios=[2.2, 1],
                          left=0.08, right=0.88, bottom=0.10, top=0.89, wspace=0.28, hspace=0.08)
    axf = fig.add_subplot(gs[0, 0])
    axd = fig.add_subplot(gs[1, 0], sharex=axf)
    axn = fig.add_subplot(gs[:, 1])

    axf.plot(v, f0x, color=GREY, lw=1.0, ls=(0, (1, 2)), zorder=1, label=r'$f_0$ (exact)')
    axf.plot(v, feq, color=GREY, lw=1.0, ls='--', zorder=1, label='equilibrium')
    for s_ in splits:
        axf.axvline(s_, color='#d0d0d0', lw=0.8, zorder=0)
    lines_f = [axf.plot([], [], label=name, **kw)[0] for name, _, kw in series]
    ymax = max(m[1].max() for ms in margs for m in ms) * 1.08
    axf.set_xlim(-2.5, 3.0)
    axf.set_ylim(0, ymax)
    axf.set_ylabel(r'$f(v_x)$  (closure marginal)')
    plt.setp(axf.get_xticklabels(), visible=False)

    # Difference panel: model - MC mean, against the spread of single MC runs.
    xn = margs[0][0][0]
    for s_ in splits:
        axd.axvline(s_, color='#d0d0d0', lw=0.8, zorder=0)
    axd.axhline(0, color=INK, lw=1.0, zorder=1)
    band_poly = [None]
    lines_d = [axd.plot([], [], **{**kw, 'lw': 1.6})[0] for _, _, kw in series[1:]]
    dmax = max(np.abs(band).max(),
               max(np.abs(ms[k][1] - margs[0][k][1]).max() for ms in margs[1:] for k in range(len(t))))
    axd.set_ylim(-1.1 * dmax, 1.1 * dmax)
    axd.set_xlabel(r'$v_x$')
    axd.set_ylabel(r'model $-$ MC')
    axd.text(0.01, 0.94, 'grey band: spread of the individual MC runs',
             transform=axd.transAxes, va='top', fontsize=fs * 0.7, color='#6a6a6a')
    for spine in ('top', 'right'):
        axd.spines[spine].set_visible(False)
    axf.legend(loc='upper left', frameon=False, fontsize=fs * 0.8)
    for spine in ('top', 'right'):
        axf.spines[spine].set_visible(False)
        axn.spines[spine].set_visible(False)
    title = fig.suptitle('', fontsize=fs * 1.1)

    for name, h, kw in series:
        for a in range(G):
            axn.plot(t, h[:, a, 0], **kw)
    mc = series[0][1]
    edges = [box.T['bounds'][0, 0], *splits, box.T['bounds'][-1, 1]]
    for a in range(G):
        axn.annotate(f'group {a}\n[{edges[a]:.2f}, {edges[a + 1]:.2f}]', (t[-1], mc[-1, a, 0]),
                     xytext=(6, 0), textcoords='offset points', va='center',
                     fontsize=fs * 0.75, color=INK, annotation_clip=False)
    cursor = axn.axvline(0, color=GREY, lw=1.0)
    axn.set_xlim(t[0], t[-1])
    axn.set_xlabel(r'$t$')
    axn.set_ylabel(r'group density $n_a$')

    def draw(k):
        for line, ms in zip(lines_f, margs):
            line.set_data(*ms[k])
        for line, ms in zip(lines_d, margs[1:]):
            line.set_data(xn, ms[k][1] - margs[0][k][1])
        if band_poly[0] is not None:
            band_poly[0].remove()
        band_poly[0] = axd.fill_between(xn, band[k].min(0), band[k].max(0),
                                        color='#e3e3e3', lw=0, zorder=0)
        cursor.set_xdata([t[k], t[k]])
        title.set_text(f'{args.ic.replace("_", " ")}, G = {G} vx-slab groups:  t = {t[k]:.1f}')
        return lines_f + [cursor, title]

    anim = FuncAnimation(fig, draw, frames=len(t), blit=False)
    os.makedirs(args.outdir, exist_ok=True)
    base = os.path.join(args.outdir, f'relaxation_{args.ic}_G{G}')
    anim.save(base + '.mp4', writer=FFMpegWriter(fps=args.fps, bitrate=2400), dpi=120)
    anim.save(base + '.gif', writer=PillowWriter(fps=args.fps), dpi=80)
    for k, tag in [(0, 'first'), (len(t) // 6, 'early'), (len(t) - 1, 'last')]:
        draw(k)
        fig.savefig(f'{base}_{tag}.png', dpi=110)
    print(f'wrote {base}.mp4, {base}.gif and _first/_early/_last.png stills')


if __name__ == '__main__':
    main()
