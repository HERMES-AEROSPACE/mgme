"""Square paper figures (PDF) for the wall-bounded runs: Couette and Fourier
flow across a Knudsen-number sweep, and the per-group velocity distributions.

    python -m src.scripts.plot_couette_fourier                    # default sweep dirs
    python -m src.scripts.plot_couette_fourier --outdir plots/couette --from 0.6

Run directories are found by name in --root (simulation_data_couette):
Couette_Kn{Kn}_4g / Fourier_Kn{Kn}_4g, plus the earlier Kn 0.1 runs
Kn0.1_4g_upwind / Fourier_Kn0.1_4g_upwind. A missing directory is skipped.

Kn here is Kn_ref = lambda_ref / L (the driver's unit, 1/gap). The VHS
mean free path c_bar/nu is lambda_ref/sqrt(2) at T = 1, so Kn_mfp = Kn/sqrt(2).

Every profile is the average of the snapshots in the last (1 - FROM) of the
run (MC noise); every wall flux the average of the history over the same span.

Figures (each square, one panel):
  couette_uy.pdf     u_y/U_w vs x/L per Kn; ink references: continuum no-slip
                     (linear) and free-molecular (u_y = 0).
  couette_shear.pdf  wall shear / free-molecular shear vs Kn.
  fourier_T.pdf      T vs x/L per Kn; ink references: continuum without jump
                     (T^(1+omega) linear, kappa ~ T^omega) and free-molecular
                     (T = sqrt(T_A T_B)).
  fourier_n.pdf      n vs x/L per Kn.
  fourier_q.pdf      wall heat flux / free-molecular heat flux vs Kn.
  groups_<run>_fxvy.pdf  f(vx, vy) (marginal over vz) in the wall-adjacent cell,
                     with the 4 vx-slab groups labelled.
  groups_<run>_fvx.pdf   f(vx) per group, wall-adjacent cell vs mid-gap.
"""
import argparse
import glob
import json
import math
import os
import re

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import AutoMinorLocator

from ..physics.maxent_batch import fit_cells_analytic
from .paper_style import INK, ordinal_ramp, make_style

W = 7.0                                    # square panel, inches
STYLE, FS, LW, MS = make_style(W)
KNS = [0.01, 0.1, 1.0, 10.0, 100.0]
GREY = '#9a9a9a'


def run_dir(root, case, kn):
    names = {('couette', 0.1): 'Kn0.1_4g_upwind', ('fourier', 0.1): 'Fourier_Kn0.1_4g_upwind'}
    name = names.get((case, kn), f'{case.capitalize()}_Kn{kn:g}_4g')
    d = os.path.join(root, name)
    return d if os.path.isfile(os.path.join(d, 'config.json')) else None


def steps_of(d):
    return sorted(int(m.group(1)) for f in glob.glob(os.path.join(d, 'U*.npy'))
                  if (m := re.search(r'/U(\d+)\.npy$', f)) and int(m.group(1)) > 0)


def load(d, frac):
    """Config, interior x, the late snapshots' mean U, and late-history means."""
    cfg = json.load(open(os.path.join(d, 'config.json')))
    x = np.load(os.path.join(d, 'x.npy'))[1:-1]
    st = steps_of(d)
    late = [s for s in st if s >= frac * st[-1]]
    U = np.mean([np.load(os.path.join(d, f'U{s}.npy')) for s in late], axis=0)
    h = dict(np.load(os.path.join(d, 'history.npz')))
    m = h['t'] >= frac * h['t'][-1]
    hm = {k: float(v[m].mean()) for k, v in h.items()}
    hm['t_end'] = float(h['t'][-1])
    return cfg, x, U, hm, late


def macro(U):
    c = U[1:-1].sum(axis=1)
    n = c[:, 0]
    uy = c[:, 2] / n
    T = 2.0 / 3.0 * (c[:, 4] / n - (c[:, 1] ** 2 + c[:, 2] ** 2 + c[:, 3] ** 2) / n ** 2)
    return n, uy, T


def fm_fluxes(cfg):
    """Free-molecular P_xy and Q between the two diffuse walls (mean n = n0)."""
    A, B = cfg['WALLS']['left'], cfg['WALLS']['right']
    TA, TB, uA, uB = A['T_w'], B['T_w'], A.get('u_w', 0.0), B.get('u_w', 0.0)
    nA = 2.0 * cfg['GAS']['n0'] / (1.0 + math.sqrt(TA / TB))
    j = nA * math.sqrt(TA) / (2.0 * math.sqrt(math.pi))
    return j * (uA - uB), 0.5 * j * (2.0 * TA + uA * uA - 2.0 * TB - uB * uB)


def style_axes(ax):
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.tick_params(which='both', direction='in', top=True, right=True)


def square():
    fig, ax = plt.subplots(figsize=(W, W))
    style_axes(ax)
    return fig, ax


def save(fig, out):
    fig.tight_layout()
    fig.savefig(out)
    plt.close(fig)
    print(f'wrote {out}')


def kn_label(kn):
    return rf'$\mathrm{{Kn}}={kn:g}$'


# ------------------------------------------------------------------ profiles
def profile_fig(root, case, q, frac, out):
    runs = [(kn, run_dir(root, case, kn)) for kn in KNS]
    runs = [(kn, d) for kn, d in runs if d]
    if not runs:
        return
    fig, ax = square()
    cols = ordinal_ramp(len(runs))[::-1]          # rarefied light, dense dark
    cfg0 = None
    for col, (kn, d) in zip(cols, runs):
        cfg, x, U, _, _ = load(d, frac)
        cfg0 = cfg0 or cfg
        n, uy, T = macro(U)
        gap = cfg['PHYS_SPACE']['gap']
        y = {'uy': uy / cfg['WALLS']['right']['u_w'] if q == 'uy' else None,
             'T': T, 'n': n}[q]
        ax.plot(x / gap, y, color=col, lw=LW, marker='o', ms=FS * 0.28, mfc='none',
                markevery=max(1, len(x) // 12), label=kn_label(kn))
    s = np.linspace(0, 1, 201)
    A, B = cfg0['WALLS']['left'], cfg0['WALLS']['right']
    if q == 'uy':
        ax.plot(s, 2 * s - 1, color=INK, lw=LW * 0.8, ls='--', label='continuum, no slip')
        ax.plot(s, 0 * s, color=INK, lw=LW * 0.8, ls=':', label='free molecular')
        ax.set_ylabel(r'$u_y / U_w$')
        ax.set_ylim(-1.05, 1.05)
    elif q == 'T':
        k = 1.0 + cfg0['GAS']['omega']
        ax.plot(s, (A['T_w'] ** k + (B['T_w'] ** k - A['T_w'] ** k) * s) ** (1 / k), color=INK,
                lw=LW * 0.8, ls='--', label='continuum, no jump')
        ax.plot(s, 0 * s + math.sqrt(A['T_w'] * B['T_w']), color=INK, lw=LW * 0.8, ls=':',
                label='free molecular')
        ax.set_ylabel(r'$T / T_{\mathrm{ref}}$')
        ax.set_ylim(A['T_w'] - 0.02, B['T_w'] + 0.02)
    else:
        ax.set_ylabel(r'$n / n_0$')
    # wall values as short ink rules on the frame
    if q in ('uy', 'T'):
        wl, wr = ((-1.0, 1.0) if q == 'uy' else (A['T_w'], B['T_w']))
        ax.plot([0], [wl], marker='s', color=INK, ms=FS * 0.35, clip_on=False, zorder=5)
        ax.plot([1], [wr], marker='s', color=INK, ms=FS * 0.35, clip_on=False, zorder=5)
    ax.set_xlabel(r'$x / L$')
    ax.set_xlim(0, 1)
    # Kn series top-left, the ink references bottom-right: both corners are
    # empty for a profile rising from the left wall to the right one.
    h, lab = ax.get_legend_handles_labels()
    k = len(runs)
    leg = ax.legend(h[:k], lab[:k], frameon=False, fontsize=FS * 0.75, loc='upper left')
    if len(h) > k:
        ax.add_artist(leg)
        ax.legend(h[k:], lab[k:], frameon=False, fontsize=FS * 0.75, loc='lower right')
    save(fig, out)


def flux_fig(root, case, frac, out):
    rows = []
    for kn in KNS:
        d = run_dir(root, case, kn)
        if not d:
            continue
        cfg, _, _, hm, _ = load(d, frac)
        P_fm, Q_fm = fm_fluxes(cfg)
        if case == 'couette':
            val = 0.5 * (hm['Pxy_L'] + hm['Pxy_R']) / P_fm
        else:
            val = 0.5 * (hm['qw_L'] + hm['qw_R']) / Q_fm
        rows.append((kn, val))
        print(f'  {case} Kn {kn:g}: flux / free-molecular = {val:.4f}  (t_end {hm["t_end"]:.4g})')
    if not rows:
        return
    kn, val = np.array(rows).T
    fig, ax = square()
    ax.axhline(1.0, color=INK, lw=LW * 0.8, ls=':', label='free molecular')
    ax.plot(kn, val, color=ordinal_ramp(1)[0], lw=LW, marker='o', ms=FS * 0.4, mfc='none',
            mew=LW, label='MGME, 4 groups')
    ax.set_xscale('log')
    ax.tick_params(which='both', direction='in', top=True, right=True)
    ax.set_xlabel(r'$\mathrm{Kn} = \lambda_{\mathrm{ref}} / L$')
    ax.set_ylabel(r'$P_{xy} / P_{xy}^{\mathrm{fm}}$' if case == 'couette'
                  else r'$q_x / q_x^{\mathrm{fm}}$')
    ax.set_ylim(0, 1.1)
    ax.legend(frameon=False, fontsize=FS * 0.8, loc='lower right')
    save(fig, out)


# ------------------------------------------------------- velocity-space groups
def _axis_factor(lo, hi, a, b, v):
    """exp(a v + b v^2) on [lo, hi], zero outside (b = lam[4] < 0)."""
    f = np.exp(a * v + b * v * v)
    f[(v < lo) | (v >= hi)] = 0.0          # half-open: a cut node belongs to one group
    return f


def _z_integral(lo, hi, a, b, m=801):
    z = np.linspace(lo, hi, m)
    return np.trapezoid(np.exp(a * z + b * z * z), z)


def group_marginals(U_cell, lam, ok, bounds, vx, vy=None):
    """Per-group f(vx) (marginal over vy, vz) or f(vx, vy) (over vz)."""
    out = []
    for g, b in enumerate(bounds):
        if not ok[g] or U_cell[g, 0] <= 0:
            out.append(None)
            continue
        l0, l1, l2, l3, l4 = lam[g]
        fx = _axis_factor(b[0], b[1], l1, l4, vx)
        Iz = _z_integral(b[4], b[5], l3, l4)
        if vy is None:
            out.append(math.exp(l0) * fx * _z_integral(b[2], b[3], l2, l4) * Iz)
        else:
            fy = _axis_factor(b[2], b[3], l2, l4, vy)
            out.append(math.exp(l0) * Iz * np.outer(fy, fx))       # (vy, vx)
    return out


def fit_snapshot(d, cfg, step):
    U = np.load(os.path.join(d, f'U{step}.npy'))
    b = np.load(os.path.join(d, 'bounds.npy'))
    sp = cfg['SIMULATION_PARAMS']
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), b, sp['rho_floor'], sp['n_sigma'])
    return U, b, lam, ok


def group_figs(d, frac, outdir, tag, vlim=3.0):
    cfg, _, _, _, late = load(d, frac)
    step = late[-1]
    U, b, lam, ok = fit_snapshot(d, cfg, step)
    G = len(b)
    gcols = ordinal_ramp(G)
    cells = {'wall': 1, 'mid': (len(U) - 1) // 2}
    vx = np.linspace(-vlim, vlim, 1201)
    vy = np.linspace(-vlim, vlim, 601)
    kn = 1.0 / cfg['PHYS_SPACE']['gap']
    cuts = cfg['PARTITION']['vx_cuts']

    # (a) f(vx, vy) at the wall-adjacent cell, group slabs labelled
    i = cells['wall']
    fg = group_marginals(U[i], lam[i], ok[i], b, vx, vy)
    f = sum(g for g in fg if g is not None)
    # check the reconstruction carries the cell's mass (window clips tails)
    mass = np.trapezoid(np.trapezoid(f, vx, axis=1), vy)
    print(f'  {tag}: wall cell f(vx,vy) mass {mass:.5f} vs U {U[i, :, 0].sum():.5f}')
    fig, ax = plt.subplots(figsize=(W, W))
    lev = np.linspace(0, f.max(), 13)[1:]
    ax.contourf(vx, vy, f, levels=np.r_[lev, f.max() * 1.001], cmap='Greys',
                vmin=-0.15 * f.max())          # below the lowest level stays white
    ax.contour(vx, vy, f, levels=lev, colors=INK, linewidths=LW * 0.25)
    for c in cuts:
        ax.axvline(c, color=gcols[-1], lw=LW * 0.9)
    edges = [-vlim, *cuts, vlim]
    for g in range(G):
        ax.text(0.5 * (edges[g] + edges[g + 1]), vlim * 0.88, rf'$g_{g + 1}$', ha='center',
                va='center', color=gcols[-1], fontsize=FS * 1.05,
                bbox=dict(facecolor='white', edgecolor='none', pad=1.5))
    walls = cfg['WALLS']
    uw = walls['left'].get('u_w', 0.0)
    ax.set_xlabel(r'$v_x / c_{\mathrm{ref}}$')
    ax.set_ylabel(r'$v_y / c_{\mathrm{ref}}$')
    ax.set_aspect('equal')
    ax.set_title(f'{kn_label(kn)}, wall cell' + (rf', $u_w={uw:+g}$' if uw else
                 rf', $T_w={walls["left"]["T_w"]:g}$'), fontsize=FS)
    style_axes(ax)
    save(fig, os.path.join(outdir, f'groups_{tag}_fxvy.pdf'))

    # (b) f(vx) per group, wall cell (solid) and mid-gap (dashed)
    fig, ax = square()
    for name, i, ls in (('wall cell', cells['wall'], '-'), ('mid-gap', cells['mid'], '--')):
        fg = group_marginals(U[i], lam[i], ok[i], b, vx)
        for g, fv in enumerate(fg):
            if fv is None:
                continue
            m = (vx >= b[g, 0]) & (vx <= b[g, 1])
            ax.plot(vx[m], fv[m], color=gcols[g], lw=LW, ls=ls,
                    label=rf'$g_{g + 1}$' if name == 'wall cell' else None)
            if name == 'wall cell':
                ax.fill_between(vx[m], 0, fv[m], color=gcols[g], alpha=0.12, lw=0)
    for c in cuts:
        ax.axvline(c, color=GREY, lw=LW * 0.4, zorder=0)
    ax.plot([], [], color=INK, lw=LW, ls='-', label='wall cell')
    ax.plot([], [], color=INK, lw=LW, ls='--', label='mid-gap')
    ax.set_xlim(-vlim, vlim)
    ax.set_ylim(bottom=0)
    ax.set_xlabel(r'$v_x / c_{\mathrm{ref}}$')
    ax.set_ylabel(r'$f(v_x)$')
    ax.set_title(kn_label(kn), fontsize=FS)
    ax.legend(frameon=False, fontsize=FS * 0.75, loc='upper right', ncol=1)
    save(fig, os.path.join(outdir, f'groups_{tag}_fvx.pdf'))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--root', default='simulation_data_couette')
    ap.add_argument('--outdir', default='plots/couette')
    ap.add_argument('--from', dest='frac', type=float, default=0.6,
                    help='average snapshots/history from this fraction of the run on')
    a = ap.parse_args()
    plt.rcParams.update(STYLE)
    os.makedirs(a.outdir, exist_ok=True)
    o = lambda f: os.path.join(a.outdir, f)
    profile_fig(a.root, 'couette', 'uy', a.frac, o('couette_uy.pdf'))
    flux_fig(a.root, 'couette', a.frac, o('couette_shear.pdf'))
    profile_fig(a.root, 'fourier', 'T', a.frac, o('fourier_T.pdf'))
    profile_fig(a.root, 'fourier', 'n', a.frac, o('fourier_n.pdf'))
    flux_fig(a.root, 'fourier', a.frac, o('fourier_q.pdf'))
    for case in ('couette', 'fourier'):
        for kn in KNS:
            d = run_dir(a.root, case, kn)
            if d:
                group_figs(d, a.frac, a.outdir, f'{case}_Kn{kn:g}')


if __name__ == '__main__':
    main()
