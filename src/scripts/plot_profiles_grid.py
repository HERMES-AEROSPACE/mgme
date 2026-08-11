"""Multi-Mach shock-profile grid: rho, T and Tx per panel, MGME vs DSMC.

A 2x2 (or NxM) grid of panels, one Mach each, every panel carrying all three
normalized profiles:
  rho (black), T (red), Tx (blue)
DSMC = solid lines, MGME = open circles. Companion to plot_fluxes_multi.py and
shares its conventions (font auto-scaling, upstream auto-trim, M_inf tag).

Reuses the loaders in compare_dsmc.py (load_mgme / load_dsmc / load_mgme_Tx /
load_dsmc_Tx), so normalization, centering and the N_AVG trailing-snapshot
average are whatever that module defines.

Y-AXIS NOTE: rho and T are normalized to [0,1] by their own upstream/downstream
plateaus, but Tx OVERSHOOTS -- it peaks ~1.24 at Ma4 -- because the x-direction
temperature runs hot inside the shock before the transverse modes equilibrate.
That overshoot is the whole point of showing Tx, but it does mean the panel's
y-range extends to ~1.3 and rho/T live in the lower ~80%. Splitting Tx into its
own panel would give rho/T the full height; keeping it here buys the direct
Tx-vs-T comparison instead.

Tx comes from the driver's Tx*.npy (via load_mgme_Tx), NOT from T + tau/n --
the latter halves the overshoot.

x is in the Alsmeyer / (16/5) Chapman-Enskog VISCOSITY mfp (see
plot_fluxes_multi.py's docstring for why that convention).

Run:
    PYTHONPATH=. python3 -m src.scripts.plot_profiles_grid
    PYTHONPATH=. python3 -m src.scripts.plot_profiles_grid --machs 2 4 6 9 \
        --ncols 2 --data-root simulation_data_12g
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, AutoMinorLocator

import src.scripts.compare_dsmc as C

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--machs', type=int, nargs='+', default=[2, 4, 6, 9],
                help='Mach numbers, one panel each (default: 2 4 6 9)')
ap.add_argument('--ncols', type=int, default=2,
                help='panels per row (default: 2 -> a 2x2 grid for 4 Machs)')
ap.add_argument('--data-root', default='simulation_data_12g',
                help='MGME sweep root; panels read <root>/Ma<M>')
ap.add_argument('--out', default='plots/profiles_grid.pdf',
                help='output path')
ap.add_argument('--stride', type=int, default=3,
                help='plot every Nth MGME cell as a marker (default: 3)')
ap.add_argument('--xlim', type=float, nargs='+', default=[-12.0, 10.0],
                help='x range in Alsmeyer mfp: one value = symmetric, two = lo hi')
ap.add_argument('--no-trim', dest='trim', action='store_false',
                help='disable the per-panel upstream auto-trim (common x window)')
ap.add_argument('--trim-frac', type=float, default=0.02,
                help='auto-trim threshold as a fraction of the profile rise')
ap.add_argument('--trim-pad', type=float, default=3.5,
                help='freestream shown left of the turn-on point, in the x unit '
                     '(default 3.5)')
ap.add_argument('--fontsize', type=float, default=None,
                help='base font size in figure points (default 3.6*panel_width)')
ap.add_argument('--panel-width', type=float, default=7.0,
                help='width in inches per panel (default: 7)')
ap.add_argument('--ybot', type=float, default=-0.03,
                help='y-axis lower limit; profiles are normalized to 0 upstream, '
                     'so keep this just below zero (default -0.03)')
ap.add_argument('--aspect', type=float, default=1.0,
                help='panel height / width (default: 1.0, square)')
ap.add_argument('--wpad', type=float, default=0.2,
                help='tight_layout w_pad, horizontal gap between panels')
ap.add_argument('--hpad', type=float, default=0.6,
                help='tight_layout h_pad, vertical gap between rows')
a = ap.parse_args()

# Viridis samples at t = 0.25 / 0.50 / 0.72. The ascending order is meaningful:
# it tracks the order the quantities lead through the shock (rho lags, T_x
# leads). Validated all-pairs on white: CVD dE 17.3, normal-vision 19.0, both
# clear. TWO measured caveats, accepted deliberately:
#   * chroma 0.098 / 0.095 for the first two -- just under the 0.10 floor, i.e.
#     viridis's perceptual uniformity costs saturation and these read slightly
#     grey. Marginal (2-5%), not a collapse.
#   * #5ec962 is 2.04:1 on white -- relief is the in-panel legend.
# Swap to the saturated categorical set (#1baf7a/#eb6834/#2a78d6) if either
# bites in print.
C_RHO, C_T, C_TX = '#3b528b', '#21918c', '#5ec962'   # viridis dark->light
FS = a.fontsize if a.fontsize is not None else 3.6 * a.panel_width
XLO, XHI = (-a.xlim[0], a.xlim[0]) if len(a.xlim) == 1 else a.xlim[:2]

plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.size':        FS,
    'axes.labelsize':   FS * 1.35,
    'xtick.labelsize':  FS * 0.85,
    'ytick.labelsize':  FS * 0.85,
    'legend.fontsize':  FS,
    'axes.linewidth':   FS / 18.0,
    'xtick.major.width': FS / 18.0,
    'ytick.major.width': FS / 18.0,
    'xtick.major.size': FS / 3.0,
    'ytick.major.size': FS / 3.0,
    'xtick.minor.size': FS / 6.0,
    'ytick.minor.size': FS / 6.0,
    'xtick.minor.width': FS / 26.0,
    'ytick.minor.width': FS / 26.0,
})
LW = FS / 10.0
MS = FS * 3.0

SERIES = [(C_RHO, r'$\rho$'), (C_T, r'$T$'), (C_TX, r'$T_x$')]


def draw_panel(ax, M, bottom_row):
    C._set_mach(M)
    C.DATADIR = f'{a.data_root}/Ma{M}'
    print(f'Ma{M}: datadir={C.DATADIR}  DSMC={C.DSMC_DIR}')
    xm, nm, Tm, _, _ = C.load_mgme()
    xd, nd, Td       = C.load_dsmc()
    xtm, txm         = C.load_mgme_Tx()
    xtd, txd         = C.load_dsmc_Tx()

    sl = slice(None, None, a.stride)
    for (x_d, y_d), (x_m, y_m), (col, _) in (
            ((xd, nd), (xm, nm), SERIES[0]),
            ((xd, Td), (xm, Tm), SERIES[1]),
            ((xtd, txd), (xtm, txm), SERIES[2])):
        ax.plot(x_d, y_d, '-', color=col, lw=LW)
        ax.scatter(x_m[sl], y_m[sl], facecolors='none', edgecolors=col,
                   marker='o', s=MS, linewidths=LW * 0.6)

    # Upstream auto-trim: pull the left edge to where the profiles lift off the
    # freestream, so a compact shock doesn't carry a band of blank upstream.
    # Only tightens. NOTE: makes the x scale differ between panels.
    xlo = XLO
    if a.trim:
        on = [xx[np.abs(yy) > a.trim_frac].min()
              for xx, yy in ((xd, nd), (xd, Td), (xtd, txd))
              if (np.abs(yy) > a.trim_frac).any()]
        if on:
            xlo = min(XHI - 1e-6, max(XLO, min(on) - a.trim_pad))
    ax.set_xlim(xlo, XHI)

    # Headroom above the Tx overshoot, but only a sliver below the freestream:
    # these profiles are normalized to start at 0, so a symmetric margin wastes
    # ~10% of the panel on empty space under a flat line. Keep a small gap
    # (not exactly 0) so the upstream curves don't sit on the frame.
    ax.margins(y=0.10)
    ax.set_ylim(a.ybot, ax.get_ylim()[1])

    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    if bottom_row:
        ax.set_xlabel(r'$x / \lambda_\mu$')
    ax.text(0.04, 0.94, rf'$M_\infty = {M}$', transform=ax.transAxes,
            ha='left', va='top', fontsize=FS * 1.15)


ncols = a.ncols
nrows = int(np.ceil(len(a.machs) / ncols))
fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                         figsize=(a.panel_width * ncols,
                                  a.panel_width * a.aspect * nrows))

for i, M in enumerate(a.machs):
    r, c = divmod(i, ncols)
    draw_panel(axes[r][c], M, bottom_row=(r == nrows - 1))
for j in range(len(a.machs), nrows * ncols):       # blank any unused cells
    axes[j // ncols][j % ncols].axis('off')

# Quantity key in the first panel. Each swatch carries line + circle so it reads
# purely as a colour->quantity key; DSMC-vs-MGME belongs in the caption.
handles = [plt.Line2D([], [], color=col, lw=LW, marker='o', mfc='none',
                      mew=LW * 0.6, ms=MS**0.5, label=lab)
           for col, lab in SERIES]
axes[0][0].legend(handles=handles, loc='lower right', frameon=False,
                  fontsize=FS * 1.15, handlelength=1.8, borderaxespad=0.5)

fig.tight_layout(w_pad=a.wpad, h_pad=a.hpad)
fig.savefig(a.out)
print(f'Wrote {a.out}')
