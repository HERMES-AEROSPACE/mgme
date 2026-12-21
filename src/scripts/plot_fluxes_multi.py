"""Multi-Mach heat-flux + normal-stress panel: MGME (circles) vs DSMC (lines).

One subplot per Mach, each carrying BOTH normalized fluxes on a shared y-axis:
qx/(1/2 rho1 u1^3) in blue and tau_xx/(rho1 u1^2) in red. Reuses the loaders in
compare_dsmc.py (load_mgme_fluxes / load_dsmc_fluxes), so the normalization,
the density-midpoint centering and the N_AVG trailing-snapshot average are
whatever that module defines -- this script only arranges the panels.

x-axis unit (--xunit):
  'alsm' (default) -- the Alsmeyer / (16/5) Chapman-Enskog VISCOSITY mfp,
         lam_mu = (16/5) mu1 / (rho1 sqrt(2 pi R T1)) = 1.0299 mm. USE THIS.
         It is the shock-structure convention (Alsmeyer, Bird, the DSMC shock
         literature), it is what compare_dsmc / shock_thick / the Mach-sweep
         CSV already report, and it is anchored on the MEASURABLE viscosity --
         so MGME, DSMC and experiment are commensurable.
  'mfp'  -- the geometric mfp lam_1 = 1/(n1 sigma), sigma = pi d_ref^2
         (compare_dsmc's lam_ref, 1.2509 mm; the unit MGME's grid is natively
         stored in). Simpler formula, but d_ref is a VHS MODEL FIT PARAMETER,
         not a measurable, so lam_1 is not comparable across codes with a
         different d_ref. Also note 1/(n sigma) is the TEST-PARTICLE mfp; the
         equilibrium hard-sphere value most readers assume is 1/(sqrt(2) n
         sigma), a further 41% apart. If you use it, spell the formula out in
         the caption.

The loaders hand back x in Alsmeyer units for BOTH series, so 'mfp' is one
uniform rescale by lam_alsm/lam_ref ~ 1.2146 applied to each -- it stretches
the axis but cannot move the curves relative to each other. Do not mix the
two in one document: they differ by ~21%.

DSMC needs the stress-patched heat.dsmc (19 columns) in each Ma dir.

Combined figure vs --separate: the total width on the page is \textwidth either
way, so splitting does NOT by itself make the axes bigger. What it buys is
control of the GAP. Each panel needs room for its own y-tick labels and x-label,
and tight_layout will not let neighbours closer than that; with separate,
tightly-cropped files LaTeX sets the spacing and can even go negative:

    \begin{figure}[t]\centering
    \includegraphics[width=0.33\textwidth]{fluxes_Ma2_4_9_Ma2.pdf}\hspace{-3mm}%
    \includegraphics[width=0.33\textwidth]{fluxes_Ma2_4_9_Ma4.pdf}\hspace{-3mm}%
    \includegraphics[width=0.33\textwidth]{fluxes_Ma2_4_9_Ma9.pdf}
    \caption{...}\end{figure}

If you only want a modest tightening, stay combined and pass --wpad 0.2.

Run:
    PYTHONPATH=. python3 -m src.scripts.plot_fluxes_multi
    PYTHONPATH=. python3 -m src.scripts.plot_fluxes_multi --machs 2 4 9 \
        --data-root simulation_data_12g --out plots/fluxes_Ma2_4_9.pdf
"""
import argparse

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MaxNLocator, AutoMinorLocator

import src.scripts.compare_dsmc as C

ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
ap.add_argument('--machs', type=int, nargs='+', default=[2, 4, 9],
                help='Mach numbers, one panel each (default: 2 4 9)')
ap.add_argument('--data-root', default='simulation_data_12g',
                help='MGME sweep root; panels read <root>/Ma<M> '
                     '(default: the validated 12-group sweep)')
ap.add_argument('--out', default=None,
                help='output path (default: plots/fluxes_Ma<M>_<M>_....pdf)')
ap.add_argument('--stride', type=int, default=3,
                help='plot every Nth MGME cell as a marker (default: 3), so the '
                     'circles read as symbols rather than a solid band')
ap.add_argument('--xunit', choices=['alsm', 'mfp'], default='alsm',
                help="x unit: 'alsm' = Alsmeyer/CE viscosity mfp (default; the "
                     "shock-structure convention), 'mfp' = geometric 1/(n1 sigma)")
ap.add_argument('--xlim', type=float, nargs='+', default=[-12.0, 10.0],
                help='x range in the chosen --xunit. One value = symmetric '
                     'half-range; two = lo hi (default: -12 10 -- extra '
                     'upstream room, which frees the lower-LEFT corner for the '
                     'legend. Do not push lo much past -12: MGME data starts at '
                     'x~-10.3 (Ma2) / -11.8 (Ma9), so a wider frame shows a '
                     'DSMC-only strip with no circles in it.)')
ap.add_argument('--fontsize', type=float, default=None,
                help='base font size IN FIGURE POINTS. Default: 3.6*panel_width, '
                     'which holds the ON-PAGE size ~constant (~10pt at '
                     '\\includegraphics[width=\\textwidth], 3 panels) no matter '
                     'what --panel-width you pick. Override only to deviate '
                     'from that.')
ap.add_argument('--panel-width', type=float, default=7.0,
                help='width in inches per panel (default: 7)')
ap.add_argument('--aspect', type=float, default=1.0,
                help='panel height / width (default: 1.0, square)')
ap.add_argument('--no-trim', dest='trim', action='store_false',
                help='disable the per-panel upstream auto-trim and give every '
                     'panel the same x window (widths then comparable panel to '
                     'panel, at the cost of blank freestream in the low-Ma one)')
ap.add_argument('--trim-frac', type=float, default=0.02,
                help='auto-trim threshold as a fraction of the panel peak '
                     '(default 0.02)')
ap.add_argument('--trim-pad', type=float, default=1.5,
                help='padding left of the turn-on point, in --xunit (default 1.5)')
ap.add_argument('--separate', action='store_true',
                help='write ONE FILE PER MACH (<out-stem>_Ma<M>.pdf) instead of '
                     'a single combined figure, each cropped with '
                     "bbox_inches='tight'. Lets LaTeX set the inter-panel gap "
                     '(and squeeze it negative), which is the only way to get '
                     'the panels closer than tight_layout allows.')
ap.add_argument('--legend-all', action='store_true',
                help='with --separate, put the quantity legend on EVERY panel '
                     '(default: first only, for side-by-side placement)')
ap.add_argument('--ncols', type=int, default=None,
                help='combined-figure only: panels per row (default: all in one '
                     'row); e.g. --ncols 2 gives the 2x2 grid of plot_profiles_grid')
ap.add_argument('--hpad', type=float, default=0.6,
                help='combined-figure only: tight_layout h_pad between rows')
ap.add_argument('--wpad', type=float, default=0.2,
                help='combined-figure only: tight_layout w_pad, the horizontal '
                     'gap between panels in font-size units (default 0.2, '
                     'tight; 1.0 was the old roomier default)')
a = ap.parse_args()

# Pink pair, validated all-pairs on white: CVD dE 25.0, normal-vision 25.5 --
# both well clear, so the two curves separate on hue alone even for a
# red-green-blind reader (they are also separated by SIGN: tau_xx is entirely
# positive, q_x entirely negative). The dark magenta goes to tau_xx, the
# smaller-amplitude curve, so the weaker signal carries the heavier colour;
# #f87ea9 is 2.39:1 on white, relieved by the in-panel legend.
C_TAU, C_Q = '#ad017e', '#f87ea9'    # normal stress / heat flux
FS = a.fontsize if a.fontsize is not None else 3.6 * a.panel_width
XLO, XHI = (-a.xlim[0], a.xlim[0]) if len(a.xlim) == 1 else a.xlim[:2]

# Loaders return x in Alsmeyer mfp; convert both series together if asked.
if a.xunit == 'mfp':
    XSCALE = C.lam_alsmeyer / C.lam_ref          # ~1.2146
    XLABEL = r'$x / \lambda_1$'
else:
    XSCALE = 1.0
    XLABEL = r'$x / \lambda_\mu$'          # define in the caption, see docstring
out = a.out or 'plots/fluxes_Ma{}.pdf'.format('_'.join(str(m) for m in a.machs))

# Everything scales off --fontsize so the figure stays legible after LaTeX
# shrinks it. Line/marker/tick weights scale too -- large text next to hairline
# curves looks worse than either alone.
plt.rcParams.update({
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.size':        FS,
    'axes.labelsize':   FS * 1.35,     # x/lambda label, deliberately larger
    'xtick.labelsize':  FS * 0.85,     # numerals deliberately smaller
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
LW = FS / 10.0           # curve line width (matches plot_profiles_grid.py)
MS = FS * 3.0            # scatter marker area

def draw_panel(ax, M):
    """Draw one Mach's flux comparison onto ax."""
    C._set_mach(M)
    C.DATADIR = f'{a.data_root}/Ma{M}'
    print(f'Ma{M}: datadir={C.DATADIR}  DSMC={C.DSMC_DIR}')
    xm, qxm, txm = C.load_mgme_fluxes()
    xd, qxd, txd = C.load_dsmc_fluxes()
    xm, xd = xm * XSCALE, xd * XSCALE

    ax.plot(xd, qxd, '-', color=C_Q, lw=LW)
    ax.plot(xd, txd, '-', color=C_TAU, lw=LW)
    sl = slice(None, None, a.stride)
    ax.scatter(xm[sl], qxm[sl], facecolors='none', edgecolors=C_Q, marker='o',
               s=MS, linewidths=LW * 0.6)
    ax.scatter(xm[sl], txm[sl], facecolors='none', edgecolors=C_TAU, marker='o',
               s=MS, linewidths=LW * 0.6)

    # Upstream auto-trim: pull the left edge in to where this panel's curves
    # actually turn on, so a compact shock (low Ma) doesn't carry a band of
    # blank freestream. Only ever tightens -- never extends past --xlim.
    # CAVEAT: this makes the x SCALE differ between panels, so apparent widths
    # are no longer comparable across them. --no-trim restores a common window.
    xlo = XLO
    if a.trim:
        thr = a.trim_frac * max(abs(qxd).max(), abs(txd).max())
        on = [arr_x[np.abs(arr_y) > thr].min()
              for arr_x, arr_y in ((xd, qxd), (xd, txd), (xm, qxm), (xm, txm))
              if (np.abs(arr_y) > thr).any()]
        if on:
            xlo = min(XHI - 1e-6, max(XLO, min(on) - a.trim_pad))
            print(f'   trim: x in [{xlo:.2f}, {XHI:.2f}]  (span {XHI-xlo:.2f})')
    ax.set_xlim(xlo, XHI)
    ax.margins(y=0.10)                     # headroom so peaks clear the frame
    ax.xaxis.set_major_locator(MaxNLocator(5, integer=True))
    ax.yaxis.set_major_locator(MaxNLocator(5))
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.set_xlabel(XLABEL)

    # Mach tag, upper-left: free in every panel (both curves are ~0 that far
    # upstream) and it survives --separate, where a caption listing panels
    # left-to-right would not.
    ax.text(0.04, 0.94, rf'$M_\infty = {M}$', transform=ax.transAxes,
            ha='left', va='top', fontsize=FS * 1.15)

# Quantity key as a legend in the FIRST panel, lower-RIGHT: the q_x well decays
# well before the downstream edge, leaving that corner dead space. (Lower-LEFT
# was the free corner before the upstream auto-trim pulled the left edge in.)
# Each swatch carries BOTH styles
# (line + circle) so it reads as "this colour is this quantity" without
# implying the entry is one series or the other.
# NOTE: line-vs-circle (DSMC vs MGME) is keyed NOWHERE on the figure, nor are
# the panel Mach numbers -- both belong in the caption.
def add_legend(ax):
    # Bare symbols -- the normalizations (rho1 u1^2, 1/2 rho1 u1^3) are dropped
    # from the key and MUST be given in the caption instead.
    handles = [plt.Line2D([], [], color=C_TAU, lw=LW, marker='o', mfc='none',
                          mew=LW * 0.6, ms=MS**0.5, label=r'$\tau_{xx}$'),
               plt.Line2D([], [], color=C_Q, lw=LW, marker='o', mfc='none',
                          mew=LW * 0.6, ms=MS**0.5, label=r'$q_x$')]
    ax.legend(handles=handles, loc='lower right', frameon=False,
              fontsize=FS * 1.15, handlelength=1.8, borderaxespad=0.5)


figsize = (a.panel_width, a.panel_width * a.aspect)

if a.separate:
    # One file per Mach. bbox_inches='tight' crops the surrounding whitespace so
    # the pieces can be butted up close in LaTeX (see the docstring recipe).
    stem, ext = out.rsplit('.', 1)
    for i, M in enumerate(a.machs):
        fig, ax = plt.subplots(figsize=figsize)
        draw_panel(ax, M)
        if i == 0 and not a.legend_all:
            add_legend(ax)
        elif a.legend_all:
            add_legend(ax)
        fig.tight_layout()
        fig.savefig(f'{stem}_Ma{M}.{ext}', bbox_inches='tight')
        plt.close(fig)
        print(f'Wrote {stem}_Ma{M}.{ext}')
else:
    ncols = a.ncols or len(a.machs)
    nrows = int(np.ceil(len(a.machs) / ncols))
    fig, axes = plt.subplots(nrows, ncols, squeeze=False,
                             figsize=(figsize[0] * ncols, figsize[1] * nrows))
    axes = axes.ravel()
    for ax, M in zip(axes, a.machs):
        draw_panel(ax, M)
    for ax in axes[len(a.machs):]:                 # blank any unused cells
        ax.axis('off')
    for i in range(len(a.machs)):                  # x label on the bottom row only
        if i // ncols < nrows - 1 and i + ncols < len(a.machs):
            axes[i].set_xlabel('')
    add_legend(axes[0])
    fig.tight_layout(w_pad=a.wpad, h_pad=a.hpad)
    fig.savefig(out)
    print(f'Wrote {out}')
