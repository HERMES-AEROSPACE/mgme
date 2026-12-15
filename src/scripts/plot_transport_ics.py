"""Paper figure: the two anisotropic 0-D initial conditions, f^bi and f^hf.

    python -m src.scripts.plot_transport_ics
    python -m src.scripts.plot_transport_ics --out plots/transport_ics.png

WHAT THIS FIGURE CLAIMS
-----------------------
The BKW case is isotropic: its pressure tensor stays spherical and its heat
flux vanishes identically, so it cannot exercise either transport quantity.
The stress/heat-flux subsection introduces two counter-streaming-beam ICs for
that purpose, and this figure is what they look like. (BKW itself is drawn
elsewhere in the paper and is deliberately NOT repeated here.) Both are
normalized to the SAME macroscopic state as BKW -- n = 1, u = 0, T = 1, i.e.
the same five moments the solver transports -- so the equilibrium Maxwellian
drawn in each panel is not a different gas, it is the same five numbers with
the shape taken out. Everything separating the two curves in a panel is what
the closure has to represent and the five transported moments do not see.

COLUMNS ARE THE TWO CASES, ROWS ARE THE TWO VIEWS
-------------------------------------------------
  top     SLICE f(vx, 0, 0), a line through the origin. Weights each beam by
          (beta/pi)^(3/2).
  bottom  MARGINAL f(vx) = int f dvy dvz. Weights each beam by sqrt(beta/pi).

For f^bi the two beams share a beta, so the IC is separable and the two views
are the same shape rescaled -- the pair is shown anyway, because that
redundancy is exactly what fails in the column beside it. For f^hf the beams
carry different betas, so the cold beam loses a factor beta_c/beta_h = 3 of
its prominence on the way from the slice to the marginal: the slice is
dominated by the cold peak and reads as nearly single-peaked, while the
marginal shows the hot beam as a comparable shoulder. Which view is "the
distribution" is therefore a real question for f^hf and not one for f^bi.

READING THE COLOURS
-------------------
Per paper_style: the reference is neutral ink with no markers, the method's own
object is violet. Here the reference is the equilibrium Maxwellian at the
shared (n, u, T) -- the thing each IC is a departure FROM -- and the violet
carries the IC. No panel titles, beam decompositions or moment annotations are
drawn; the caption carries the case names and the deviator / heat-flux values
(1, 0 for f^bi and 1/2, 0.5893 for f^hf).

THE BEAM DECOMPOSITION IS CHECKED, NOT DRAWN
-------------------------------------------
Both ICs are sums of two Maxwellians. main() rebuilds each IC from its beam
parameters and cross-checks it against physics.initial_conditions' own
bimodal/heat_flux to machine precision before plotting, so the figure cannot
drift from the IC the solver actually runs.
"""
import argparse
import os

import numpy as np

from ..physics import initial_conditions as IC
from .paper_style import STYLE, PANEL_W, INK, LW, RAMP_DARK

LEGEND_FS = 0.70
IC_COLOR = RAMP_DARK
# Headroom above the tallest curve in a row. Matplotlib's autoscale leaves the
# peak nearly touching the frame, which puts the legend on top of f^bi's left
# peak; this buys the gap back without changing what the panels share.
Y_HEADROOM = 1.12

# Each case is its beams: (weight, drift along x, beta). Both ICs are sums of
# isotropic Maxwellians displaced along x, so this one form covers them and
# the equilibrium reference alike. Values match the IC functions' own
# signature defaults.
CASES = (
    dict(
        key='bimodal',
        f3=IC.bimodal,
        fm=IC.bimodal_marginal_x,
        beams=[(0.5, 1.0, 3.0),
               (0.5, -1.0, 3.0)],
    ),
    dict(
        key='heat_flux',
        f3=IC.heat_flux,
        fm=IC.heat_flux_marginal_x,
        beams=[(0.5, 1.0/np.sqrt(2.0), 1.0),
               (0.5, -1.0/np.sqrt(2.0), 3.0)],
    ),
)

VIEWS = (
    dict(key='slice', ylabel=r'$f(v_x, 0, 0)$',
         beam=lambda v, w, u, b: w * (b/np.pi)**1.5 * np.exp(-b*(v - u)**2)),
    dict(key='marginal', ylabel=r'$f(v_x)$',
         beam=lambda v, w, u, b: w * np.sqrt(b/np.pi) * np.exp(-b*(v - u)**2)),
)

# The equilibrium each IC shares: n = 1, u = 0, T = 1 in the code's units
# (T = 2 m2 / 3n with m2 = <v^2>), which is beta = 1 in the beam form.
EQUILIBRIUM = (1.0, 0.0, 1.0)


def check_beams(case, v):
    """Largest relative gap between the beam sum and the IC module's own f.

    Both views are checked, since they weight the beams differently.
    """
    worst = 0.0
    for view in VIEWS:
        mine = sum(view['beam'](v, w, u, b) for w, u, b in case['beams'])
        theirs = (case['f3'](v, 0.0, 0.0) if view['key'] == 'slice'
                  else case['fm'](v))
        worst = max(worst, np.max(np.abs(mine - theirs) / np.max(theirs)))
    return worst


def make_figure(vmax, npts, path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    from matplotlib.ticker import AutoMinorLocator

    plt.rcParams.update(STYLE)
    v = np.linspace(-vmax, vmax, npts)
    nrow, ncol = len(VIEWS), len(CASES)
    fig, axes = plt.subplots(nrow, ncol,
                             figsize=(ncol * PANEL_W, nrow * PANEL_W))
    axes = np.asarray(axes).reshape(nrow, ncol)

    for j, case in enumerate(CASES):
        gap = check_beams(case, v)
        print(f"{case['key']:>10s}: beam form matches "
              f"initial_conditions to {gap:.1e}")
        assert gap < 1e-12, f"{case['key']}: beam decomposition disagrees"

        for i, view in enumerate(VIEWS):
            ax = axes[i, j]
            # The reference first, so the IC draws over it.
            ax.plot(v, view['beam'](v, *EQUILIBRIUM), color=INK, lw=LW,
                    label='Equilibrium')
            total = (case['f3'](v, 0.0, 0.0) if view['key'] == 'slice'
                     else case['fm'](v))
            ax.plot(v, total, color=IC_COLOR, lw=LW * 1.6, label='IC')

            ax.set_xlabel(r'$\hat{\eta}_x$')
            ax.set_ylabel(view['ylabel'])
            ax.set_xlim(-vmax, vmax)
            ax.set_ylim(bottom=0.0)

    # Shared y-limits ALONG each row: the columns are meant to be read against
    # each other, and per-panel autoscale would hide that the cold peak of
    # f^hf is as tall as both beams of f^bi in the slice and not in the
    # marginal -- which is the whole point of showing two views.
    for i in range(nrow):
        top = Y_HEADROOM * max(t for ax in axes[i, :]
                               for t in [max(line.get_ydata().max()
                                             for line in ax.get_lines())])
        for ax in axes[i, :]:
            ax.set_ylim(0.0, top)

    for ax in axes.reshape(-1):
        ax.set_box_aspect(1.0)
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
    # One legend for the whole figure: the two colours mean the same thing in
    # every panel. f^bi is symmetric, so its top-left corner is clear.
    axes[0, 0].legend(frameon=False, loc='upper left',
                      handlelength=1.8, handletextpad=0.5,
                      borderaxespad=0.3, labelspacing=0.3,
                      fontsize=plt.rcParams['font.size'] * LEGEND_FS)

    fig.tight_layout(w_pad=1.0)
    os.makedirs(os.path.dirname(path) or '.', exist_ok=True)
    fig.savefig(path, bbox_inches='tight')
    print(f'wrote {path}')
    plt.close(fig)


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument('--out', default=os.path.join('plots', 'transport_ics.pdf'))
    ap.add_argument('--vmax', type=float, default=3.0,
                    help='half-width of the velocity axis; the default is the '
                         'domain the 0-D runs actually hold (MASTER_GRID)')
    ap.add_argument('--npts', type=int, default=1201)
    args = ap.parse_args(argv)
    make_figure(args.vmax, args.npts, args.out)


if __name__ == '__main__':
    main()
