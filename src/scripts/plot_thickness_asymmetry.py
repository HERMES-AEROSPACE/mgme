"""Combined shock-structure summary: inverse thickness and asymmetry vs Mach.

Two panels sharing the x axis (M_inf):
  left   lam_mu / Delta   -- inverse shock thickness (bigger = thinner shock)
  right  Q                -- density-profile asymmetry (see shock_asymmetry.py)

Both panels are computed from the SAME runs and the SAME loaders as the rest of
the paper figures (compare_dsmc.load_mgme / load_dsmc over shock_asymmetry.SWEEP
= simulation_data_12g/Ma2..10 vs Panesi/dsmc_sweep). In particular the thickness
is recomputed here rather than read from mach_sweep_results.csv: the CSV is
APPENDED to by every sweep run and its header is misaligned, so it accumulates
stale rows. Recomputing reproduces the validated numbers (Ma2 -4.3%, Ma3-10
within +-1.8% of DSMC).

Thickness convention: max|d(rho)/dx| on the ANALYTIC-RH-normalized MGME profile
(compare_dsmc.inverse_thickness), in Alsmeyer / (16/5) Chapman-Enskog viscosity
mfp. DSMC's dsmc.dat is already analytic-RH normalized, so its own curve is the
metric. Optional Alsmeyer EXPERIMENTAL points overlay the left panel only --
they are already lam/Delta in argon's own viscosity, which is the same
model-own-viscosity convention (see shock_thick.py's header).

Styling is imported from shock_asymmetry.STYLE so all the paper figures stay in
sync.

Run:
    python3 -m src.scripts.plot_thickness_asymmetry
    python3 -m src.scripts.plot_thickness_asymmetry --exp   # + Alsmeyer points
"""
import argparse
import math
from pathlib import Path

import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import AutoMinorLocator

from . import compare_dsmc as C
from . import shock_asymmetry as A
from .shock_asymmetry import STYLE, PANEL_W, FS, LW, MS

REPO = Path(__file__).resolve().parents[2]
ALSMEYER = REPO / 'plots' / 'shock_thick' / 'alsmeyer.txt'

# DSMC is the REFERENCE, not a peer series, so it takes neutral ink rather than
# spending a hue. The MGME group counts are a refinement LADDER (order carries
# meaning), so per the categorical/ordinal rule they take one hue stepped
# light->dark instead of two unrelated colours -- the reader sees the ordering in
# the colour, and a later 16g run just takes the next step (blue 600 #184f95).
C_DSMC = '#0b0b0b'                   # primary ink
C_MGME = '#4a3aa7'                   # violet, dark step  (12g)
C_MGME_COARSE = '#9085e9'            # violet, light step (7g)
C_EXP = '#eb6834'                    # orange (experiment, when --exp)
# The violet ramp validates as ordinal (monotone L, gap >= 0.06, light end
# 3.05:1 on white, hue spread 3 deg). Blue is NOT used here -- it belongs to
# T_x in the profile figure, so no hue carries two meanings across the set.

# MGME group-count variants shown on the THICKNESS panel. Group count sets the
# thickness offset (project_groups_thicken_shock): more groups build a bimodal
# f(vx) -> more anisotropy + heat flux -> a thicker shock. The coarse run comes
# out 2-5% THIN (high lam/Delta), the fine one lands within ~1.8% of DSMC. The
# asymmetry panel uses the primary (fine) run only.
#
# The first field is an internal KEY, not the legend text. The directory names
# ("_7g", "_12g") are nicknames for the REQUESTED resolution and do not match
# the leaf count actually realized: initial_splits + force_zero_split + initial
# refinement depend on the IC, so the fine sweep runs 13-15 groups (never 12)
# and the coarse one 7-8. Curves are therefore labelled by REFINEMENT LEVEL,
# not group count: the level is the AMR knob that was actually held fixed
# across the sweep (max_depth), so it is one number per curve, whereas the leaf
# count is a Mach-dependent consequence of it. Derived from the bounds files by
# _run_label() so it cannot drift away from the data again.
GROUP_RUNS = [
    ('fine',   'simulation_data_12g', C_MGME,        '--', 'o'),
    ('coarse', 'simulation_data_7g',  C_MGME_COARSE, '-.', 's'),
]
PRIMARY = 'simulation_data_12g'      # run used for the asymmetry panel


def _leaf_count(root, mach):
    """Number of velocity groups actually present in a run's latest snapshot."""
    import re
    paths = Path(f'{root}/Ma{mach}').glob('bounds*.npy')
    steps = {int(m.group(1)): p for p in paths
             if (m := re.search(r'bounds(\d+)\.npy$', p.name))}
    if not steps:
        return None
    return int(np.load(steps[max(steps)]).shape[0])


def _run_label(root, machs):
    """Legend text for a run, by AMR refinement level: 'MGME $L=4$'.

    Splits are binary on one axis (split_axes=[0]) and capped at max_depth, so
    a run with level L holds at most 2^L leaves and in practice fills nearly
    all of them -- level = ceil(log2(leaves)) recovers it. That is stable
    across the sweep (coarse = 3, fine = 4 at every Mach) where the raw leaf
    count is not (7-8 and 13-15), because the level is the knob that was held
    fixed and the count is what the IC-dependent refinement made of it.

    NOTE: max_depth is not stored in the snapshots, so this is inferred from
    the leaf count rather than read back. It agrees with config_1d's
    max_depth=3 for the coarse sweep. Saving the AMR settings alongside the
    run would let this be read directly instead.
    """
    ls = sorted({math.ceil(math.log2(n)) for M in machs
                 if (n := _leaf_count(root, M))})
    if not ls:
        return f'MGME ({Path(root).name})'
    lvl = f'{ls[0]}' if ls[0] == ls[-1] else f'{ls[0]}–{ls[-1]}'
    return rf'MGME $L={lvl}$'


def collect(machs):
    """Per-Mach inverse thickness (DSMC + each GROUP_RUNS variant) and Q."""
    rows = []
    for M in machs:
        C._set_mach(M)
        xd, nd, _Td = C.load_dsmc()
        rec = dict(M=M, th_d=C.inverse_thickness(xd, nd),
                   Q_d=A.asymmetry_Q_area(xd, nd), th={})
        for label, root, *_ in GROUP_RUNS:
            C.DATADIR = f'{root}/Ma{M}'
            xm, nm, _Tm, nm_RH, _TRH = C.load_mgme()
            rec['th'][label] = C.inverse_thickness(xm, nm_RH)  # analytic-RH norm
            if root == PRIMARY:
                rec['Q_m'] = A.asymmetry_Q_area(xm, nm)   # unclipped: flat plateau
        rows.append(rec)
        th = '  '.join(f'{lab}={rec["th"][lab]:.4f} '
                       f'({100*(rec["th"][lab]-rec["th_d"])/rec["th_d"]:+.2f}%)'
                       for lab, *_ in GROUP_RUNS)
        print(f'  Ma{M}:  DSMC={rec["th_d"]:.4f}  {th}   '
              f'Q MGME={rec["Q_m"]:.3f} DSMC={rec["Q_d"]:.3f} '
              f'({rec["Q_m"]-rec["Q_d"]:+.3f})')
    return rows


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[0])
    ap.add_argument('--machs', type=int, nargs='+', default=sorted(A.SWEEP))
    ap.add_argument('--exp', action='store_true',
                    help='overlay the Alsmeyer experimental points on the left '
                         'panel. OFF by default: they sit well below both codes '
                         '(different gas/viscosity behaviour, VHS omega=0.7 vs '
                         'real argon -- see shock_thick.py), so including them '
                         'both stretches the y range and invites the reading '
                         'that MGME and DSMC each disagree with experiment.')
    ap.add_argument('--ypad', type=float, default=0.6,
                    help='extra y range as a fraction of the data span, added '
                         'to EACH side (default 0.6). Autoscale (0.0) fills the '
                         'panel with the MGME-DSMC gap and so magnifies it -- '
                         'padding pulls the curves back to a smoother, less '
                         'dramatic shape. Cosmetic only: it changes how big the '
                         'differences LOOK, not what they are.')
    ap.add_argument('--out', default='plots/thickness_asymmetry_vs_mach.pdf')
    args = ap.parse_args()

    plt.rcParams.update(STYLE)
    rows = collect(args.machs)
    Ms = [r['M'] for r in rows]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(2 * PANEL_W, PANEL_W))

    # ---- left: inverse thickness -------------------------------------------
    if args.exp and ALSMEYER.exists():
        ref = np.loadtxt(ALSMEYER)
        o = np.argsort(ref[:, 0])
        ax1.plot(ref[o, 0], ref[o, 1], marker='s', ls='none', color=C_EXP,
                 ms=MS**0.5 * 0.8, mfc='none', mew=LW * 0.6,
                 alpha=0.9, label='Alsmeyer (exp.)')
    ax1.plot(Ms, [r['th_d'] for r in rows], '-o', color=C_DSMC, lw=LW,
             ms=MS**0.5, label='DSMC')
    for key, root, color, ls, marker in GROUP_RUNS:
        ax1.plot(Ms, [r['th'][key] for r in rows], ls=ls, marker=marker,
                 color=color, lw=LW, ms=MS**0.5, mfc='white', mew=LW * 0.6,
                 label=_run_label(root, Ms))
    ax1.set_ylabel(r'$\lambda_\mu / \Delta$')

    # ---- right: asymmetry ---------------------------------------------------
    ax2.axhline(1.0, color='gray', lw=LW * 0.4, ls=':')   # symmetric reference
    ax2.plot(Ms, [r['Q_d'] for r in rows], '-o', color=C_DSMC, lw=LW,
             ms=MS**0.5, label='DSMC')
    # Same label as the thickness panel: identical colour must mean an
    # identical series across panels.
    ax2.plot(Ms, [r['Q_m'] for r in rows], '--o', color=C_MGME, lw=LW,
             ms=MS**0.5, mfc='white', mew=LW * 0.6,
             label=_run_label(PRIMARY, Ms))
    ax2.set_ylabel(r'$Q$')

    # Widen the y range beyond the data span (see --ypad).
    th_all = [r['th_d'] for r in rows]
    for label, *_ in GROUP_RUNS:
        th_all += [r['th'][label] for r in rows]
    for ax, vals in ((ax1, th_all),
                     (ax2, [r['Q_m'] for r in rows] + [r['Q_d'] for r in rows])):
        lo, hi = min(vals), max(vals)
        pad = args.ypad * (hi - lo)
        ax.set_ylim(lo - pad, hi + pad)

    for ax in (ax1, ax2):
        ax.set_xlabel(r'$M_\infty$')
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        ax.legend(frameon=False, loc='lower right', fontsize=FS * 0.85)

    fig.tight_layout(w_pad=0.6)
    fig.savefig(args.out)
    print(f'\nWrote {args.out}')


if __name__ == '__main__':
    main()
