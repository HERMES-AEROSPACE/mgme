"""Shock density-profile ASYMMETRY: MGME vs DSMC (Panesi rshock).

A kinetic shock is not point-symmetric: the density profile rises more
gradually on the cold upstream side than it falls into the hot downstream
side, so the point of maximum slope sits DOWNSTREAM of the half-density
point. Dimensionless ways to quantify that (all scale-free, so no mean-free-
path convention enters -- this is pure profile SHAPE):

  * Area-ratio asymmetry (the PLOTTED metric), x=0 at the density midpoint:
        Q = int_{-inf}^{0} rho dx / int_{0}^{inf} (1 - rho) dx
    numerator = area under the rising profile upstream; denominator = the
    downstream density-deficit area. Q = 1 is symmetric; Q > 1 means the
    upstream approach carries more area than the downstream relaxation.

  * Asymmetry quotient (Alsmeyer / Pham-Van-Diep convention), printed for ref
        Q_x = (x_0.5 - x_0.1) / (x_0.9 - x_0.1)     (0.5 = symmetric)

  * Gradient-peak density  rho*_g = rho_norm at argmax|d rho/dx|.
    The density value where the profile is steepest; ~0.55-0.58 for a real
    shock (would be exactly the profile's inflection). Complementary to Q:
    rho*_g > 0.5 <=> Q < 0.5.

Because both are pure shape metrics on the 0->1 normalized profile, the x
length unit cancels -- MGME and DSMC are directly comparable with no
Alsmeyer/VHS mfp rescaling needed. We still reuse compare_dsmc's loaders
(they give clean own-asymptote / analytic-RH normalized profiles centered on
the density midpoint).

Run:
  # Q-vs-Mach sweep over the archived Ma2..Ma9 runs (both codes):
  python3 -m src.scripts.shock_asymmetry
  # single-Mach density + gradient overlay (shows the asymmetric shape):
  python3 -m src.scripts.shock_asymmetry --mach 9 --profile

Outputs into plots/:
  shock_asymmetry_vs_mach.pdf    (sweep)
  shock_asymmetry_Ma{N}.pdf      (single-Mach profile+gradient, with --profile)
"""
import os

import numpy as np
from matplotlib import pyplot as plt
from matplotlib.ticker import AutoMinorLocator

from . import compare_dsmc as C

_trap = getattr(np, 'trapezoid', np.trapz)   # np>=2 renamed trapz->trapezoid

# ---- shared paper style (matches plot_fluxes_multi.py / plot_profiles_grid.py)
# Sizes are in FIGURE points and scale off the panel width, so the on-page size
# stays put after \includegraphics shrinks the figure. Keep these in sync with
# the other two scripts if you retune them there.
PANEL_W = 7.0                 # inches
FS = 3.6 * PANEL_W            # base font size
LW = FS / 10.0                # curve line width
MS = FS * 3.0                 # scatter marker area

STYLE = {
    'font.family': 'serif',
    'mathtext.fontset': 'cm',
    'font.size':         FS,
    'axes.labelsize':    FS * 1.35,
    'xtick.labelsize':   FS * 0.85,
    'ytick.labelsize':   FS * 0.85,
    'legend.fontsize':   FS,
    'axes.linewidth':    FS / 18.0,
    'xtick.major.width': FS / 18.0,
    'ytick.major.width': FS / 18.0,
    'xtick.major.size':  FS / 3.0,
    'ytick.major.size':  FS / 3.0,
    'xtick.minor.size':  FS / 6.0,
    'ytick.minor.size':  FS / 6.0,
    'xtick.minor.width': FS / 26.0,
    'ytick.minor.width': FS / 26.0,
}

# MGME snapshot dir per Mach for the sweep. Uses the validated post-tau_xx-fix
# 12-group runs (project_groups_thicken_shock / project_mgme_dsmc_mach_validation:
# 12g within +-1.7% of DSMC for Ma3-10). Extend/edit as new runs land.
SWEEP = {
    2: 'simulation_data_12g/Ma2',
    3: 'simulation_data_12g/Ma3',
    4: 'simulation_data_12g/Ma4',
    5: 'simulation_data_12g/Ma5',
    6: 'simulation_data_12g/Ma6',
    7: 'simulation_data_12g/Ma7',
    8: 'simulation_data_12g/Ma8',
    9: 'simulation_data_12g/Ma9',
    10: 'simulation_data_12g/Ma10',
}


# --------------------------------------------------------------- shape metrics
def _x_at_level(x, f, level):
    """First x (scanning upstream->downstream) where the profile f crosses
    `level`, by linear interpolation. Robust to a small BC overshoot in the
    downstream tail (we take the FIRST crossing, inside the transition, not a
    global inverse) and to mild non-monotone MC noise."""
    for i in range(len(f) - 1):
        lo, hi = f[i], f[i + 1]
        if (lo - level) * (hi - level) <= 0 and hi != lo:
            w = (level - lo) / (hi - lo)
            return x[i] + w * (x[i + 1] - x[i])
    raise ValueError(f'profile never crosses {level}')


def asymmetry_Q(x, rho_norm):
    """Q = (x_0.5 - x_0.1)/(x_0.9 - x_0.1) on a 0->1 normalized profile."""
    x10 = _x_at_level(x, rho_norm, 0.1)
    x50 = _x_at_level(x, rho_norm, 0.5)
    x90 = _x_at_level(x, rho_norm, 0.9)
    return (x50 - x10) / (x90 - x10)


def asymmetry_Q_area(x, rho_norm, clip=False):
    """Area-ratio asymmetry, with x=0 the density midpoint (profiles are
    centered on the rho=0.5 crossing already):

        Q = int_{-inf}^{0} rho(x) dx / int_{0}^{inf} (1 - rho(x)) dx

    Numerator = area UNDER the rising profile on the upstream (x<0) side;
    denominator = area of the density DEFICIT (1-rho) on the downstream (x>0)
    side. Both integrands vanish at the far ends (rho->0 upstream, rho->1
    downstream), so the result is dominated by the transition and is
    insensitive to domain extent. Q=1 for a symmetric profile; Q>1 when the
    upstream approach carries more area than the downstream relaxation.

    clip caps rho at 1 before integrating. It defaults to FALSE: the downstream
    plateau is now flat, so there is no artifact left to remove.

    History -- clip used to default True. Under the old characteristic BC the
    outlet cells overshot the plateau by ~1%, putting a spurious NEGATIVE patch
    in the deficit integral and inflating Q by a ~constant +0.02 (~10% of the
    signal at high Mach, ~100% of it at Ma2). With the tau_xx quadrature fix +
    kinetic BC that overshoot is gone: measured over simulation_data_12g/Ma2-10
    (2026-07-21) max(rho*-1) is +0.0002..+0.0014 and the last-5-cell mean sits
    within +-0.2% of 1.0 with RANDOM SIGN -- i.e. MC noise, not a bias. The
    clip now moves Q by only +0.000..+0.010 (mean +0.003), ~3% of the +-0.06-0.10
    snapshot sigma. Clipping a symmetric noise band is a one-sided operation, so
    leaving it on would add a small positive bias for no benefit.

    Pass clip=True to reproduce older numbers or to process pre-fix runs."""
    x = np.asarray(x, float)
    rho = np.asarray(rho_norm, float)
    if clip:
        rho = np.minimum(rho, 1.0)
    order = np.argsort(x)
    x, rho = x[order], rho[order]
    r0 = float(np.interp(0.0, x, rho))                  # ~0.5 by centering
    left = x < 0.0
    xl = np.concatenate([x[left], [0.0]])
    rl = np.concatenate([rho[left], [r0]])
    right = x > 0.0
    xr = np.concatenate([[0.0], x[right]])
    rr = np.concatenate([[r0], rho[right]])
    num = float(_trap(rl, xl))                          # int_{xmin}^0 rho dx
    den = float(_trap(1.0 - rr, xr))                    # int_0^{xmax} (1-rho) dx
    return num / den


def gradient_peak_density(x, rho_norm):
    """rho_norm at the location of max |d rho/dx| (excludes the 2 edge cells,
    matching compare_dsmc.inverse_thickness)."""
    g = np.abs(np.gradient(rho_norm, x))
    g[:2] = 0.0
    g[-2:] = 0.0
    return float(rho_norm[int(np.argmax(g))])


# ----------------------------------------------------------------- data access
def mgme_density(datadir):
    """(x_centered, n_norm) for an MGME run dir, own-asymptote normalized."""
    old = C.DATADIR
    C.DATADIR = datadir
    try:
        x, n_norm, _T, _nRH, _TRH = C.load_mgme()
    finally:
        C.DATADIR = old
    return x, n_norm


def mgme_Q_ensemble(datadir, steady_frac=0.45, clip=True):
    """Per-snapshot area-ratio Q over the steady window -> (mean, std, n).

    The single-window Q from mgme_density() is NOT a resolved measurement: Q
    wanders snapshot-to-snapshot (correlated MC unsteadiness) by sigma~0.06-0.10,
    comparable to the whole MGME-DSMC gap, and the windowed mean even brackets
    DSMC (last-10 below, last-40 above at Ma10). So the sweep plots this
    ensemble mean +- snapshot std as an honest error bar instead of a bare point.

    Each snapshot is normalized and re-centered on ITS OWN rho=0.5 (matching
    load_mgme's trimmed-bulk own-asymptote convention) BEFORE Q is computed --
    centering the time-average instead would smear the drifting shock.
    steady_frac = fraction of the run (from the end) treated as steady.

    clip DEFAULTS TRUE HERE even though asymmetry_Q_area now defaults False.
    Different job: on the averaged profile the clip removes a (now absent) BC
    overshoot and is worth ~0.005; here it STABILIZES A RATIO. A single snapshot
    is ~sqrt(N_AVG) noisier than the 10-snapshot average, enough that downstream
    rho swings either side of 1 and the denominator int(1-rho)dx partially
    cancels, so Q spikes. Measured 2026-07-21 over Ma2-10: turning the clip off
    inflates the ensemble sigma 3-14x (Ma2: 0.101 -> 1.400) and drags the mean
    with it (1.061 -> 1.707), while the averaged-profile Q moves by <0.005.
    NOTE this makes the ensemble mean a mean-of-ratios with a noisy denominator,
    which is biased high by Jensen regardless of clipping -- it sits ~0.1 above
    the averaged-profile Q. Treat the error bar as a spread indicator, not a
    calibrated CI."""
    import glob
    import re as _re
    steps = sorted(int(_re.search(r'U(\d+)\.npy', os.path.basename(p)).group(1))
                   for p in glob.glob(os.path.join(datadir, 'U*.npy')))
    steps = steps[int(len(steps) * (1.0 - steady_frac)):]
    x = (np.linspace(*C.PHYS_SPACE['xj_range'], C.PHYS_SPACE['num_xj'])
         * (C.lam_ref / C.lam_alsmeyer))
    TRIM_BC, BULK_WIN = 5, 30                            # matches load_mgme
    Qs = []
    for s in steps:
        n = np.load(os.path.join(datadir, f'U{s}.npy')).sum(axis=1)[:, 0]
        n_up = n[:5].mean()
        n_dn = float(np.median(n[-(TRIM_BC + BULK_WIN):-TRIM_BC]))
        n_norm = (n - n_up) / (n_dn - n_up)
        xc = C._center_on_half(x, n_norm)
        try:
            Qs.append(asymmetry_Q_area(xc, n_norm, clip=clip))
        except ValueError:
            pass                                        # skip a snapshot that never crosses a level
    Qs = np.array(Qs)
    return float(Qs.mean()), float(Qs.std()), len(Qs)


def dsmc_density(dsmc_dir):
    """(x_centered, rho_norm) for a DSMC sweep dir (already 0->1 normalized)."""
    x, rho, _Tt = C.load_dsmc(dsmc_dir)
    return x, rho


# ----------------------------------------------------------------- sweep plot
def run_sweep(machs):
    rows = []
    for M in machs:
        C._set_mach(M)                       # RH endpoints + DSMC_DIR for this Mach
        xm, nm = mgme_density(SWEEP[M])
        xd, nd = dsmc_density(C.DSMC_DIR)
        Qm, Qd = asymmetry_Q_area(xm, nm), asymmetry_Q_area(xd, nd)    # unclipped
        Qm_mean, Qm_std, nsnap = mgme_Q_ensemble(SWEEP[M])             # honest error bar
        rm, rd = gradient_peak_density(xm, nm), gradient_peak_density(xd, nd)
        rows.append((M, Qm, Qd, rm, rd, Qm_mean, Qm_std, nsnap))
        sig = abs(Qm_mean - Qd) / Qm_std if Qm_std else float('nan')
        print(f'  Ma{M}:  Q_area MGME={Qm_mean:.3f}+-{Qm_std:.3f} (N={nsnap})  '
              f'DSMC={Qd:.3f}   dQ={Qm_mean-Qd:+.3f} = {sig:.1f} sigma'
              f'   [1-window MGME={Qm:.3f}]   rho*_grad MGME={rm:.3f} DSMC={rd:.3f}')

    Ms = [r[0] for r in rows]
    Qd = [r[2] for r in rows]
    Qm_win = [r[1] for r in rows]     # Q from the N_AVG-averaged profile

    # Plots the SINGLE-WINDOW Q (Q of the N_AVG=10-snapshot averaged profile),
    # not the per-snapshot ensemble mean. The ensemble is still computed and
    # printed, but its mean is a mean-of-ratios and sits ~0.1 high from Jensen
    # bias (see mgme_Q_ensemble); the averaged-profile value has no such bias.
    fig, ax = plt.subplots(figsize=(PANEL_W, PANEL_W))
    # Q=1 reference: drawn but NOT in the legend (the caption says what it is).
    ax.axhline(1.0, color='gray', lw=LW * 0.4, ls=':')
    # Same encoding as plot_thickness_asymmetry: DSMC = neutral reference ink,
    # MGME = the violet group-count ramp (dark step = the 12g primary run).
    ax.plot(Ms, Qd, '-o', color='#0b0b0b', lw=LW, ms=MS**0.5,
            label='DSMC')
    ax.plot(Ms, Qm_win, '--o', color='#4a3aa7', lw=LW, ms=MS**0.5, mfc='white',
            mew=LW * 0.6, label='MGME 12g')
    ax.set_xlabel(r'$M_\infty$')
    ax.set_ylabel(r'$Q$')
    ax.xaxis.set_minor_locator(AutoMinorLocator())
    ax.yaxis.set_minor_locator(AutoMinorLocator())
    ax.legend(frameon=False, loc='lower right')
    fig.tight_layout()
    out = 'plots/shock_asymmetry_vs_mach.pdf'
    fig.savefig(out)
    print(f'\nWrote {out}')
    return rows


# -------------------------------------------------------- single-Mach profile
TRIM_BC = 5   # # of outlet cells the loaders exclude from the bulk plateau; the
              # BC overshoot lives here (matches compare_dsmc's TRIM_BC)


def run_profile(M, xlim=15.0, datadir=None):
    """Density + gradient overlay, MGME vs DSMC. xlim<=0 shows the FULL MGME
    domain (both panels) so the downstream outlet-BC density overshoot is
    visible; the last TRIM_BC cells (clipped by the metric) are shaded and the
    rho=1 plateau is drawn as a reference. datadir overrides the MGME run dir
    (default SWEEP[M]) -- e.g. a matched-reservoir run with a flat plateau."""
    C._set_mach(M)
    src = datadir or SWEEP[M]
    xm, nm = mgme_density(src)
    xd, nd = dsmc_density(C.DSMC_DIR)
    Qm = asymmetry_Q_area(xm, nm)                       # unclipped (reported)
    Qm_clip = asymmetry_Q_area(xm, nm, clip=True)       # legacy, for reference
    Qd = asymmetry_Q_area(xd, nd)
    gm = np.gradient(nm, xm)
    gd = np.gradient(nd, xd)

    full = xlim <= 0
    xlo, xhi = (xm.min(), xm.max()) if full else (-xlim, xlim)
    # index range of the shaded BC region (last TRIM_BC cells, in x order)
    xbc = np.sort(xm)[-TRIM_BC]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    # ---- density: line WITH per-cell markers so the outlet cells are visible
    ax1.plot(xm, nm, '-o', color='black', lw=1.4, ms=3, label='MGME (per cell)')
    ax1.scatter(xd[::3], nd[::3], facecolors='none', edgecolors='tab:red',
                marker='s', s=26, label='DSMC (rshock)')
    ax1.axhline(1.0, color='tab:green', lw=1.0, ls='--',
                label=r'$\rho^*=1$ (RH plateau)')
    ax1.axvspan(xbc, xm.max(), color='orange', alpha=0.15,
                label=f'clipped BC cells (last {TRIM_BC})')
    for lvl in (0.1, 0.5, 0.9):
        ax1.axhline(lvl, color='gray', lw=0.4, ls=':')
    ax1.set_xlabel(r'$x / \lambda_{\rm alsm}$')
    ax1.set_ylabel(r'$\rho^*$')
    ax1.set_title(f'Ma {M:.0f} density   Q={Qm:.3f}  '
                  f'Q(clip)={Qm_clip:.3f}  DSMC={Qd:.3f}')
    ax1.set_xlim(xlo, xhi); ax1.legend(fontsize=8)
    # inset zoom on the downstream plateau to expose the ~1% overshoot
    axin = ax1.inset_axes([0.55, 0.12, 0.42, 0.4])
    axin.plot(xm, nm, '-o', color='black', lw=1.2, ms=3)
    axin.axhline(1.0, color='tab:green', lw=1.0, ls='--')
    axin.axvspan(xbc, xm.max(), color='orange', alpha=0.15)
    dn = nm[np.argsort(xm)][-15:]
    axin.set_xlim(np.sort(xm)[-15], xm.max())
    axin.set_ylim(min(0.995, dn.min()) - 0.002, max(1.0, dn.max()) + 0.003)
    axin.tick_params(labelsize=7)
    axin.set_title('outlet zoom', fontsize=8)
    # ---- gradient: asymmetry made visible (peak biased downstream, x>0)
    ax2.plot(xm, gm, '-', color='black', lw=1.8, label='MGME')
    ax2.scatter(xd[::3], gd[::3], facecolors='none', edgecolors='tab:red',
                marker='s', s=26, label='DSMC (rshock)')
    ax2.axvline(0, color='gray', lw=0.6)
    ax2.axvspan(xbc, xm.max(), color='orange', alpha=0.15)
    ax2.set_xlabel(r'$x / \lambda_{\rm alsm}$')
    ax2.set_ylabel(r'$d\rho^*/dx$')
    ax2.set_title(f'Ma {M:.0f} density gradient (peak downstream of x=0)')
    ax2.set_xlim(xlo, xhi); ax2.legend()
    fig.tight_layout()
    tag = 'full' if full else f'{int(xlim)}'
    suffix = f'_{os.path.basename(src.rstrip("/"))}' if datadir else ''
    out = f'plots/shock_asymmetry_Ma{int(round(M))}_{tag}{suffix}.pdf'
    fig.savefig(out)
    print(f'\nWrote {out}')
    # report the overshoot numbers
    up = nm[np.argsort(xm)][-TRIM_BC:]
    print(f'  outlet overshoot: max(rho*-1)={nm.max()-1:+.4f}, '
          f'last-{TRIM_BC}-cell mean={up.mean():.4f}, outlet cell={nm[np.argmax(xm)]:.4f}')


# ----------------------------------------------------------------- main
def main():
    import argparse
    ap = argparse.ArgumentParser(description='MGME vs DSMC shock asymmetry')
    ap.add_argument('--mach', type=float, default=None,
                    help='single Mach number (default: sweep all of SWEEP)')
    ap.add_argument('--profile', action='store_true',
                    help='with --mach: also write the density+gradient overlay')
    ap.add_argument('--xlim', type=float, default=15.0,
                    help='profile x half-range in lam_alsm; <=0 = full MGME '
                         'domain (to inspect the downstream BC overshoot)')
    ap.add_argument('--datadir', default=None,
                    help='override the MGME run dir for --profile (default '
                         'SWEEP[mach]); e.g. simulation_data_matched to see a '
                         'flat-plateau matched-reservoir run.')
    args = ap.parse_args()

    plt.rcParams.update(STYLE)

    if args.mach is not None:
        M = int(round(args.mach))
        if M not in SWEEP:
            raise SystemExit(f'no MGME run for Ma{M}; have {sorted(SWEEP)}')
        C._set_mach(args.mach)
        src = args.datadir or SWEEP[M]
        xm, nm = mgme_density(src)
        xd, nd = dsmc_density(C.DSMC_DIR)
        print(f'Ma{M} ({src}):  Q_area  MGME={asymmetry_Q_area(xm, nm):.3f}  '
              f'DSMC={asymmetry_Q_area(xd, nd):.3f}')
        if args.profile:
            run_profile(M, xlim=args.xlim, datadir=args.datadir)
    else:
        print('Asymmetry sweep (area-ratio Q; Q>1 => asymmetric, '
              'upstream-weighted):')
        run_sweep(sorted(SWEEP))


if __name__ == '__main__':
    main()
