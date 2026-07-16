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

from . import compare_dsmc as C

_trap = getattr(np, 'trapezoid', np.trapz)   # np>=2 renamed trapz->trapezoid

# MGME snapshot dir per Mach for the sweep. Mirrors mach_sweep_results.csv;
# Ma9 uses the validated 12-group run (project_groups_thicken_shock), the rest
# are the 7-group sweep dirs. Extend/edit as new runs land.
SWEEP = {
    2: 'simulation_data/Ma2',
    3: 'simulation_data/Ma3',
    4: 'simulation_data/Ma4',
    5: 'simulation_data/Ma5',
    6: 'simulation_data/Ma6',
    7: 'simulation_data/Ma7',
    8: 'simulation_data/Ma8',
    9: 'simulation_data/Ma9_12g',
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


def asymmetry_Q_area(x, rho_norm, clip=True):
    """Area-ratio asymmetry, with x=0 the density midpoint (profiles are
    centered on the rho=0.5 crossing already):

        Q = int_{-inf}^{0} rho(x) dx / int_{0}^{inf} (1 - rho(x)) dx

    Numerator = area UNDER the rising profile on the upstream (x<0) side;
    denominator = area of the density DEFICIT (1-rho) on the downstream (x>0)
    side. Both integrands vanish at the far ends (rho->0 upstream, rho->1
    downstream), so the result is dominated by the transition and is
    insensitive to domain extent. Q=1 for a symmetric profile; Q>1 when the
    upstream approach carries more area than the downstream relaxation.

    clip=True (default) caps rho at 1 before integrating. The true downstream
    plateau IS 1; the outlet-BC cells overshoot it by ~1% (characteristic BC
    pulling the drift-deflated bulk back toward RH), which would otherwise put
    a spurious NEGATIVE patch in the deficit integral and inflate Q by a
    ~constant +0.02 -- ~10% of the signal at high Mach but ~100% of it at
    Ma2. Clipping removes that artifact; pass clip=False for the raw value."""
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
        Qm, Qd = asymmetry_Q_area(xm, nm), asymmetry_Q_area(xd, nd)     # clipped
        Qm_raw = asymmetry_Q_area(xm, nm, clip=False)                   # raw (ref)
        rm, rd = gradient_peak_density(xm, nm), gradient_peak_density(xd, nd)
        rows.append((M, Qm, Qd, rm, rd))
        print(f'  Ma{M}:  Q_area  MGME={Qm:.3f}  DSMC={Qd:.3f}  '
              f'(dMGME-DSMC={Qm-Qd:+.3f})   |   MGME raw(unclipped)={Qm_raw:.3f}'
              f'   rho*_grad  MGME={rm:.3f} DSMC={rd:.3f}')

    Ms = [r[0] for r in rows]
    Qm = [r[1] for r in rows]
    Qd = [r[2] for r in rows]

    fig, ax = plt.subplots(figsize=(6.5, 5))
    ax.axhline(1.0, color='gray', lw=0.7, ls=':', label='symmetric (Q=1)')
    ax.plot(Ms, Qd, '-o', color='tab:red', lw=1.8, ms=7,
            label='DSMC (rshock)')
    ax.plot(Ms, Qm, '--o', color='black', lw=1.8, ms=7, mfc='white',
            label='MGME')
    ax.set_xlabel('Mach number', fontsize=16)
    ax.set_ylabel(r'asymmetry  $Q=\dfrac{\int_{-\infty}^{0}\rho\,dx}'
                  r'{\int_{0}^{\infty}(1-\rho)\,dx}$', fontsize=15)
    ax.set_title('Shock density-profile asymmetry')
    ax.tick_params(axis='both', labelsize=13)
    ax.legend(fontsize=12)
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
    Qm = asymmetry_Q_area(xm, nm)                       # clipped (reported)
    Qm_raw = asymmetry_Q_area(xm, nm, clip=False)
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
    ax1.set_title(f'Ma {M:.0f} density   Q(clip)={Qm:.3f}  '
                  f'Q(raw)={Qm_raw:.3f}  DSMC={Qd:.3f}')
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

    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm'})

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
