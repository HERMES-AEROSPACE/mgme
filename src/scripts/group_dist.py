"""Reconstruct per-group f(vx) marginalized over (vy, vz) at chosen
shock stations, and overlay the DSMC marginal f(vx) for comparison.

MGME side: reads {DATADIR}/U{step}.npy (cell × group × 5 moments) and
{DATADIR}/bounds{step}.npy (group × 6 velocity-space box); DATADIR defaults to
the Mach 9 12-group archive (simulation_data/Ma9_12g). For each station and each
group, calls invert() to recover the truncated Maxwellian parameters
(A, b, wx, wy, wz), then evaluates

    f_g(vx) = A * exp(-b*(vx - wx)^2) * I0y * I0z

clipped to the group's [xlo, xhi] support. The cell total is the sum over
groups; below the cell mass floor a group contributes nothing.

DSMC side: reads ../Panesi/dsmc_sweep/Ma9/vdist_all.dat (written by the
patched rshocko post-processor — per-cell axial/radial velocity pdfs with each
cell's normalized x and density fraction). Velocities are in m/s and converted
to the MGME nondimensionalization v / c_ref, c_ref = sqrt(2 R T_ref) ≈ 337 m/s.
The bin width is auto-detected from the file, so this works for whatever binning
rshocko/rshock used (the Ma9 dump uses 40 m/s bins). Point DSMC_PATH at another
Ma{N}/vdist_all.dat to compare a different Mach number.

Stations are chosen by DENSITY FRACTION through the shock (0 = upstream,
1 = downstream), which is code-independent: the MGME cell and the DSMC cell at
the same fraction are physically the same point, sidestepping the λ-unit
normalization differences between the two solvers. Both the MGME total and the
DSMC marginal are area-normalized (unit ∫f dvx) so only the SHAPE is compared.

Edit STATIONS and VX_GRID below to taste.
"""
import glob
import os
import re

import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf
from scipy.interpolate import interp1d
from ..config_1d import PHYS_SPACE, THRESHOLDS, CONSTANTS
from ..physics.moments import invert


# ── Which Mach to plot. Per-Mach config in CONFIGS: MGME snapshot dir, DSMC
# vdist_all.dat dump, and the velocity window (vx grid + plot xlim, in v/c_ref).
# The window must span the whole f(vx) support — downstream thermal tail on the
# left, upstream beam on the right — with a little margin. Add an entry to plot
# another Mach.
MACH = 3
CONFIGS = {
    # Ma9: upstream beam vx/c_ref≈8.6, downstream peak≈2.2, tails ≈ -6.5..+11.
    9: dict(datadir='simulation_data/Ma9_12g',
            dsmc='../Panesi/dsmc_sweep/Ma9/vdist_all.dat',
            vx=(-10.0, 16.0, 1041), xlim=(-10.0, 15.0)),
    # Ma3: slower beam (u1/c_ref≈2.9, u2≈1.0); group bounds span ≈ -5.5..7.0.
    3: dict(datadir='simulation_data/Ma3',
            dsmc='../Panesi/dsmc_sweep/Ma3/vdist_all.dat',
            vx=(-6.0, 8.0, 701), xlim=(-5.0, 7.0)),
}
_CFG = CONFIGS[MACH]

# DATADIR holds the U{step}.npy / bounds{step}.npy pairs. STEP = None → latest
# step that has both U and bounds.
DATADIR = _CFG['datadir']
STEP = None
# Stations as density fractions through the shock (0 = upstream freestream,
# 1 = downstream). Picked in both codes by nearest density fraction. Three
# panels (upstream / shock-center / downstream) span the cold beam → bimodal →
# warm-Maxwellian progression without crowding.
STATIONS = [0.25, 0.5, 0.75]
# vx evaluation grid (in same nondim units as the bounds — v / c_ref).
VX_GRID = np.linspace(*_CFG['vx'])
# Plot window (nondim).
XLIM = _CFG['xlim']
# Draw a DSMC marker only every Nth bin so the fine (40 m/s) grid doesn't
# clutter the plot; the connecting line still uses every point.
DSMC_MARKEVERY = 5
OUT_PATH = f'plots/group_dist_ma{MACH}.pdf'

# ── DSMC overlay. Set DSMC_PATH = None to disable. Dumps use the patched
# rshocko's 40 m/s lab-frame velocity binning (auto-detected by the loader).
DSMC_PATH = _CFG['dsmc']
T_REF = 273.0                                   # matches boltzmann_shock.py
C_REF = np.sqrt(2.0 * CONSTANTS['R'] * T_REF)   # m/s -> nondim divisor


def _latest_matching_step():
    u_steps = {int(m.group(1)) for p in glob.glob(f'{DATADIR}/U*.npy')
               if (m := re.search(r'U(\d+)\.npy$', os.path.basename(p)))}
    b_steps = {int(m.group(1)) for p in glob.glob(f'{DATADIR}/bounds*.npy')
               if (m := re.search(r'bounds(\d+)\.npy$', os.path.basename(p)))}
    common = u_steps & b_steps
    if not common:
        raise FileNotFoundError(f'No matching U/bounds pair found in {DATADIR}.')
    return max(common)


def _load_dsmc(path):
    """Load the per-cell DSMC distribution dump into {ix: dict}. Each cell
    carries its normalized x, density fraction, the velocity grid (converted
    to nondim v/c_ref) and the axial marginal as a unit-area pdf. Returns
    (cells_dict, ddn_array, ix_array) or None if the file is missing."""
    if path is None or not os.path.exists(path):
        return None
    data = np.loadtxt(path, comments='#')          # ix x_norm ddn v_mps up vp
    ix_col = data[:, 0].astype(int)
    # Bin width (nondim) auto-detected from the velocity-grid spacing, so the
    # mass-per-bin -> pdf conversion tracks whatever binning rshock/rshocko used.
    v_first = data[ix_col == ix_col[0], 3]
    dv_nd = float(np.abs(np.diff(v_first)).min()) / C_REF
    cells = {}
    for i in np.unique(ix_col):
        m = ix_col == i
        u_prob = data[m, 4]                         # sums to 1 over bins
        cells[i] = {
            'x':   float(data[m, 1][0]),
            'ddn': float(data[m, 2][0]),
            'v':   data[m, 3] / C_REF,              # nondim velocity
            # unit-area pdf: divide mass-per-bin by the (nondim) bin width
            'fx':  u_prob / dv_nd,
        }
    ix_arr = np.array(sorted(cells))
    ddn_arr = np.array([cells[i]['ddn'] for i in ix_arr])
    return cells, ddn_arr, ix_arr


# Fit-quality gates. A group is dropped if any of these triggers — the
# resulting f_g is set to zero in the plot.
MASS_FRAC_FLOOR = 1e-4      # group's share of cell mass; below = ignore
A_MAX = 1e3                 # absolute peak amplitude cap; degenerate fits
                            # routinely return A ~ 1e6+ when the box is
                            # almost empty and (A, b, w) is under-determined
B_MIN, B_MAX = 1e-4, 1e3    # sanity range on the Gaussian sharpness


def _group_fx(mu, bounds, vx_grid, cell_mass):
    """f_g(vx) marginalized over vy, vz for one group.

    Returns zeros if the group fails any of the mass / fit-quality gates
    above. Clipped to the group's [xlo, xhi] support.
    """
    xlo, xhi, ylo, yhi, zlo, zhi = bounds
    # Absolute mass floor (same as the solver uses) plus a relative floor
    # against the cell total — kills the near-empty tail leaves whose
    # least-squares fit is degenerate.
    if mu[0] <= THRESHOLDS['cell_rho_floor']:
        return np.zeros_like(vx_grid), 'below_abs_floor'
    if cell_mass > 0 and mu[0] / cell_mass < MASS_FRAC_FLOOR:
        return np.zeros_like(vx_grid), 'below_frac_floor'

    gb = {'ci_cx': xlo, 'cf_cx': xhi,
          'ci_cy': ylo, 'cf_cy': yhi,
          'ci_cz': zlo, 'cf_cz': zhi}
    # Warm start from the group's own truncated moments. With the convention
    # mu[4]/n = u² + 3T/2 and the Maxwellian f = A·exp(-b·c²) (variance 1/(2b)
    # per dim), we have T = 1/b. For mostly-interior leaves this guess is
    # essentially exact; for tail leaves it overshoots b a bit (clipped
    # variance < underlying variance) but the solver pulls it down.
    ux = mu[1] / mu[0]
    uy = mu[2] / mu[0]
    uz = mu[3] / mu[0]
    T_guess = max(1e-6, (2.0 / 3.0) * (mu[4] / mu[0] - (ux * ux + uy * uy + uz * uz)))
    b_guess = 1.0 / T_guess
    A, b, wx, wy, wz = invert(mu, [b_guess, ux, uy, uz], gb)
    if not (np.isfinite(A) and np.isfinite(b) and A > 0 and b > 0):
        return np.zeros_like(vx_grid), 'fit_failed'
    if A > A_MAX or b < B_MIN or b > B_MAX:
        return np.zeros_like(vx_grid), f'bad_fit(A={A:.2e},b={b:.2e})'

    sb = np.sqrt(b)
    I0y = np.sqrt(np.pi / (4 * b)) * (erf(sb * (yhi - wy)) - erf(sb * (ylo - wy)))
    I0z = np.sqrt(np.pi / (4 * b)) * (erf(sb * (zhi - wz)) - erf(sb * (zlo - wz)))
    fvx = A * np.exp(-b * (vx_grid - wx) ** 2) * I0y * I0z
    # Half-open clipping [xlo, xhi): every grid point lands in exactly one
    # group, so boundary points don't double-count when adjacent groups
    # both fit Gaussians near the same underlying peak.
    fvx[(vx_grid < xlo) | (vx_grid >= xhi)] = 0.0
    return fvx, None


def main():
    import argparse
    global DATADIR, DSMC_PATH, OUT_PATH, VX_GRID, XLIM, MACH
    ap = argparse.ArgumentParser(description='Per-group f(vx) vs DSMC marginal')
    ap.add_argument('--mach', type=int, default=None,
                    help='Mach number; sets DSMC vdist path + output name. '
                         'Overrides the module CONFIGS entry.')
    ap.add_argument('--datadir', default=None,
                    help='MGME snapshot dir (U/bounds npy). e.g. '
                         'simulation_data_12g/Ma3')
    ap.add_argument('--dsmc', default=None,
                    help='DSMC vdist_all.dat (default: Panesi Ma<M> dump).')
    ap.add_argument('--out', default=None, help='output pdf path.')
    a = ap.parse_args()
    if a.mach is not None:
        MACH = a.mach
        DSMC_PATH = a.dsmc or f'../Panesi/dsmc_sweep/Ma{a.mach}/vdist_all.dat'
        OUT_PATH = a.out or f'plots/group_dist_ma{a.mach}.pdf'
    if a.datadir is not None:
        DATADIR = a.datadir
    if a.dsmc is not None:
        DSMC_PATH = a.dsmc
    if a.out is not None:
        OUT_PATH = a.out

    step = STEP if STEP is not None else _latest_matching_step()
    plt.rcParams.update({'font.family': 'serif', 'mathtext.fontset': 'cm'})
    U = np.load(f'{DATADIR}/U{step}.npy')
    bounds = np.load(f'{DATADIR}/bounds{step}.npy')
    num_xj, num_groups, _ = U.shape
    assert bounds.shape == (num_groups, 6), \
        f'bounds {bounds.shape} doesn\'t match group count {num_groups}'

    # Auto-size the vx window/eval grid from the group bounds (full support with
    # a small margin) unless a CONFIGS entry already fixed one for this Mach.
    if a.mach is not None and a.mach not in CONFIGS:
        vlo = float(bounds[:, 0].min()); vhi = float(bounds[:, 1].max())
        pad = 0.03 * (vhi - vlo)
        VX_GRID = np.linspace(vlo - pad, vhi + pad, 801)
        XLIM = (vlo, vhi)

    x = np.linspace(*PHYS_SPACE['xj_range'], num_xj)
    n = np.sum(U[:, :, 0], axis=1)
    n_scale = (n - n[0]) / (n[-1] - n[0])

    interp    = interp1d(n_scale, x)
    x_center  = interp(0.5)
    x_centered = x - x_center

    # MGME cell per station: nearest density fraction.
    cell_idxs = [int(np.argmin(np.abs(n_scale - f))) for f in STATIONS]

    dsmc = _load_dsmc(DSMC_PATH)
    if dsmc is None and DSMC_PATH is not None:
        print(f'(DSMC overlay skipped: {DSMC_PATH} not found)')

    fig, axes = plt.subplots(1, len(cell_idxs),
                             figsize=(4 * len(cell_idxs), 4.5),
                             sharey=False)
    if len(cell_idxs) == 1:
        axes = [axes]

    cmap = plt.cm.viridis(np.linspace(0, 0.9, num_groups))

    for ax, ci, frac in zip(axes, cell_idxs, STATIONS):
        f_total = np.zeros_like(VX_GRID)
        cell_mass = float(U[ci, :, 0].sum())
        group_curves = []
        for g in range(num_groups):
            fg, reason = _group_fx(U[ci, g], bounds[g], VX_GRID, cell_mass)
            if reason is not None:
                print(f'  ddn={n_scale[ci]:.2f} g{g}: dropped ({reason}, mu0={U[ci, g, 0]:.2e})')
                continue
            f_total += fg
            group_curves.append((g, fg))

        # Area-normalize the MGME marginal to a unit-area pdf (∫f dvx = 1) so its
        # SHAPE is comparable to the DSMC pdf; scale the per-group decomposition
        # by the same factor so the groups still sum to the (normalized) total.
        _trapz = getattr(np, 'trapezoid', np.trapz)
        area = float(_trapz(f_total, VX_GRID))
        scale = 1.0 / area if area > 0 else 1.0
        for g, fg in group_curves:
            ax.plot(VX_GRID, fg * scale, color=cmap[g], linewidth=1.0,
                    alpha=0.8, label=f'g{g}: [{bounds[g,0]:.1f},{bounds[g,1]:.1f}]')
        ax.plot(VX_GRID, f_total * scale, color='black', linewidth=1.5,
                label='MGME total')

        # DSMC overlay: nearest cell by density fraction. Per-cell match info
        # goes in the title; the legend entry stays generic so a single shared
        # figure legend is unambiguous across panels.
        dsmc_title = ''
        if dsmc is not None:
            cells, ddn_arr, ix_arr = dsmc
            j = int(np.argmin(np.abs(ddn_arr - frac)))
            c = cells[ix_arr[j]]
            # DSMC c['fx'] is already a unit-area pdf (loader divides mass-per-bin
            # by the bin width), so it plots directly on the same ∫f dvx = 1 scale.
            ax.plot(c['v'], c['fx'], '--', color='crimson', markersize=5,
                    marker='o', markerfacecolor='none',
                    markeredgecolor='crimson', markeredgewidth=1.0,
                    linewidth=1.0, alpha=0.9, markevery=DSMC_MARKEVERY,
                    label='DSMC')
            dsmc_title = f'\nDSMC cell {ix_arr[j]} (ddn={c["ddn"]:.2f})'

        ax.set_xlim(*XLIM)
        ax.set_xlabel(r'$v_x / c_{\mathrm{ref}}$', fontsize=18)
        ax.tick_params(labelsize=10)

    axes[0].set_ylabel(r'$f(v_x)$', fontsize=18)

    # Shared legend below the panels (multi-column) so it never overlaps the
    # curves. ncol is capped at 5 so ~9 entries land in 2 compact rows.
    plt.tight_layout(rect=[0, 0.10, 1, 1])
    plt.savefig(OUT_PATH, bbox_inches='tight')
    print(f'wrote {OUT_PATH}  (step {step}, density fracs {STATIONS})')


if __name__ == '__main__':
    main()
