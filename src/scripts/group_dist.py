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
from matplotlib.ticker import AutoMinorLocator
from scipy.special import erf
from scipy.interpolate import interp1d
from ..config_1d import PHYS_SPACE, THRESHOLDS, CONSTANTS
from ..physics.moments import invert
from .shock_asymmetry import STYLE, PANEL_W, FS, LW, MS

# Paper-figure encoding (see plot_fluxes_multi / plot_thickness_asymmetry):
#   DSMC  = the reference -> neutral ink, SOLID LINE, no markers.
#   MGME  = violet, and the total carries the OPEN CIRCLES.
# This figure used to have it backwards (DSMC dashed+marked, MGME solid), which
# inverted the only channel that carries code identity in the other figures.
# The markers were there to thin out a dense bin grid (300 bins @ 40 m/s ~
# 0.12 c_ref, i.e. ~100 bins in-window) -- a plain line does that better, and
# markevery=5 was showing an arbitrary subsample, not the real bin resolution.
# Per-group curves stay thin LINES: they are a decomposition (you read the
# summation), and 12 marked curves would be unreadable. Group index is a
# LADDER, so they take an ordinal violet ramp light->dark rather than viridis
# (which now belongs to rho/T/T_x).
C_DSMC = '#0b0b0b'
C_TOTAL = '#4a3aa7'
C_GROUP = '#b9b2dd'   # 'rules' style: one flat light violet for the boundaries

# How the per-group decomposition is drawn:
#   'fill'  -- each group filled to zero in an ordinal violet ramp. Shows each
#              group's SHARE OF THE MASS at a glance, but is a lot of ink under
#              the DSMC/MGME curve comparison that the figure is actually about.
#   'rules' -- a light vertical rule at each group boundary, axis to curve.
#              Same information content (each f_g equals the total on its own
#              support, so the bands only encode where the cuts are), far less
#              ink, curve comparison stays clean.
GROUP_STYLE = 'rules'


# ── Which Mach to plot. Per-Mach config in CONFIGS: MGME snapshot dir, DSMC
# vdist_all.dat dump, and the velocity window (vx grid + plot xlim, in v/c_ref).
# The window must span the whole f(vx) support — downstream thermal tail on the
# left, upstream beam on the right — with a little margin. Add an entry to plot
# another Mach.
MACH = 3
# Fallback MGME snapshot dir for a Mach with no CONFIGS entry: the clean
# 12-group sweep archive, one Ma{N} subdir per Mach. (Dir is named "12g" for
# the requested group count; the actual leaf count after refinement is 13-15.)
DATADIR_TMPL = 'simulation_data_12g/Ma{}'
CONFIGS = {
    # Ma9: upstream beam vx/c_ref≈8.6, downstream peak≈2.2, tails ≈ -6.5..+11.
    # NOTE: this used to point at the older standalone simulation_data/Ma9_12g
    # (12 leaves, step 8000). Switched to the sweep archive so a Mach sweep is
    # self-consistent -- every Mach then comes from the same set of runs.
    9: dict(datadir='simulation_data_12g/Ma9',
            dsmc='../Panesi/dsmc_sweep/Ma9/vdist_all.dat',
            vx=(-10.0, 16.0, 1041), xlim=(-10.0, 15.0)),
    # Ma3: slower beam (u1/c_ref≈2.9, u2≈1.0); group bounds span ≈ -5.5..7.0.
    3: dict(datadir='simulation_data_12g/Ma3',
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
        # --mach must switch the MGME side too. It used to override only the
        # DSMC path and the output name, so `--mach 9` happily wrote
        # group_dist_ma9.pdf out of whatever DATADIR the module-level MACH had
        # selected -- a mislabelled figure with no error anywhere.
        if a.mach in CONFIGS:
            cfg = CONFIGS[a.mach]
            DATADIR = cfg['datadir']
            VX_GRID = np.linspace(*cfg['vx'])
            XLIM = cfg['xlim']
        else:
            # No tuned entry: take the sweep archive and auto-size the window
            # from the group bounds once they're loaded (below).
            DATADIR = DATADIR_TMPL.format(a.mach)
    if a.datadir is not None:
        DATADIR = a.datadir
    if a.dsmc is not None:
        DSMC_PATH = a.dsmc
    if a.out is not None:
        OUT_PATH = a.out

    step = STEP if STEP is not None else _latest_matching_step()
    plt.rcParams.update(STYLE)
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
                             figsize=(PANEL_W * len(cell_idxs), PANEL_W),
                             sharey=False)
    if len(cell_idxs) == 1:
        axes = [axes]

    # Ordinal violet ramp over group index (light = low vx group -> dark).
    # Kept well below the top of the ramp so the darkest band stays clearly
    # lighter than the total's line colour, which is drawn on top of it.
    cmap = plt.cm.Purples(np.linspace(0.18, 0.62, num_groups))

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
        _trapz = np.trapezoid if hasattr(np, 'trapezoid') else np.trapz
        area = float(_trapz(f_total, VX_GRID))
        scale = 1.0 / area if area > 0 else 1.0
        # Half-open clipping makes the groups a PARTITION of vx, so each f_g
        # equals the total on its own support and 0 elsewhere. Drawn as filled
        # bands under the total: as thin overlaid LINES they were invisible —
        # each segment sits exactly on the total curve, so the ramp read as one
        # smooth violet band with no visible group structure at all. Filling to
        # zero makes the partition (and each group's share of the mass) the
        # thing you actually see, with a hairline edge marking the boundaries.
        # GROUP_STYLE picks how much ink that costs -- see the constant above.
        if GROUP_STYLE == 'fill':
            for g, fg in group_curves:
                m = fg > 0
                if not m.any():
                    continue
                ax.fill_between(VX_GRID, 0.0, fg * scale, where=m,
                                facecolor=cmap[g], edgecolor='white',
                                linewidth=LW * 0.35, interpolate=False, zorder=1)
        else:
            # Boundary rules: each group's support is an interval on vx, so the
            # only thing the decomposition adds over the total is WHERE the cuts
            # are. Draw each cut from the axis up to the curve.
            f_at = np.interp(bounds[:, 0], VX_GRID, f_total * scale)
            for g, _ in group_curves:
                ax.vlines(bounds[g, 0], 0.0, f_at[g], color=C_GROUP,
                          lw=LW * 0.5, zorder=1)
            # Baseline the rules stand on, so they read as one comb rather than
            # as free-floating stems.
            ax.axhline(0.0, color=C_GROUP, lw=LW * 0.5, zorder=1)
        # MGME total: open circles, subsampled so they read as symbols.
        ax.plot(VX_GRID, f_total * scale, '-', color=C_TOTAL, lw=LW * 0.8,
                zorder=3)
        mk = slice(None, None, max(1, len(VX_GRID) // 45))
        ax.plot(VX_GRID[mk], (f_total * scale)[mk], 'o', mfc='none',
                mec=C_TOTAL, mew=LW * 0.6, ms=MS**0.5, zorder=3)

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
            # DSMC = solid reference line, no markers (the bin grid is dense).
            ax.plot(c['v'], c['fx'], '-', color=C_DSMC, lw=LW, zorder=4)
            dsmc_title = f'\nDSMC cell {ix_arr[j]} (ddn={c["ddn"]:.2f})'

        ax.set_xlim(*XLIM)
        ax.set_xlabel(r'$v_x / c_{\mathrm{ref}}$')
        ax.xaxis.set_minor_locator(AutoMinorLocator())
        ax.yaxis.set_minor_locator(AutoMinorLocator())
        # Station tag inside the panel, like the M_inf tag on the other figures.
        ax.text(0.04, 0.94, rf'$\rho^* = {frac:.2f}$', transform=ax.transAxes,
                ha='left', va='top', fontsize=FS * 1.15)

    axes[0].set_ylabel(r'$f(v_x)$')

    # Key in the first panel, middle left. Every station has a long thin
    # low-density tail on the left, so that region is empty at mid height in
    # all Machs -- unlike the right side, where the upstream beam peak lands on
    # top of the legend at high Mach. (Upper LEFT is taken by the rho* tag.)
    # Only the two CODES are keyed: the group marks are self-evident
    # scaffolding, and a third entry for them made the legend look like a
    # three-quantity comparison when the figure compares exactly two.
    handles = [
        plt.Line2D([], [], color=C_DSMC, lw=LW, label='DSMC'),
        plt.Line2D([], [], color=C_TOTAL, lw=LW * 0.8, marker='o', mfc='none',
                   mew=LW * 0.6, ms=MS**0.5, label='MGME'),
    ]
    axes[0].legend(handles=handles, loc='center left', frameon=False,
                   fontsize=FS * 0.85, handlelength=1.5, handletextpad=0.5,
                   borderaxespad=0.3, labelspacing=0.35)

    plt.tight_layout(w_pad=0.4)
    plt.savefig(OUT_PATH, bbox_inches='tight')
    print(f'wrote {OUT_PATH}  (step {step}, density fracs {STATIONS})')


if __name__ == '__main__':
    main()
