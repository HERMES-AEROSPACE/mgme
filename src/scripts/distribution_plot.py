"""Paper figure: 1×2 panels comparing MGME f(c_x) reconstruction vs the
analytic BKW solution at chosen time snapshots.

Left panel — marginal f_marg(c_x) = ∫∫ f(c_x, c_y, c_z) dc_y dc_z.
Right panel — slice f(c_x, 0, 0) along the c_x axis.

Both views must agree with BKW for full validation: the marginal averages
out anisotropy in c_y, c_z; the slice probes the 3D shape directly. MGME
is rendered as a smooth line because it's a deterministic Maxent
reconstruction, not Monte-Carlo samples — a scatter would imply discrete
data points that don't actually exist.

Reads simulation_data_0d/leaves_{t:04d}.npy for each TIMESTEP, fits each
leaf via the shared cplot.fit_leaf helper, evaluates MGME marginal/slice
on a fine grid, and overlays the analytic BKW curves.
"""
import os
import numpy as np
import matplotlib.pyplot as plt
from scipy.special import erf as scipy_erf

from ..config_0d import COLLISION_PARAMS
from .cplot import fit_leaf, thermal_estimate


DATA_DIR = 'simulation_data_0d'
OUT_PATH = 'plots/0d_distribution.pdf'

# Time snapshots to overlay. Tune for your story — a few well-spaced
# points read better than a dense overlay. Steps are indices into the
# saved leaves_{t:04d}.npy series; physical time is step·dt.
TIMESTEPS = [0, 25, 50, 99]

# vx grid for evaluation. Wider than the simulation domain to make the
# tail behaviour visible; the truncated-Gaussian fits decay outside the
# leaves' support automatically.
VX_GRID = np.linspace(-3.0, 3.0, 401)


def mgme_marginal(leaves, vx_grid, b_thermal):
    """f_marg(vx) summed across all leaves on the supplied vx grid."""
    f_marg = np.zeros_like(vx_grid)
    leaves_sorted = sorted([l for l in leaves if l[6] > 0], key=lambda l: l[0])
    for k, leaf in enumerate(leaves_sorted):
        cx_lo, cx_hi, cy_lo, cy_hi, cz_lo, cz_hi = leaf[:6]
        result = fit_leaf(leaf, b_thermal)
        if result is None:
            continue
        A, b, wx, wy, wz = result
        sqrt_b = np.sqrt(b)
        I0y = (np.sqrt(np.pi / (4 * b))
               * (scipy_erf(sqrt_b * (cy_hi - wy))
                  - scipy_erf(sqrt_b * (cy_lo - wy))))
        I0z = (np.sqrt(np.pi / (4 * b))
               * (scipy_erf(sqrt_b * (cz_hi - wz))
                  - scipy_erf(sqrt_b * (cz_lo - wz))))
        is_last = (k == len(leaves_sorted) - 1)
        if is_last:
            mask = (vx_grid >= cx_lo) & (vx_grid <= cx_hi)
        else:
            mask = (vx_grid >= cx_lo) & (vx_grid < cx_hi)
        vx_in = vx_grid[mask]
        f_marg[mask] += A * np.exp(-b * (vx_in - wx)**2) * I0y * I0z
    return f_marg


def mgme_slice(leaves, vx_grid, b_thermal):
    """f(vx, 0, 0) summed across leaves whose y- and z-bounds straddle 0.
    Half-open in y and z so a single leaf claims the c_y=c_z=0 ray."""
    f_slice = np.zeros_like(vx_grid)
    contrib = [l for l in leaves
               if l[6] > 0 and l[2] <= 0 < l[3] and l[4] <= 0 < l[5]]
    contrib.sort(key=lambda l: l[0])
    for k, leaf in enumerate(contrib):
        cx_lo, cx_hi = leaf[0], leaf[1]
        result = fit_leaf(leaf, b_thermal)
        if result is None:
            continue
        A, b, wx, wy, wz = result
        is_last = (k == len(contrib) - 1)
        if is_last:
            mask = (vx_grid >= cx_lo) & (vx_grid <= cx_hi)
        else:
            mask = (vx_grid >= cx_lo) & (vx_grid < cx_hi)
        vx_in = vx_grid[mask]
        f_slice[mask] += A * np.exp(-b * ((vx_in - wx)**2 + wy**2 + wz**2))
    return f_slice


def bkw_marginal(t_idx, dt, vx_grid):
    """Closed-form ∫∫ f_BKW dc_y dc_z. Derived by Gaussian integration over
    c_y, c_z of the BKW polynomial × Gaussian: yields
        f_marg(vx) = (3K² − K + 2(1−K)·vx²) / (2·√π·K^{2.5}) · exp(−vx²/K)
    """
    K = 1 - 0.4 * np.exp(-t_idx * dt / 6)
    return ((3 * K**2 - K + 2 * (1 - K) * vx_grid**2)
            / (2 * np.sqrt(np.pi) * K**2.5)
            * np.exp(-vx_grid**2 / K))


def bkw_slice(t_idx, dt, vx_grid):
    """f_BKW(vx, 0, 0) — direct point evaluation."""
    K = 1 - 0.4 * np.exp(-t_idx * dt / 6)
    return (1 / (2 * K * (np.pi * K)**1.5)
            * (5 * K - 3 + 2 * (1 - K) / K * vx_grid**2)
            * np.exp(-vx_grid**2 / K))


def main():
    os.makedirs(os.path.dirname(OUT_PATH), exist_ok=True)
    dt = COLLISION_PARAMS['dt']

    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'cm',
        'font.size': 14,
        'axes.labelsize': 18,
        'xtick.labelsize': 14, 'ytick.labelsize': 14,
        'legend.fontsize': 12,
    })

    fig, (ax_m, ax_s) = plt.subplots(1, 2, figsize=(12, 5))
    cmap = plt.cm.viridis
    colors = ['black', 'pink', 'purple', 'red']

    for color, t in zip(colors, TIMESTEPS):
        path = os.path.join(DATA_DIR, f'leaves_{t:04d}.npy')
        leaves = np.load(path)
        b_thermal = thermal_estimate([l for l in leaves if l[6] > 0])

        f_m = mgme_marginal(leaves, VX_GRID, b_thermal)
        f_s = mgme_slice(leaves, VX_GRID, b_thermal)
        b_m = bkw_marginal(t, dt, VX_GRID)
        b_s = bkw_slice(t, dt, VX_GRID)

        label = rf'$\mathbf{{t = {t * dt:.1f}}}$'
        ax_m.plot(VX_GRID, b_m, color=color, lw=1.6, label=label, ls='--')
        ax_m.plot(VX_GRID, f_m, color=color, lw=1.6, ls='-')
        ax_s.plot(VX_GRID, b_s, color=color, lw=1.6, label=label, ls='--')
        ax_s.plot(VX_GRID, f_s, color=color, lw=1.6, ls='-')

    # Once-only style legend entries (BKW solid, MGME dashed) on the
    # marginal panel. Time-coded entries from the loop above also live
    # there; the slice panel reuses the same color/style mapping and so
    # gets a single label inline.
    style_handles = [
        plt.Line2D([], [], color='black', lw=1.6, ls='--', label=r'$\mathbf{Analytic}$'),
        plt.Line2D([], [], color='black', lw=1.6, ls='-', label=r'$\mathbf{MGME}$'),
    ]
    time_handles, time_labels = ax_m.get_legend_handles_labels()
    ax_m.legend(style_handles + time_handles,
                [h.get_label() for h in style_handles] + time_labels,
                frameon=False, loc='upper right')

    for ax in (ax_m, ax_s):
        ax.set_xlabel(r'$\mathbf{c_x}$')
        ax.spines[['top', 'right']].set_visible(False)
        ax.spines[['left', 'bottom']].set_linewidth(1.2)
        ax.tick_params(which='major', direction='in', length=6, width=1.4)
        ax.tick_params(which='minor', direction='in')
        ax.minorticks_on()
    ax_m.set_ylabel(r'$\mathbf{f(c_x)}$')
    ax_s.set_ylabel(r'$\mathbf{f(c_x, 0, 0)}$')

    fig.tight_layout()
    fig.savefig(OUT_PATH)
    plt.close(fig)
    print(f'wrote {OUT_PATH}')


if __name__ == '__main__':
    main()
