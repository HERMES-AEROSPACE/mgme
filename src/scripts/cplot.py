import os
import re
import glob
import numpy as np
from matplotlib import pyplot as plt
from scipy.special import erf as scipy_erf

from ..config_0d import VELOCITY_SPACE, COLLISION_PARAMS
from ..physics.grid import calculate_velocity_grid
from ..physics.moments import invert


DATA_DIR = 'simulation_data_0d'
FRAME_DIR = 'plots/amr'

# Equilibrium entropy of a unit-density, unit-temperature Maxwellian
# (-∫ f log f dc with f = (1/π)^{3/2} exp(-|c|²)). Used as the late-time
# asymptote in the entropy plot; see notes/derivation if you change units.
S_MAXWELLIAN_ASYMPTOTE = 3.2162536221141895

# Hard floor below which we don't even attempt invert — moments of a
# leaf this empty are pure quadrature noise. Above this, every leaf goes
# through the two-attempt Maxent fit; only those that fail *both* attempts
# fall back to uniform-on-box. Set well below the n_threshold-ish range
# (1e-4) so most tail leaves still get a real fit; the n·log(V/n) bound
# overshoots true entropy and biases the curve upward when used too freely.
TINY_MASS_CUTOFF = 1e-8

def thermal_estimate(leaves):
    """Global thermal width b_thermal = 1/(2T_global), where T_global is
    the mass-weighted (1/3)<|c|²>. Used as the fallback in fit_leaf when
    the per-leaf Maxent fit fails."""
    total_n = sum(l[6] for l in leaves)
    total_e = sum(l[10] for l in leaves)
    T_global = total_e / (3 * total_n)
    return 1.0 / (2.0 * T_global)


def fit_leaf(leaf, b_thermal):
    """Per-leaf truncated-Maxwellian fit with origin-biased retry and
    thermal fallback. Returns (A, b, wx, wy, wz) on success — A>0, b>0
    in all returned tuples — or None if even the thermal fallback's box
    integral is numerically zero (very deep tail leaf).

    Two-tier strategy:
      1. Data-driven warm start (w = u_truncated, b = 1/(2σ²)).
      2. If that fails, retry with w = closest in-box point to origin —
         tail leaves have their underlying Gaussian peak near origin,
         not at u_truncated, so this points the solver into the right basin.
      3. If both attempts fail, substitute b = b_thermal, w = 0, A = n/Z
         (mass-conserving). The result still satisfies A>0, b>0, so the
         caller's downstream marginal/entropy math is identical to a
         successful fit.
    """
    cx_lo, cx_hi, cy_lo, cy_hi, cz_lo, cz_hi = leaf[:6]
    mu = leaf[6:11]
    n_leaf = mu[0]

    A = b = wx = wy = wz = 0.0
    if n_leaf >= TINY_MASS_CUTOFF:
        ux, uy, uz = mu[1] / n_leaf, mu[2] / n_leaf, mu[3] / n_leaf
        var = max((mu[4] / n_leaf - (ux**2 + uy**2 + uz**2)) / 3.0, 1e-6)
        b0 = 1.0 / (2.0 * var)
        wx0 = min(max(ux, cx_lo), cx_hi)
        wy0 = min(max(uy, cy_lo), cy_hi)
        wz0 = min(max(uz, cz_lo), cz_hi)

        bounds = {'ci_cx': cx_lo, 'cf_cx': cx_hi,
                  'ci_cy': cy_lo, 'cf_cy': cy_hi,
                  'ci_cz': cz_lo, 'cf_cz': cz_hi}

        A, b, wx, wy, wz = invert(list(mu), [b0, wx0, wy0, wz0], bounds)

        if not (np.isfinite(A) and np.isfinite(b) and A > 0 and b > 0):
            wx_retry = min(max(0.0, cx_lo), cx_hi)
            wy_retry = min(max(0.0, cy_lo), cy_hi)
            wz_retry = min(max(0.0, cz_lo), cz_hi)
            A, b, wx, wy, wz = invert(
                list(mu), [b0, wx_retry, wy_retry, wz_retry], bounds)

    if np.isfinite(A) and np.isfinite(b) and A > 0 and b > 0:
        return A, b, wx, wy, wz

    # Thermal fallback. b, w are fixed; A is recovered from n = A·Z.
    print('do i get here.')
    b = b_thermal
    wx = wy = wz = 0.0
    sqrt_b = np.sqrt(b)
    I0x = (np.sqrt(np.pi / (4 * b))
           * (scipy_erf(sqrt_b * cx_hi) - scipy_erf(sqrt_b * cx_lo)))
    I0y = (np.sqrt(np.pi / (4 * b))
           * (scipy_erf(sqrt_b * cy_hi) - scipy_erf(sqrt_b * cy_lo)))
    I0z = (np.sqrt(np.pi / (4 * b))
           * (scipy_erf(sqrt_b * cz_hi) - scipy_erf(sqrt_b * cz_lo)))
    Z = I0x * I0y * I0z
    if not np.isfinite(Z) or Z <= 0:
        return None
    return n_leaf / Z, b, wx, wy, wz


def plot_and_entropy(leaves, ax):
    leaves = [l for l in leaves if l[6] > 0]
    if not leaves:
        return 0.0

    vx_lo = min(l[0] for l in leaves)
    vx_hi = max(l[1] for l in leaves)

    n_vx = 201
    vx_global = np.linspace(vx_lo, vx_hi, n_vx)
    f_marg = np.zeros_like(vx_global)
    entropy = 0.0

    b_thermal = thermal_estimate(leaves)
    leaves_sorted = sorted(leaves, key=lambda l: l[0])

    for k, leaf in enumerate(leaves_sorted):
        cx_lo, cx_hi, cy_lo, cy_hi, cz_lo, cz_hi = leaf[:6]
        n_leaf = leaf[6]

        is_last = (k == len(leaves_sorted) - 1)
        if is_last:
            mask = (vx_global >= cx_lo) & (vx_global <= cx_hi)
        else:
            mask = (vx_global >= cx_lo) & (vx_global < cx_hi)

        result = fit_leaf(leaf, b_thermal)
        if result is None:
            continue
        A, b, wx, wy, wz = result

        sqrt_b = np.sqrt(b)
        I0x = (np.sqrt(np.pi / (4 * b))
               * (scipy_erf(sqrt_b * (cx_hi - wx))
                  - scipy_erf(sqrt_b * (cx_lo - wx))))
        I0y = (np.sqrt(np.pi / (4 * b))
               * (scipy_erf(sqrt_b * (cy_hi - wy))
                  - scipy_erf(sqrt_b * (cy_lo - wy))))
        I0z = (np.sqrt(np.pi / (4 * b))
               * (scipy_erf(sqrt_b * (cz_hi - wz))
                  - scipy_erf(sqrt_b * (cz_lo - wz))))

        vx_in = vx_global[mask]
        f_marg[mask] += A * np.exp(-b * (vx_in - wx)**2) * I0y * I0z

        def _J2(c_lo, c_hi, w):
            d_lo = c_lo - w
            d_hi = c_hi - w
            return (d_lo * np.exp(-b * d_lo**2)
                    - d_hi * np.exp(-b * d_hi**2)) / (2 * b)
        J2x = _J2(cx_lo, cx_hi, wx) + I0x / (2 * b)
        J2y = _J2(cy_lo, cy_hi, wy) + I0y / (2 * b)
        J2z = _J2(cz_lo, cz_hi, wz) + I0z / (2 * b)
        entropy += (-np.log(A) * n_leaf
                    + b * n_leaf * (J2x / I0x + J2y / I0y + J2z / I0z))

    ax.plot(vx_global, f_marg)
    return entropy


_SPLIT_RE = re.compile(r'^t=(\d+):\s+(?:octree-)?splitting\b')
_COARSEN_RE = re.compile(r'^t=(\d+):\s+coarsening\b')


def parse_amr_events(log_path, dt):
    """Extract split/coarsen step indices from a captured run log.

    Matches the prints emitted by boltzmann_collision.py:
      't={t}: splitting ...'  / 't={t}: octree-splitting ...'  -> split
      't={t}: coarsening ...'                                  -> coarsen
    'cannot split ...' lines are deliberately ignored. Returns two
    lists of absolute times. Missing log -> empty lists (no overlay).
    """
    if not os.path.exists(log_path):
        return [], []
    splits, coarsens = [], []
    with open(log_path) as fh:
        for line in fh:
            m = _SPLIT_RE.match(line)
            if m:
                splits.append(int(m.group(1)) * dt)
                continue
            m = _COARSEN_RE.match(line)
            if m:
                coarsens.append(int(m.group(1)) * dt)
    return splits, coarsens


def bkw_marginal_and_entropy(t_idx, dt, cx, cy, cz, cx_vec, cy_vec, cz_vec):
    """BKW closed-form reference: marginal f(vx) and total entropy at step t_idx."""
    K = 1 - 0.4 * np.exp(-t_idx * dt / 6)
    f = (1 / (2 * K * (np.pi * K)**1.5)
         * (5 * K - 3 + 2 * (1 - K) / K * (cx**2 + cy**2 + cz**2))
         * np.exp(-(cx**2 + cy**2 + cz**2) / K))
    f_marg = np.trapezoid(np.trapezoid(f, cz_vec, axis=2), cy_vec, axis=1)
    entropy = np.trapezoid(
        np.trapezoid(np.trapezoid(-f * np.log(f, where=f > 0),
                                  cz_vec, axis=2), cy_vec, axis=1), cx_vec)
    return f_marg, entropy


def main():
    os.makedirs(FRAME_DIR, exist_ok=True)
    files = sorted(glob.glob(os.path.join(DATA_DIR, 'leaves_*.npy')))
    if not files:
        raise FileNotFoundError(
            f'No leaf dumps in {DATA_DIR}/. Run boltzmann_collision first.')

    cx_vec, cy_vec, cz_vec, cx, cy, cz = calculate_velocity_grid(VELOCITY_SPACE)
    dt = COLLISION_PARAMS['dt']
    n_t = len(files)

    entropy_list = np.zeros(n_t)
    bkw_entropy = np.zeros(n_t)

    for t, path in enumerate(files):
        if t % 10 == 0: print(t)
        leaves = np.load(path)

        fig, ax = plt.subplots()
        ax.set_ylim(0, 0.6)
        ax.set_xlim(-4, 4)

        entropy_list[t] = plot_and_entropy(leaves, ax)

        # bkw_marg, bkw_entropy[t] = bkw_marginal_and_entropy(
        #     t, dt, cx, cy, cz, cx_vec, cy_vec, cz_vec)
    #     ax.plot(cx_vec, bkw_marg, '--', color='black', lw=1.0)

        ax.set_title(f't = {t}')
        ax.set_xlabel('Cx', fontsize=18)
        ax.set_ylabel('f', fontsize=18)
        fig.savefig(os.path.join(FRAME_DIR, f'f_{t:04d}.png'), dpi=300)
        plt.close(fig)

    # np.save('plots/0d_entropy.npy', entropy_list)
    # entropy_list = np.load('plots/0d_entropy.npy')

    plt.rcParams.update({
        'font.family': 'serif',
        'mathtext.fontset': 'cm',
        'font.size': 16,
        'axes.labelsize': 18,
        'xtick.labelsize': 14, 'ytick.labelsize': 14,
        'legend.fontsize': 16,
    })

    t_axis = np.arange(n_t) * dt
    split_t, coarsen_t = parse_amr_events(
        os.path.join(DATA_DIR, 'run.log'), dt)

    fig2, ax2 = plt.subplots(figsize=(6, 5))
    # ax2.plot(t_axis, bkw_entropy, color='black', lw=1.6, label='Analytic')
    ax2.plot(t_axis, entropy_list, color='black', lw=1.0,
             marker='o', mfc='none', mec='black', mew=1.0, ms=4,
             label='MGME')
    ax2.hlines(S_MAXWELLIAN_ASYMPTOTE, -1.0, 10.0, color='black', lw=1.2, ls='--')

    for k, ts in enumerate(split_t):
        ax2.axvline(ts, color='tab:red', lw=0.6, alpha=0.35,
                    label='split' if k == 0 else None)
    for k, tc in enumerate(coarsen_t):
        ax2.axvline(tc, color='tab:blue', lw=0.6, alpha=0.35,
                    label='coarsen' if k == 0 else None)

    ax2.set_xlim(-0.5, 10.5)

    ax2.set_xlabel(r'$\mathbf{t}$')
    ax2.set_ylabel(r'$\mathbf{Entropy}$')
    ax2.spines[['top', 'right']].set_visible(False)
    ax2.spines[['left', 'bottom']].set_linewidth(1.2)
    ax2.tick_params(which='major', direction='in', length=6, width=1.4)
    ax2.tick_params(which='minor', direction='in')
    ax2.minorticks_on()
    ax2.legend(frameon=False, loc='lower right')
    fig2.tight_layout()
    fig2.savefig('plots/0d_entropy.pdf')
    plt.close(fig2)


if __name__ == '__main__':
    main()
