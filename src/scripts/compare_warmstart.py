"""One-shot benchmark: which invert warm-start strategy gives the most
accurate t=0 entropy on the heavily-refined initial leaf tree?

Compares five strategies against the closed-form BKW analytic reference.
Reports total entropy + per-strategy fit-disposition counts (first-fit,
retry, uniform fallback, dropped).

Run after boltzmann_collision has produced simulation_data_0d/leaves_0000.npy.
"""
import numpy as np
from scipy.special import erf as scipy_erf

from ..config_0d import VELOCITY_SPACE, COLLISION_PARAMS
from ..physics.grid import calculate_velocity_grid
from ..physics.moments import invert


DATA_PATH = 'simulation_data_0d/leaves_0000.npy'


def warmstart_data(mu, cx_lo, cx_hi, cy_lo, cy_hi, cz_lo, cz_hi):
    """w = u_truncated (clamped to box), b from variance relation."""
    n = mu[0]
    ux, uy, uz = mu[1] / n, mu[2] / n, mu[3] / n
    var = max((mu[4] / n - (ux**2 + uy**2 + uz**2)) / 3.0, 1e-6)
    b0 = 1.0 / (2.0 * var)
    return [b0,
            min(max(ux, cx_lo), cx_hi),
            min(max(uy, cy_lo), cy_hi),
            min(max(uz, cz_lo), cz_hi)]


def warmstart_origin(mu, cx_lo, cx_hi, cy_lo, cy_hi, cz_lo, cz_hi):
    """w = closest in-box point to origin, b from variance relation."""
    n = mu[0]
    ux, uy, uz = mu[1] / n, mu[2] / n, mu[3] / n
    var = max((mu[4] / n - (ux**2 + uy**2 + uz**2)) / 3.0, 1e-6)
    b0 = 1.0 / (2.0 * var)
    return [b0,
            min(max(0.0, cx_lo), cx_hi),
            min(max(0.0, cy_lo), cy_hi),
            min(max(0.0, cz_lo), cz_hi)]


def leaf_entropy_from_fit(A, b, wx, wy, wz, n_leaf,
                          cx_lo, cx_hi, cy_lo, cy_hi, cz_lo, cz_hi):
    """-∫f log f over the leaf box for f = A exp(-b|c-w|²) truncated."""
    sqrt_b = np.sqrt(b)
    I0x = (np.sqrt(np.pi / (4 * b))
           * (scipy_erf(sqrt_b * (cx_hi - wx)) - scipy_erf(sqrt_b * (cx_lo - wx))))
    I0y = (np.sqrt(np.pi / (4 * b))
           * (scipy_erf(sqrt_b * (cy_hi - wy)) - scipy_erf(sqrt_b * (cy_lo - wy))))
    I0z = (np.sqrt(np.pi / (4 * b))
           * (scipy_erf(sqrt_b * (cz_hi - wz)) - scipy_erf(sqrt_b * (cz_lo - wz))))

    def J2(c_lo, c_hi, w):
        d_lo, d_hi = c_lo - w, c_hi - w
        return (d_lo * np.exp(-b * d_lo**2)
                - d_hi * np.exp(-b * d_hi**2)) / (2 * b)
    J2x = J2(cx_lo, cx_hi, wx) + I0x / (2 * b)
    J2y = J2(cy_lo, cy_hi, wy) + I0y / (2 * b)
    J2z = J2(cz_lo, cz_hi, wz) + I0z / (2 * b)
    return (-np.log(A) * n_leaf
            + b * n_leaf * (J2x / I0x + J2y / I0y + J2z / I0z))


def leaf_entropy_uniform(n, Vol):
    return n * np.log(Vol / n)


def is_good_fit(A, b):
    return np.isfinite(A) and np.isfinite(b) and A > 0 and b > 0


def run_strategy(leaves, name, primary, retry, fallback_uniform, drop_on_fail):
    """Single strategy: try primary warm-start, optionally retry, optionally
    use uniform-on-box on full failure (else drop the leaf entirely)."""
    total_entropy = 0.0
    counts = {'first': 0, 'retry': 0, 'uniform': 0, 'drop': 0}

    for leaf in leaves:
        cx_lo, cx_hi, cy_lo, cy_hi, cz_lo, cz_hi = leaf[:6]
        mu = leaf[6:11]
        n = mu[0]
        if n <= 0:
            continue
        bounds = {'ci_cx': cx_lo, 'cf_cx': cx_hi,
                  'ci_cy': cy_lo, 'cf_cy': cy_hi,
                  'ci_cz': cz_lo, 'cf_cz': cz_hi}

        guess = primary(mu, cx_lo, cx_hi, cy_lo, cy_hi, cz_lo, cz_hi)
        A, b, wx, wy, wz = invert(list(mu), guess, bounds)
        if is_good_fit(A, b):
            total_entropy += leaf_entropy_from_fit(
                A, b, wx, wy, wz, n, cx_lo, cx_hi, cy_lo, cy_hi, cz_lo, cz_hi)
            counts['first'] += 1
            continue

        if retry is not None:
            guess2 = retry(mu, cx_lo, cx_hi, cy_lo, cy_hi, cz_lo, cz_hi)
            A, b, wx, wy, wz = invert(list(mu), guess2, bounds)
            if is_good_fit(A, b):
                total_entropy += leaf_entropy_from_fit(
                    A, b, wx, wy, wz, n,
                    cx_lo, cx_hi, cy_lo, cy_hi, cz_lo, cz_hi)
                counts['retry'] += 1
                continue

        if fallback_uniform:
            Vol = ((cx_hi - cx_lo) * (cy_hi - cy_lo) * (cz_hi - cz_lo))
            total_entropy += leaf_entropy_uniform(n, Vol)
            counts['uniform'] += 1
        elif drop_on_fail:
            counts['drop'] += 1

    return name, total_entropy, counts


def bkw_reference():
    """Closed-form BKW entropy at t=0 (K = 0.6) integrated on the velocity grid."""
    cx_vec, cy_vec, cz_vec, cx, cy, cz = calculate_velocity_grid(VELOCITY_SPACE)
    K = 1 - 0.4  # t=0 → exp(0) = 1 → K = 0.6
    f = (1 / (2 * K * (np.pi * K)**1.5)
         * (5 * K - 3 + 2 * (1 - K) / K * (cx**2 + cy**2 + cz**2))
         * np.exp(-(cx**2 + cy**2 + cz**2) / K))
    S = np.trapezoid(np.trapezoid(np.trapezoid(
        -f * np.log(f, where=f > 0), cz_vec, axis=2), cy_vec, axis=1), cx_vec)
    return S


def main():
    leaves = np.load(DATA_PATH)
    print(f'leaves at t=0: {leaves.shape[0]}, total mass: {leaves[:, 6].sum():.6f}\n')

    ref = bkw_reference()
    print(f'BKW analytic reference (t=0):  {ref:.6f}\n')

    strategies = [
        # name, primary warmstart, retry warmstart (or None), fallback_uniform, drop_on_fail
        ('A: data-driven only, drop on fail',
            warmstart_data,   None,             False, True),
        ('B: origin-biased only, drop on fail',
            warmstart_origin, None,             False, True),
        ('C: data → origin-retry → uniform (CURRENT)',
            warmstart_data,   warmstart_origin, True,  False),
        ('D: origin → data-retry → uniform',
            warmstart_origin, warmstart_data,   True,  False),
        ('E: data-driven only, uniform fallback',
            warmstart_data,   None,             True,  False),
        ('F: origin-biased only, uniform fallback',
            warmstart_origin, None,             True,  False),
    ]

    print(f'{"Strategy":<46} {"Entropy":>10}  {"Δref":>9}  '
          f'{"first":>6} {"retry":>6} {"unif":>6} {"drop":>6}')
    print('-' * 100)
    for spec in strategies:
        name, S, c = run_strategy(leaves, *spec)
        delta = S - ref
        print(f'{name:<46} {S:>10.5f}  {delta:>+9.5f}  '
              f'{c["first"]:>6d} {c["retry"]:>6d} {c["uniform"]:>6d} {c["drop"]:>6d}')


if __name__ == '__main__':
    main()
