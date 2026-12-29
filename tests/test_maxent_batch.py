"""Batched compiled maxent fit (physics/maxent_batch) vs the per-group Python
solver it is a compiled copy of (maxent.solve_group_newton_analytic), plus the
sample grids and diagnostics the shock step builds from it.

Synthetic states only: each group holds the exact continuous moments of a
truncated Maxwellian in a vx slab (the shock's split_axes=[0] layout), plus
cells that trip each of the pre-fit gates.
"""
import numpy as np
import pytest

from src.physics.maxent import analytic_moments_hessian, solve_group_newton_analytic
from src.physics.maxent_batch import fit_cells_analytic, fit_cells_threaded
from src.physics.grid import clipped_sample_window, sample_nodes
from src.shock_helper import generate_regular_samples

RHO_FLOOR = 1e-5
N_SIGMA = 4.0
N_FINE = 12

BOUNDS = np.array([
    [-8.0, -1.0, -8.0, 8.0, -8.0, 8.0],
    [-1.0,  0.0, -8.0, 8.0, -8.0, 8.0],
    [ 0.0,  1.5, -8.0, 8.0, -8.0, 8.0],
    [ 1.5,  8.0, -8.0, 8.0, -8.0, 8.0],
])


def _truncated_moments(n, u, T, box):
    beta = 1.0 / (2.0 * T)
    lam = np.array([0.0, 2 * beta * u, 0.0, 0.0, -beta])
    m, _ = analytic_moments_hessian(lam, box)
    return n * m / m[0]


def _states(seed=0, n_cells=20):
    rng = np.random.default_rng(seed)
    G = len(BOUNDS)
    U = np.zeros((n_cells, G, 5))
    for i in range(n_cells):
        u = rng.uniform(-0.5, 3.0)          # cell bulk velocity
        T = rng.uniform(0.5, 4.0)
        for g in range(G):
            U[i, g] = _truncated_moments(rng.uniform(1e-3, 1.0), u, T, BOUNDS[g])
    # gate cases, one per cell
    U[0, 0, :] *= 1e-6                      # below cell_rho_floor
    U[1, 1, 4] = 0.0                        # unrealizable: disc <= 0
    U[2, 2, 1] = U[2, 2, 0] * 2.0           # mean outside its box [0, 1.5]
    return U


def _shape_err(a, b):
    """Relative error on the physical lam components (lam_x, beta);
    lam_y, lam_z are ~0 by symmetry so a relative error on them is noise."""
    return max(abs(a[1] - b[1]) / (abs(b[1]) + abs(b[4])), abs(a[4] - b[4]) / abs(b[4]))


def test_cold_start_recovers_moments():
    U = _states()
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), BOUNDS, RHO_FLOOR, N_SIGMA)
    assert not ok[0, 0] and not ok[1, 1] and not ok[2, 2]
    assert np.all(lam[~ok] == 0.0)
    assert ok.sum() == ok.size - 3
    for i, g in zip(*np.nonzero(ok)):
        m, _ = analytic_moments_hessian(lam[i, g], BOUNDS[g])
        scale = np.array([U[i, g, 0]] * 4 + [U[i, g, 4]])
        assert np.max(np.abs(m - U[i, g]) / scale) < 1e-8


def test_matches_python_solver_from_warm_start():
    U = _states(seed=1)
    lam_cold, ok = fit_cells_analytic(U, np.zeros_like(U), BOUNDS, RHO_FLOOR, N_SIGMA)
    rng = np.random.default_rng(2)
    warm = lam_cold * (1.0 + 0.05 * rng.standard_normal(lam_cold.shape))
    warm[..., 0] += 3.0                     # stale lam[0]: both recalibrate it
    lam_new, ok_new = fit_cells_analytic(U, warm, BOUNDS, RHO_FLOOR, N_SIGMA)
    assert np.array_equal(ok_new, ok)
    for i, g in zip(*np.nonzero(ok)):
        lam_py, success, _ = solve_group_newton_analytic(U[i, g], warm[i, g], BOUNDS[g])
        assert success
        assert _shape_err(lam_new[i, g], lam_py) < 1e-9
        assert abs(lam_new[i, g, 0] - lam_py[0]) < 1e-9


def test_sample_grids_from_fit():
    """generate_regular_samples builds each fitted group's grid from the
    shared window/node helpers, keeps lam's shape, and recalibrates lam[0] so
    the grid weights sum to the group's mass; unfitted groups get nothing."""
    U = _states(seed=3, n_cells=8)
    G = len(BOUNDS)
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), BOUNDS, RHO_FLOOR, N_SIGMA)
    for i in range(U.shape[0]):
        w, nv, lam_out, xs, ys, zs, off = generate_regular_samples(
            U[i], G, BOUNDS, lam[i], ok[i], N_SIGMA, N_FINE)
        for g in range(G):
            s = slice(off[g], off[g + 1])
            if not ok[i, g]:
                assert nv[g] == 0 and not np.any(w[s]) and not np.any(lam_out[g])
                continue
            x, y, z = sample_nodes(clipped_sample_window(U[i, g], lam[i, g, 4], BOUNDS[g], N_SIGMA), N_FINE)
            np.testing.assert_array_equal(xs[s], x)
            np.testing.assert_array_equal(ys[s], y)
            np.testing.assert_array_equal(zs[s], z)
            np.testing.assert_array_equal(lam_out[g, 1:], lam[i, g, 1:])
            l = lam_out[g]
            w_ref = np.exp(l[0] + l[1]*x + l[2]*y + l[3]*z + l[4]*(x*x + y*y + z*z))
            np.testing.assert_allclose(w[s], w_ref, rtol=1e-12, atol=0.0)
            assert np.isclose(w[s].sum(), U[i, g, 0], rtol=1e-12)
            assert nv[g] > 0


def test_decrement_stop_matches_full_fit():
    """The 2-D solver's early stop: same groups fitted, fluxes unchanged to 1e-5."""
    from src.transport_2d import group_fluxes
    U = _states(seed=6)
    ref, ok = fit_cells_analytic(U, np.zeros_like(U), BOUNDS, RHO_FLOOR, N_SIGMA)
    warm = ref * (1.0 + 0.02 * np.random.default_rng(7).standard_normal(ref.shape))
    lam, ok1 = fit_cells_analytic(U, warm, BOUNDS, RHO_FLOOR, N_SIGMA, decrement=1e-3)
    assert np.array_equal(ok, ok1)
    assert not np.array_equal(lam, ref)
    for a, b in zip(group_fluxes(U, lam, ok, BOUNDS), group_fluxes(U, ref, ok, BOUNDS)):
        assert np.all(np.abs(a - b)[ok] <= 1e-5 * U[ok][:, 4:5])


def test_mean_near_box_edge_converges():
    """Peak far outside the box (erf differences cancel there): the fit still
    recovers the moments, from a cold start."""
    box = np.array([[-1.5, 0.0, 0.0, 1.0, -6.5, 6.5]])
    lam0 = np.array([0.0, 0.4, 8.0, 0.0, -0.35])
    ax = []                                 # 1-D moments 0..2 by Gauss quadrature: no erf involved
    t, w = np.polynomial.legendre.leggauss(80)
    for d in range(3):
        lo, hi = box[0, 2 * d:2 * d + 2]
        v = 0.5 * (hi - lo) * t + 0.5 * (hi + lo)
        ax.append([np.sum(w * v**k * np.exp(lam0[1 + d] * v + lam0[4] * v * v)) for k in range(3)])
    (x0, x1, x2), (y0, y1, y2), (z0, z1, z2) = ax
    U = 1e-3 * np.array([[[1.0, x1 / x0, y1 / y0, 0.0, x2 / x0 + y2 / y0 + z2 / z0]]])
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), box, RHO_FLOOR, N_SIGMA)
    assert ok.all()
    np.testing.assert_allclose(lam[0, 0, 1:], lam0[1:], rtol=1e-5, atol=1e-6)


def test_threaded_fit_is_bit_identical():
    from concurrent.futures import ThreadPoolExecutor
    U = _states(seed=2, n_cells=23)
    ref = fit_cells_analytic(U, np.zeros_like(U), BOUNDS, RHO_FLOOR, N_SIGMA)
    with ThreadPoolExecutor(3) as pool:
        for blocks in (1, 4, 40):                    # 40: more blocks than cells
            out = fit_cells_threaded(U, np.zeros_like(U), BOUNDS, RHO_FLOOR, N_SIGMA, pool, blocks)
            for a, b in zip(ref, out):
                np.testing.assert_array_equal(a, b)


def test_sample_grid_of_a_maxwellian_is_isotropic():
    """Boxes narrow in vx and vy must not cut the vz tail: the grids of an exact Maxwellian carry no stress."""
    from src.collision_table.box_poly import maxwellian_moments
    from src.physics.maxent_batch import cell_diagnostics
    e = np.array([-6.5, -2.0, 0.0, 1.0, 2.5, 4.0, 7.0])
    b = np.array([[e[i], e[i + 1], e[j], e[j + 1], -6.5, 6.5] for i in range(6) for j in range(6)])
    var = 2.0                                                # hot side of the Ma 3 shock
    U = maxwellian_moments(np.array([3.0]), np.array([[0.68, 0.68, 0.0]]), np.array([var]), b)
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), b, 1e-5, 4.0)
    _, tau, q = cell_diagnostics(U, lam, ok, b, 4.0, 30)
    assert np.abs(tau).max() < 1e-3 * 3.0 * var               # was 5.5e-3 with the window sized by the group temperature
    assert np.abs(q).max() < 1e-2


def test_cell_diagnostics_match_sample_grid():
    """Separable compiled Tx/tau/q == the driver's per-cell sample-grid version."""
    from src.physics.maxent_batch import cell_diagnostics
    from src.shock_helper import cell_stress_heatflux
    U = _states(seed=5, n_cells=6)
    G = len(BOUNDS)
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), BOUNDS, RHO_FLOOR, N_SIGMA)
    Tx, tau, q = cell_diagnostics(U, lam, ok, BOUNDS, N_SIGMA, N_FINE)
    for i in range(U.shape[0]):
        w, _, _, xs, ys, zs, off = generate_regular_samples(
            U[i], G, BOUNDS, lam[i], ok[i], N_SIGMA, N_FINE)
        rho = U[i, :, 0].sum()
        ux = U[i, :, 1].sum() / rho
        tau0, q0, _ = cell_stress_heatflux(G, w, off, xs, ys, zs)
        assert np.isclose(Tx[i], np.sum(xs**2 * w) / rho - ux**2, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(tau[i], tau0, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(q[i], q0, rtol=1e-9, atol=1e-11)


@pytest.mark.parametrize('box, lam0', [
    ([-2.0, 0.0, 4.0, 7.0, -6.5, 6.5], [-100.0, 780.0, 0.0, -91.0]),     # cold group far from v = 0: exp(beta u^2) overflows
    ([4.0, 7.0, -2.0, 0.0, -6.5, 6.5], [-900.0, 300.0, 0.5, -3.5]),      # means 1e-3 from two walls: the peaks are far outside
])
def test_realizable_extremes_are_fitted_and_transported(box, lam0):
    """The fit recovers lam and the fluxes match quadrature where exp(beta w^2) or erfc leave double range."""
    from src.transport_2d import group_fluxes
    box, lam0 = np.array([box]), np.array(lam0)
    t, w = np.polynomial.legendre.leggauss(40)
    ax = []
    for d in range(3):
        e = np.linspace(box[0, 2 * d], box[0, 2 * d + 1], 2001)          # panels far narrower than either scale
        v = (0.5 * (e[1:] + e[:-1])[:, None] + 0.5 * np.diff(e)[:, None] * t).ravel()
        f = lam0[d] * v + lam0[3] * v * v
        f = np.tile(w, 2000) * np.exp(f - f.max())
        ax.append([np.sum(f * v ** k) / f.sum() for k in range(4)])
    X, Y, Z = ax
    U = 1e-3 * np.array([[[1.0, X[1], Y[1], Z[1], X[2] + Y[2] + Z[2]]]])
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), box, RHO_FLOOR, N_SIGMA)
    assert ok.all() and np.isfinite(lam).all()
    np.testing.assert_allclose(lam[0, 0, 1:], lam0, rtol=1e-4, atol=1e-3)
    Fx, _ = group_fluxes(U, lam, ok, box, fallback=False)
    exact = 1e-3 * np.array([X[1], X[2], X[1] * Y[1], X[1] * Z[1], X[3] + X[1] * (Y[2] + Z[2])])
    np.testing.assert_allclose(Fx[0, 0], exact, rtol=1e-7, atol=1e-12)


def test_group_against_its_wall_still_gets_samples():
    """Mean 0.0055 from a wall at v = 4: exponents near -740 must not leave the group without samples (it would stop colliding)."""
    from src.physics.maxent_batch import cell_diagnostics
    box = np.array([[4.0, 7.0, 4.0, 7.0, -6.5, 6.5]])
    U = np.array([[[0.00033624, 0.00134679, 0.00153004, 0.0, 0.01301423]]])
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), box, 1e-5, 4.0)
    assert ok[0, 0]
    w, nv, lam_out, *_ = generate_regular_samples(U[0], 1, box, lam[0], ok[0], 4.0, 30)
    assert nv[0] > 0 and np.isclose(w.sum(), U[0, 0, 0], rtol=1e-12) and np.isfinite(lam_out).all()
    assert np.isfinite(cell_diagnostics(U, lam, ok, box, 4.0, 30)[1]).all()
