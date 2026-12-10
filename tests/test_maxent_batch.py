"""Batched compiled maxent fit (physics/maxent_batch) vs the per-group Python
solver it replaces in the shock step.

Synthetic states only: each group holds the exact continuous moments of a
truncated Maxwellian in a vx slab (the shock's split_axes=[0] layout), plus
cells that trip each of generate_regular_samples' pre-fit gates.
"""
import numpy as np
import pytest

from src.physics.maxent import analytic_moments_hessian, solve_group_newton_analytic
from src.physics.maxent_batch import fit_cells_analytic, _solve5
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


def test_sample_grid_matches_generate_regular_samples():
    """Precomputed-fit path == the old per-group analytic path, given the
    converged lam as warm start (so the old path skips CVXPY)."""
    U = _states(seed=3, n_cells=8)
    G = len(BOUNDS)
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), BOUNDS, RHO_FLOOR, N_SIGMA)
    for i in range(U.shape[0]):
        new = generate_regular_samples(i, U[i], G, BOUNDS, lam[i], n_sigma=N_SIGMA,
                                       n_fine=N_FINE, analytic_fit=True,
                                       lam_fit=lam[i], fit_ok=ok[i])
        old = generate_regular_samples(i, U[i], G, BOUNDS, lam[i], n_sigma=N_SIGMA,
                                       n_fine=N_FINE, analytic_fit=True)
        w_new, nv_new, lam_out_new, x_new = new[0], new[1], new[2], new[3]
        w_old, nv_old, lam_out_old, x_old = old[0], old[1], old[2], old[3]
        assert np.array_equal(nv_new > 0, nv_old > 0)
        np.testing.assert_array_equal(x_new, x_old)
        np.testing.assert_allclose(w_new, w_old, rtol=1e-8, atol=1e-300)
        np.testing.assert_allclose(lam_out_new, lam_out_old, rtol=1e-8, atol=1e-10)
        # lam_out carries the GRID lam[0] calibration: weights sum to the mass
        for g in range(G):
            if ok[i, g]:
                s = slice(g * N_FINE**3, (g + 1) * N_FINE**3)
                assert np.isclose(w_new[s].sum(), U[i, g, 0], rtol=1e-12)


def test_solve5_matches_numpy():
    rng = np.random.default_rng(4)
    for _ in range(50):
        A = rng.standard_normal((5, 5))
        H = A @ A.T + 1e-3 * np.eye(5)
        g = rng.standard_normal(5)
        x = np.empty(5)
        assert _solve5(H, g, x, np.empty((5, 5)), np.empty(5, np.int64))
        np.testing.assert_allclose(x, np.linalg.solve(H, g), rtol=1e-8, atol=1e-10)
    assert not _solve5(np.zeros((5, 5)), np.ones(5), np.empty(5),
                       np.empty((5, 5)), np.empty(5, np.int64))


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
            i, U[i], G, BOUNDS, lam[i], n_sigma=N_SIGMA, n_fine=N_FINE,
            analytic_fit=True, lam_fit=lam[i], fit_ok=ok[i])
        rho = U[i, :, 0].sum()
        ux = U[i, :, 1].sum() / rho
        tau0, q0, _ = cell_stress_heatflux(G, w, off, xs, ys, zs)
        assert np.isclose(Tx[i], np.sum(xs**2 * w) / rho - ux**2, rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(tau[i], tau0, rtol=1e-9, atol=1e-11)
        np.testing.assert_allclose(q[i], q0, rtol=1e-9, atol=1e-11)
