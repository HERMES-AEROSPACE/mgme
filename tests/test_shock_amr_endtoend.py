"""End-to-end smoke through the joblib path: 2 iterations of the actual
shock driver loop with AMR disabled (max_depth=0). Verifies that the
full pipeline (IC → AMR signal pass → joblib collide+flux → transport)
runs without exceptions and produces sensible output shape.
"""
import os
import sys
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

# Patch the simulation to a tiny t_end before importing the driver. The
# driver's `n_iters = ceil(int(t_end/dt)/100)*100 + 1` rounds up to a
# multiple of 100, so to actually run 1-2 iters we need to monkey-patch
# n_iters inside run_simulation. Easier: build the driver pieces inline
# and run a couple iterations manually.

from src.config_1d import (VELOCITY_SPACE, PHYS_SPACE, FREESTREAM_PARAMS,
                            CONSTANTS, AMR, MASTER_GRID, SIMULATION_PARAMS)
from src.amr import VelocityGroup, fit_maxent_weights
from src.amr.shock_amr import (bounds_list_from_leaves, apply_splits,
                                apply_coarsens)
from src.physics.grid import calculate_velocity_grid
from src.physics.collide import collide
from src.shock_helper import ic, KT_central2, KT_central2_v2, generate_regular_samples, calc_flux_int
from joblib import Parallel, delayed, parallel_backend
from numba import types
from scipy import special


def test_end_to_end():
    # Setup mirrors run_simulation up to the IC.
    gamma = CONSTANTS['gamma']; R = CONSTANTS['R']; d = CONSTANTS['d']
    T1 = FREESTREAM_PARAMS['T1']; P1 = FREESTREAM_PARAMS['P1']
    Ma1 = FREESTREAM_PARAMS['Ma1']; m = CONSTANTS['m']; k = CONSTANTS['k']
    omega = FREESTREAM_PARAMS['omega']
    alpha = SIMULATION_PARAMS['alpha']; n_coll = SIMULATION_PARAMS['n_coll']
    CX_LB, CX_UB = VELOCITY_SPACE['cx_range']
    CY_LB, CY_UB = VELOCITY_SPACE['cy_range']
    CZ_LB, CZ_UB = VELOCITY_SPACE['cz_range']
    key_type = types.UniTuple(types.int64, 2)

    a1 = np.sqrt(gamma * R * T1); u1 = Ma1 * a1
    rho1 = P1/(R*T1); n1 = rho1/m; m_r = 0.5
    T2 = T1 * (((gamma-1)*Ma1**2 + 2)*(2*gamma*Ma1**2 - (gamma-1)))/((gamma+1)**2 * Ma1**2)
    P2 = P1 * ((2*gamma*Ma1**2) - (gamma-1))/(gamma+1)
    rho2 = P2/(R*T2); n2 = rho2/m; u2 = u1 * rho1/rho2
    c_ref = np.sqrt(2*k*T1/m); n_ref = n1; T_ref = T1
    gamma_omega = special.gamma(5/2 - omega)
    sigma_coeff_hat = 1/gamma_omega * (1 / m_r)**(0.5 - omega)

    cx_vec, cy_vec, cz_vec, cx, cy, cz = calculate_velocity_grid(VELOCITY_SPACE)
    xj_vec = np.linspace(*PHYS_SPACE['xj_range'], PHYS_SPACE['num_xj'])
    dx = np.abs(xj_vec[1] - xj_vec[0])
    numXj = PHYS_SPACE['num_xj']

    cfl = SIMULATION_PARAMS['cfl']; T_d = 1.0
    v_max = max(abs(CX_UB), abs(CX_LB))
    tc_vhs = 1 / (2 * (d/CONSTANTS['d'])**2 * (n2/n_ref) * np.sqrt(2 * T_d/np.pi) * (T2/T_ref/T_d)**(1-omega))
    tc_conv = dx / v_max
    dt = np.round(cfl * min(tc_vhs, tc_conv), 3)
    print(f'dt = {dt}')

    transition_start, transition_end = -25, 15
    t_ramp = np.clip((xj_vec - transition_start)/(transition_end - transition_start), 0, 1)
    cosine = 0.5*(1 - np.cos(np.pi * t_ramp))
    T_val = (T1 + cosine*(T2-T1))/T_ref
    u_val = (u1 + cosine*(u2-u1))/c_ref
    n_val = (n1 + cosine*(n2-n1))/n_ref

    VelocityGroup.set_amr_config(AMR)
    VelocityGroup.set_master_grid(MASTER_GRID)
    root = VelocityGroup(
        bounds=np.array([[CX_LB, CX_UB], [CY_LB, CY_UB], [CZ_LB, CZ_UB]]),
        depth=0, max_depth=AMR['max_depth'],
        split_axes=AMR['split_axes'],
        split_mode=AMR['split_mode'],
    )
    sgb = np.array([[[0, VELOCITY_SPACE['num_cx']],
                     [0, VELOCITY_SPACE['num_cy']],
                     [0, VELOCITY_SPACE['num_cz']]]])
    U0, _ = ic(cx, cy, cz, cx_vec, cy_vec, cz_vec,
               n_val, u_val, T_val,
               VELOCITY_SPACE['num_cx'], VELOCITY_SPACE['num_cy'], VELOCITY_SPACE['num_cz'],
               numXj, 1, sgb)
    U = U0.copy()
    print(f'U shape: {U.shape}, mass total: {U[:, :, 0].sum():.3f}')

    leaves = root.get_leaves()
    for g, leaf in enumerate(leaves):
        leaf.mu = U[:, g, :].sum(axis=0)
        result = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds, leaf.zbounds, leaf.lam)
        assert result is not None
        leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = result
        leaf.update_shadows()

    bounds_list = bounds_list_from_leaves(leaves)
    num_groups = len(leaves)
    lam_cache = np.zeros((numXj, num_groups, 5))
    k1_c_prev = np.zeros((numXj, num_groups, 5))

    def step(i, U_i, bounds_list, num_groups, CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB,
             key_type, sigma_coeff_hat, omega, alpha, lam_cache_i):
        weights, num_valid_samples, lam_out, x_s, y_s, z_s, offsets = generate_regular_samples(
            i, U_i, num_groups, bounds_list, lam_cache_i)
        coll = collide(x_s, y_s, z_s, weights, num_valid_samples, bounds_list,
                       num_groups, n_coll, CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB,
                       key_type, sigma_coeff_hat, omega, alpha)
        flux = calc_flux_int(num_groups, weights, offsets, x_s, y_s, z_s)
        rho  = np.sum(U_i[:, 0])
        rhou = np.sum(U_i[:, 1])
        ux   = rhou / rho if rho > 0 else 0.0
        second_moment_x = 0.0
        for j in range(num_groups):
            start = int(offsets[j]); end = int(offsets[j+1])
            second_moment_x += np.sum(x_s[start:end]**2 * weights[start:end])
        Tx = second_moment_x / rho - ux**2 if rho > 0 else 0.0
        return i, coll, flux, lam_out, Tx

    # Use n_jobs=4 for the smoke test to avoid 32-process startup overhead.
    n_jobs = 4
    n_iters_test = 3

    for t in range(1, n_iters_test):
        print(f'\n--- iter {t} ---')
        U[0, :] = U0[0, :]
        U[-1, :] = U[-2, :]

        # AMR signal pass
        leaves = root.get_leaves()
        mu_total = U.sum(axis=(0, 1))
        mu_total_norm = np.linalg.norm(mu_total)
        for g, leaf in enumerate(leaves):
            leaf.mu = U[:, g, :].sum(axis=0)
            result = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds, leaf.zbounds, leaf.lam)
            if result is not None:
                leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = result
            coll_g_global = k1_c_prev[:, g, :].sum(axis=0)
            leaf.update_rate(coll_g_global, dt, mu_total_norm)
            leaf.accumulate_kl()

        U, lam_cache = apply_splits(root, U, lam_cache, AMR, t)
        U, lam_cache = apply_coarsens(root, U, lam_cache, AMR, t)

        leaves = root.get_leaves()
        num_groups = len(leaves)
        bounds_list = bounds_list_from_leaves(leaves)
        print(f'  num_groups={num_groups}, mass={U[:, :, 0].sum():.3f}')

        k1_c = np.zeros((numXj, num_groups, 5))
        F1   = np.zeros((numXj, num_groups, 5))

        with parallel_backend('loky', inner_max_num_threads=1):
            step_dt = Parallel(n_jobs=n_jobs)(
                delayed(step)(i, U[i], bounds_list, num_groups,
                              CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB,
                              key_type, sigma_coeff_hat, omega, alpha,
                              lam_cache[i])
                for i in range(numXj)
            )

        for i, coll, flux, lam_out, Tx in step_dt:
            for j in range(5):
                k1_c[i, :, j] = coll[j]
            F1[i] = flux
            lam_cache[i] = lam_out

        k1_f = KT_central2(U, F1, numXj, num_groups, dt, dx, bounds_list, 1.0,
                           True, 1.0)
        # M0 guard: the interface-loop transport must match the legacy per-cell
        # form to ~1e-13 on these REAL (post-collide, limiter-active) fields.
        k1_f_v2 = KT_central2_v2(U, F1, numXj, num_groups, dt, dx, bounds_list,
                                 1.0, True, 1.0)
        assert np.allclose(k1_f_v2, k1_f, rtol=0.0, atol=1e-13), \
            'KT_central2_v2 diverged from KT_central2 on real fields: ' \
            'max|diff|={:.3e}'.format(np.max(np.abs(k1_f_v2 - k1_f)))
        U += (k1_f + k1_c) * dt
        k1_c_prev = k1_c

        print(f'  post-update mass={U[:, :, 0].sum():.3f}, '
              f'rho_min={U[:, :, 0].min():.4f}, rho_max={U[:, :, 0].max():.4f}')
        assert np.all(np.isfinite(U)), 'NaN/inf in U!'

    print('\nEND-TO-END SMOKE PASSED')


if __name__ == '__main__':
    test_end_to_end()
