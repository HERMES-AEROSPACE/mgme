"""Smoke test for the 1-D shock AMR port. Exercises the new code paths
without spinning up joblib: IC integration, tree seeding, the per-step AMR
signal pass, no-op apply_splits/coarsens, and a forced split to verify
that U and lam_cache are resized correctly and mass is approximately
conserved across the partition.
"""
import numpy as np
import pytest
import sys
import os
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from src.config_1d import (VELOCITY_SPACE, PHYS_SPACE, FREESTREAM_PARAMS,
                            CONSTANTS, AMR, MASTER_GRID, SIMULATION_PARAMS)
from src.amr import VelocityGroup, fit_maxent_weights
from src.amr.shock_amr import (bounds_list_from_leaves, apply_splits,
                                apply_coarsens, partition_leaf_moments_per_cell,
                                _compute_child_bounds)
from src.physics.grid import calculate_velocity_grid
from src.shock_helper import ic


def setup_root_and_ic():
    """Build the same root + IC the driver does."""
    CX_LB, CX_UB = VELOCITY_SPACE['cx_range']
    CY_LB, CY_UB = VELOCITY_SPACE['cy_range']
    CZ_LB, CZ_UB = VELOCITY_SPACE['cz_range']
    numXj = PHYS_SPACE['num_xj']

    cx_vec, cy_vec, cz_vec, cx, cy, cz = calculate_velocity_grid(VELOCITY_SPACE)
    xj_vec = np.linspace(*PHYS_SPACE['xj_range'], numXj)

    # Match the driver's nondimensionalization.
    T1 = FREESTREAM_PARAMS['T1']; P1 = FREESTREAM_PARAMS['P1']; Ma1 = FREESTREAM_PARAMS['Ma1']
    gamma = CONSTANTS['gamma']; R = CONSTANTS['R']; m = CONSTANTS['m']; k = CONSTANTS['k']
    a1 = np.sqrt(gamma * R * T1); u1 = Ma1 * a1
    rho1 = P1/(R*T1); n1 = rho1 / m
    T2 = T1 * (((gamma-1)*Ma1**2 + 2)*(2*gamma*Ma1**2 - (gamma-1)))/((gamma+1)**2 * Ma1**2)
    P2 = P1 * ((2*gamma*Ma1**2) - (gamma-1))/(gamma+1)
    rho2 = P2/(R*T2); n2 = rho2/m; u2 = u1 * rho1/rho2
    c_ref = np.sqrt(2*k*T1/m); n_ref = n1; T_ref = T1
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
    return root, U0.copy(), numXj


def test_imports_and_seed():
    root, U, numXj = setup_root_and_ic()
    assert U.shape == (numXj, 1, 5), f'IC shape unexpected: {U.shape}'

    leaves = root.get_leaves()
    assert len(leaves) == 1

    leaf = leaves[0]
    leaf.mu = U[:, 0, :].sum(axis=0)
    assert leaf.mu[0] > 0
    result = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                 leaf.zbounds, leaf.lam)
    assert result is not None, 'Initial maxent fit failed on root'
    leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = result
    leaf.update_shadows()
    print(f'  root.mu = {leaf.mu}')
    print(f'  root.lam = {leaf.lam}')
    print(f'  shadows seeded: {[s is not None for s in leaf.shadow_mu]}')


def test_amr_no_op_with_max_depth_zero():
    root, U, numXj = setup_root_and_ic()
    leaves = root.get_leaves()
    leaf = leaves[0]
    # Force max_depth=0 regardless of what config_1d carries.
    leaf.max_depth = 0
    leaf.mu = U[:, 0, :].sum(axis=0)
    result = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                 leaf.zbounds, leaf.lam)
    leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = result
    leaf.update_shadows()

    lam_cache = np.zeros((numXj, 1, 5))
    # Force the gates to be open; with max_depth=0 the split should still
    # be denied via can_split.
    leaf.kl_accum = 10.0
    leaf.rate_ema = 1.0
    amr_test = dict(AMR); amr_test['max_depth'] = 0
    U_new, lam_new = apply_splits(root, U, lam_cache, amr_test, 1)
    assert U_new.shape == U.shape, f'Split fired despite max_depth=0: {U_new.shape}'
    assert len(root.get_leaves()) == 1
    print('  max_depth=0 correctly blocks split')


def _populate_lam_cache_from_regenerate(U, bounds_list, analytic_fit=None):
    """Run one round of generate_regular_samples per cell to fill lam_cache.
    This mirrors what happens inside the joblib step in the real driver
    and gives partition_leaf_moments_per_cell a properly-normalized lam
    fit on the same clipped fine grid the partition uses.

    Grid params come from SIMULATION_PARAMS — the same source apply_splits
    defaults to — so the fit grid and the partition grid cannot drift apart
    here the way they did in the code under test."""
    from src.shock_helper import generate_regular_samples
    from src.config_1d import SIMULATION_PARAMS
    if analytic_fit is None:
        analytic_fit = SIMULATION_PARAMS['analytic_fit']
    numXj, num_groups, _ = U.shape
    lam_cache = np.zeros((numXj, num_groups, 5))
    for i in range(numXj):
        _, _, lam_out, _, _, _, _ = generate_regular_samples(
            i, U[i], num_groups, bounds_list, lam_cache[i],
            n_sigma=SIMULATION_PARAMS['n_sigma'],
            n_fine=SIMULATION_PARAMS['n_fine'],
            analytic_fit=analytic_fit)
        lam_cache[i] = lam_out
    return lam_cache


@pytest.mark.parametrize('analytic_fit', [False, True])
def test_forced_binary_split_resizes_arrays(analytic_fit):
    """With max_depth raised, forcing a split should produce 2 leaves and
    a (numXj, 2, 5) U array.

    Run for both fit paths. analytic_fit=True (the driver's setting) fits the
    dual to the continuous erf moments over the group box, then renormalizes
    lam[0] back to the sample-sum convention on the fine grid — so the
    partition's grid-consistency requirement is identical either way, and both
    must conserve mass exactly.

    Mass conservation across the partition is EXACT, not approximate: the
    children's sample nodes are exactly the parent's, partitioned by the
    child bounds, so their weights re-sum to the parent's mass to machine
    precision. (This assertion previously read `< 0.10` on the belief that
    the partition was inherently lossy at the few-percent level. It wasn't —
    that error was partition_leaf_moments_per_cell reconstructing w on a
    different grid than the fit calibrated lam[0] against, and the loose
    bound let a 9.4% mismatch pass unnoticed until an n_sigma change pushed
    it to 110%. Keep this tight; it is the regression test for that.)"""
    root, U, numXj = setup_root_and_ic()
    leaves = root.get_leaves()
    leaf = leaves[0]
    leaf.mu = U[:, 0, :].sum(axis=0)
    result = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                 leaf.zbounds, leaf.lam)
    leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = result
    leaf.update_shadows()

    # Populate lam_cache the same way the joblib step would — a real
    # Newton fit on the per-cell clipped fine grid.
    bl = bounds_list_from_leaves(leaves)
    lam_cache = _populate_lam_cache_from_regenerate(U, bl, analytic_fit)
    print(f'  lam_cache populated (analytic_fit={analytic_fit}), '
          f'shape={lam_cache.shape}')

    leaf.kl_accum = 10.0
    leaf.rate_ema = 1.0

    amr_test = dict(AMR)
    amr_test['max_depth'] = 4
    leaf.max_depth = 4

    U_new, lam_new = apply_splits(root, U, lam_cache, amr_test, 1)
    new_leaves = root.get_leaves()
    print(f'  leaves after split: {len(new_leaves)}')
    print(f'  U shape: {U_new.shape}, lam_cache shape: {lam_new.shape}')
    assert len(new_leaves) == 2, f'Expected 2 leaves, got {len(new_leaves)}'
    assert U_new.shape == (numXj, 2, 5)
    assert lam_new.shape == (numXj, 2, 5)

    # Mass conservation per cell: sum of child rho should approximate parent rho.
    parent_rho = U[:, 0, 0]
    child_rho_sum = U_new[:, :, 0].sum(axis=1)
    # Skip cells with effectively zero parent mass.
    nz = parent_rho > 1e-3
    rel_err = np.max(np.abs(child_rho_sum[nz] - parent_rho[nz]) / parent_rho[nz])
    print(f'  max relative mass error per cell after split: {rel_err:.3e}')
    # Exact to machine precision when the fit grid and the partition grid agree.
    # A regression that desyncs them shows up here as percent-level error.
    assert rel_err < 1e-12, f'Split partition lost mass: {rel_err:.3e}'


def test_partition_helper_directly():
    """Sanity that partition_leaf_moments_per_cell runs and bisects mass
    across the child boundary. We don't assert absolute mass since lam
    here is not fit to the partition's clipped grid (in the real run
    lam_cache is, hence apply_splits's mass conservation works)."""
    leaf_bounds = ([-15.0, 17.0], [-15.0, 15.0], [-15.0, 15.0])
    beta = 0.5
    A_val = 1.0 * (beta / np.pi) ** 1.5
    lam_g = np.array([np.log(A_val), 0.0, 0.0, 0.0, -beta])
    U_g = np.array([1.0, 0.0, 0.0, 0.0, 1.5])

    child_bounds = [
        ([-15.0, 1.0], [-15.0, 15.0], [-15.0, 15.0]),
        ([1.0, 17.0], [-15.0, 15.0], [-15.0, 15.0]),
    ]
    children_U = partition_leaf_moments_per_cell(
        U_g, lam_g, leaf_bounds, child_bounds,
        n_fine=SIMULATION_PARAMS['n_fine'], n_sigma=SIMULATION_PARAMS['n_sigma'])
    print(f'  partition output (rho per child): {children_U[:, 0]}')
    print(f'  partition output (px per child):  {children_U[:, 1]}')
    # u_truncated for u=0 is 0, so the clipped grid is centered on 0.
    # With child boundary at x=1 and a symmetric Maxwellian, left child
    # gets >50% of mass, right child <50%.
    assert children_U[0, 0] > children_U[1, 0], \
        'Left child should have more mass than right (boundary at x=1)'
    assert children_U[1, 0] > 0, 'Right child should have nonzero mass'


def test_initial_splits_yields_multiple_leaves():
    """initial_splits > 0 should bisect the root before the main loop so
    collide() has somewhere to scatter — without this, single-group runs
    return zero collision drive and AMR signals never build."""
    root, U, numXj = setup_root_and_ic()
    leaf = root.get_leaves()[0]
    # Capture the root velocity box before splitting so the expected bisection
    # boundaries are derived from config (CX_LB/CX_UB), not hardcoded.
    x_lo0, x_hi0 = float(leaf.xbounds[0]), float(leaf.xbounds[1])
    # Make leaf splittable (master grid + max_depth must allow it).
    leaf.max_depth = 4
    leaf.mu = U[:, 0, :].sum(axis=0)
    result = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                 leaf.zbounds, leaf.lam)
    assert result is not None
    leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = result
    leaf.update_shadows()

    # Apply 2 initial bisections along axis 0.
    n_initial = 2
    for _ in range(n_initial):
        leaves_now = root.get_leaves()
        for leaf in leaves_now:
            if leaf.can_split(leaf.split_dim):
                leaf.split(0)
        # Re-fit aggregates so the next pass has fresh shadows.
        for leaf in root.get_leaves():
            leaf.mu = U[:, 0, :].sum(axis=0)  # placeholder; just for re-seeding
            r = fit_maxent_weights(leaf.mu, leaf.xbounds, leaf.ybounds,
                                    leaf.zbounds, leaf.lam)
            if r is not None:
                leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = r
                leaf.update_shadows()

    final_leaves = root.get_leaves()
    print(f'  leaves after {n_initial} initial splits: {len(final_leaves)}')
    print(f'  bounds: {[(l.xbounds[0], l.xbounds[1]) for l in final_leaves]}')
    assert len(final_leaves) == 4, f'Expected 4 leaves, got {len(final_leaves)}'
    # Verify boundaries are bisected midpoints: 2 bisections of [x_lo0, x_hi0]
    # along axis 0 give left edges at x_lo0 + k*(x_hi0-x_lo0)/4, k=0..3.
    xlos = sorted(l.xbounds[0] for l in final_leaves)
    span = x_hi0 - x_lo0
    expected = [x_lo0 + k * span / 4 for k in range(4)]
    for got, exp in zip(xlos, expected):
        assert abs(got - exp) < 1e-9, f'Unexpected bound: {got} != {exp}'


def main():
    print('test_imports_and_seed:')
    test_imports_and_seed()
    print('  OK\n')

    print('test_amr_no_op_with_max_depth_zero:')
    test_amr_no_op_with_max_depth_zero()
    print('  OK\n')

    print('test_partition_helper_directly:')
    test_partition_helper_directly()
    print('  OK\n')

    print('test_forced_binary_split_resizes_arrays:')
    test_forced_binary_split_resizes_arrays()
    print('  OK\n')

    print('test_initial_splits_yields_multiple_leaves:')
    test_initial_splits_yields_multiple_leaves()
    print('  OK\n')

    print('ALL SMOKE TESTS PASSED')


if __name__ == '__main__':
    main()
