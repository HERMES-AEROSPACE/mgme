import numpy as np


# Velocity space grid parameters
VELOCITY_SPACE = {
    # 'num_cx': 106,
    # 'num_cy': 106,
    # 'num_cz': 106,
    # 'cx_range': (-5.0, 5.5),
    # 'cy_range': (-5.0, 5.5),
    # 'cz_range': (-5.0, 5.5)
    # Ma=3 sizing: u1≈2.87, u2≈0.96, v_th1≈0.74, v_th2≈1.42 (units of c_ref,
    # c_ref=sqrt(2 R T_ref), T_ref=273; RH gives rho2/rho1=3, T2=1100K). cx
    # covers u2 - ~4*v_th2 ≈ -4.7 to u1 + ~5*v_th1 ≈ 6.6 with pad -> (-5, 7);
    # cy/cz cover ±~3.9*v_th2 ≈ ±5.5 -> (-5.5, 5.5). dcx≈0.1 resolves the cold
    # upstream beam (width v_th1≈0.74).
    'num_cx': 228,
    'num_cy': 117,
    'num_cz': 117,
    'cx_range': (-14.0, 18.5),
    'cy_range': (-16.5, 16.5),
    'cz_range': (-16.5, 16.5)
}

PHYS_SPACE = {
    'num_xj': 151,
    'xj_range': [-15, 15]
}

# Group parameters
GROUP_PARAMS = {
    # 'ci_cx': np.array([-5.0, -1.0, 0.0, 1.0, 2.0]),
    # 'cf_cx': np.array([-1.0, 0.0, 1.0, 2.0, 5.5]),
    # 'group_bounds_cx': np.array([[0, 41], [40, 51], [50, 61], [60, 71], [70, 106]]),
    # 'ci_cy': np.array([-5.0]), 
    # 'cf_cy': np.array([5.5]),
    # 'group_bounds_cy': np.array([[0, 106]]),
    # 'ci_cz': np.array([-5.0]), 
    # 'cf_cz': np.array([5.5]),
    # 'group_bounds_cz': np.array([[0, 106]])
    'ci_cx': np.array([-15.0, -7.0, 0.0, 6.5]),
    'cf_cx': np.array([-7.0, 0.0, 6.5, 17.0]),
    'group_bounds_cx': np.array([[0, 81], [80, 151], [150, 216], [215, 321]]),
    'ci_cy': np.array([-15.0]), 
    'cf_cy': np.array([15.0]),
    'group_bounds_cy': np.array([[0, 106]]),
    'ci_cz': np.array([-15.0]), 
    'cf_cz': np.array([15.0]),
    'group_bounds_cz': np.array([[0, 106]])
}

# Random simulation parameters
SIMULATION_PARAMS = {
    'n_coll': 10000,
    'cfl': 0.5,
    't_end': 40.0,
    'alpha': 1.0,
    # Per-axis sample-grid resolution for the per-cell maxent fit
    # (generate_regular_samples). Default 31. Raising it shrinks the
    # fit-vs-erf-flux quadrature mismatch (~1/n_fine) at ~n_fine^3 cost.
    'n_fine': 30,
    # If True, fit the maxent dual to the CONTINUOUS (erf) moments over the
    # group box instead of the sample sum -> fit-vs-flux mismatch is exactly
    # zero at any n_fine (the principled cure for the ~0.6% downstream RH
    # deficit; also cheaper). n_fine then only sets collide()'s sample grid.
    'analytic_fit': True,
    # KT central-scheme minmod limiter parameter. theta=1 is most
    # dissipative (TVD), theta=2 is least dissipative (still TVD for the
    # generalized minmod). Lower theta -> smoother, higher -> sharper.
    'theta': 1.0,
    # Use a single global KT dissipation speed for all groups (see KT_central2).
    # 2026-06-18: True while testing the 'kinetic' BC, to remove the per-group
    # a_plus drift confound and isolate the BC effect.
    'uniform_a_plus': True,
    # Outflow BC mode: 'zerograd' | 'dirichlet' | 'kinetic' (see driver).
    #   'zerograd'  : U[-1]=U[-2] (the default / safety fallback; under-specified
    #                 for subsonic outflow -> drifts).
    #   'dirichlet' : pin all 5 moments to the RH downstream Maxwellian. Arrests
    #                 the drift but OVER-specifies -> ~10-cell outlet boundary
    #                 layer. Simple stationary reference.
    #   'kinetic'   : group-based upwinding BC (needs AMR['force_zero_split']=True).
    #                 Per group: incoming groups (pointing into the domain) ->
    #                 equilibrium reservoir (freestream at inlet, RH at outlet);
    #                 outgoing groups -> zero-gradient. The kinetic-correct BC;
    #                 pins only the incoming half so it anchors WITHOUT the
    #                 'dirichlet' boundary layer, and auto-handles supersonic
    #                 inlet (~all incoming) vs subsonic outlet (mixed). Makes the
    #                 INLET group-dependent too. (Damps drift strongly but a small
    #                 residual remains -- see project_shock_kinetic_bc.)
    'outflow_mode': 'kinetic',
}

CONSTANTS = {
    'm': 6.63e-26,
    'k': 1.380649e-23,
    'R': 208.12055672374083,
    'gamma': 1.6666666666666667,
    'd': 3.974e-10
}

FREESTREAM_PARAMS = {
    'T1': 300,
    'P1': 6.67,
    'Ma1': 9.0,
    'omega': 0.7  # Variable Hard Sphere Model: 1.0 - Pseudo-Maxwell, 0.5 - Hard Sphere, 0.811 - VHS Argon
}

# Single source of truth for the per-cell, per-group low-density gate used
# by sample fits, flux closure, and AMR partition. Distinct from
# VelocityGroup.n_threshold (1e-6), which is the cell-summed leaf-empty
# floor — this is the per-cell scale, typically 10x larger.
THRESHOLDS = {
    'cell_rho_floor': 1e-5,
}

# AMR (velocity-space refinement) parameters. Mirrors config_0d.AMR but
# tuned for the shock's velocity-space scale. Knob meanings: see config_0d.
AMR = {
    # Force a permanent group boundary at vx=0 after the initial splits so no
    # group straddles zero. Required by outflow_mode='kinetic' (exact
    # incoming/outgoing classification). Bisection preserves it and coarsening
    # is off, so it persists for the whole run.
    'force_zero_split':         True,
    'KL_accum_threshold':       0.01,
    # rate_coarsen_threshold=0 -> `rate_ema < 0` is always False -> coarsening
    # disabled entirely. Restore to 0.0001 for default behavior.
    # 2026-05-20: 0 to FREEZE the partition for the 32-group resolution test
    # (no merges).
    'rate_coarsen_threshold':   0,
    'rate_split_threshold':     0.001,
    'rate_ema_gamma':           0.9,
    'entropy_coarsen_threshold': 0.005,
    'min_lifetime':             3,
    # max_depth=0 disables runtime AMR splitting. 2026-05-20: 0 to FREEZE the
    # partition for the 32-group resolution test (no splits). extra_x_splits
    # bypasses max_depth, so the 32 explicit groups are still built; only
    # runtime split/merge is frozen. Restore to 4 for normal AMR runs.
    'max_depth':                4,
    'split_mode':               'binary',
    'split_axes':               [0],
    # Number of uniform root bisections before the main loop. 2026-05-20: 0
    # for the 32-group test — the partition is built entirely by
    # extra_x_splits below, so no uniform pre-split is wanted. (initial_splits=0
    # alone would leave a single group; extra_x_splits supplies all 32.)
    'initial_splits':           2,
    # Targeted splits along axis 0 at explicit velocity values (v / v_th,1,
    # same units as CX_LB/CX_UB). Applied after the initial_splits loop; each
    # target splits whichever current leaf straddles it into [xlo, target] and
    # [target, xhi]. Bypasses max_depth. Empty list = no targeted splits.
    # 2026-05-20: 32-group resolution test. 28 fine groups uniformly span the
    # shock-interior band [-9, 14] (covers the post-shock Maxwellian to ~3σ
    # and the cold beam at u1≈8.6); 2 coarse groups at each end ([-15,-12,-9]
    # and [14,16,18]) reach the velocity-domain walls. 31 boundaries -> 32
    # static groups. Tests whether group resolution alone closes the
    # shock-thickness gap or whether it plateaus at the closure ceiling.
    # 'extra_x_splits':           [float(v) for v in sorted(
    #     [-12.0, -9.0, 14.0, 16.0]
    #     + list(np.linspace(-9.0, 14.0, 18)[1:-1])
    # )],
}

# Master sample grid for the AMR signal machinery (NOT for collide samples).
# VelocityGroup.set_master_grid populates the per-leaf weights used by
# accumulate_kl, update_shadows, and coarsen_entropy_increase. The shock's
# collide+flux samples are still built per-cell by generate_regular_samples
# on its own 31^3 clipped grid.
MASTER_GRID = {
    'bounds':              ((-14.0, 18.5), (-16.5, 16.5), (-16.5, 16.5)),
    'spacing':             (0.01, 1.0, 1.0),
    'min_points_per_axis': 3,
}
