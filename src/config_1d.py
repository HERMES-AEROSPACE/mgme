import numpy as np


# Velocity space grid parameters
VELOCITY_SPACE = {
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

# Random simulation parameters
SIMULATION_PARAMS = {
    'n_coll': 10000,
    'cfl': 0.5,
    't_end': 40.0,
    'alpha': 1.0,
    # Per-axis sample-grid resolution for the per-cell maxent fit
    # (generate_regular_samples). Default 31. Raising it shrinks the
    # fit-vs-erf-flux quadrature mismatch (~1/n_fine) at ~n_fine^3 cost.
    # With analytic_fit: True, determines collision grid spacing.
    'n_fine': 30,
    # If True, fit the maxent dual to the CONTINUOUS (erf) moments over the
    # group box instead of the sample sum -> fit-vs-flux mismatch is exactly
    # zero at any n_fine (the principled cure for the ~0.6% downstream RH
    # deficit; also cheaper). n_fine then only sets collide()'s sample grid.
    # 2026-06-29 A/B RESULT: analytic_fit=False is UNSTABLE under the kinetic BC
    # regardless of the KT wave-speed choice — sample-fit runs diverged (limiter
    # snowballs, domain E ~2x and climbing) well before t=10, while analytic-on
    # runs ran clean to t=40. The analytic fit is required for
    # realizability/stability, not just the ~0.6% RH deficit. The wave-speed
    # choice (uniform vs per-group a_plus) barely mattered, so it was hardcoded
    # to uniform in KT_central2 and the knob removed.
    'analytic_fit': True,
    # KT central-scheme minmod limiter parameter. theta=1 is most
    # dissipative (TVD), theta=2 is least dissipative (still TVD for the
    # generalized minmod). Lower theta -> smoother, higher -> sharper.
    'theta': 1.0,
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
    #   'matched'   : like 'kinetic' but the OUTLET incoming groups are pinned to
    #                 the interior BULK downstream state (median of the deep
    #                 post-shock cells) instead of the analytic-RH reservoir. The
    #                 RH reservoir sits ~0.66% above the bulk the interior actually
    #                 equilibrates to (a non-kinematic closure/quadrature floor);
    #                 that mismatch is what drives the ~1% outlet density ramp.
    #                 Matching reservoir->bulk removes the mismatch -> flat plateau
    #                 (at the bulk value; own-asymptote/shape metrics unaffected).
    #                 Still pins only the incoming half (well-posed). Inlet identical
    #                 to 'kinetic'. Overridable at runtime via env MGME_OUTFLOW.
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
    'max_depth':                4,
    'split_mode':               'binary',
    'split_axes':               [0],
    # Number of uniform root bisections before the main loop.
    'initial_splits':           2,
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
