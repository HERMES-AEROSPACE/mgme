import numpy as np


# Velocity space grid parameters
VELOCITY_SPACE = {
    # Ma=3 sizing: u1≈2.87, u2≈0.96, v_th1≈0.74, v_th2≈1.42 (units of c_ref,
    # c_ref=sqrt(2 R T_ref), T_ref=273; RH gives rho2/rho1=3, T2=1100K). cx
    # covers u2 - ~4*v_th2 ≈ -4.7 to u1 + ~5*v_th1 ≈ 6.6 with pad -> (-5, 7);
    # cy/cz cover ±~3.9*v_th2 ≈ ±5.5 -> (-5.5, 5.5). dcx≈0.1 resolves the cold
    # upstream beam (width v_th1≈0.74).
    'num_cx': 88,
    'num_cy': 47,
    'num_cz': 47,
    'cx_range': (-5.5, 7.0),
    'cy_range': (-6.5, 6.5),
    'cz_range': (-6.5, 6.5)
}

PHYS_SPACE = {
    'num_xj': 151,
    'xj_range': [-15, 15]
}

# Random simulation parameters
SIMULATION_PARAMS = {
    'n_coll': 10000,
    'cfl': 0.5,
    't_end': 66.0,
    'alpha': 1.0,
    # Per-axis sample-grid resolution for the per-cell maxent fit
    # (generate_regular_samples). Default 31. Raising it shrinks the
    # fit-vs-erf-flux quadrature mismatch (~1/n_fine) at ~n_fine^3 cost.
    # With analytic_fit: True, determines collision grid spacing.
    'n_fine': 30,
    # Extent of that sample grid, in group thermal speeds: the grid spans
    # u_g +/- n_sigma*sqrt(T_g), clipped to the group box. n_sigma=3 cuts the
    # PERPENDICULAR (y/z) Maxwellian tails, dropping ~0.5% of the transverse
    # variance and biasing var_x/(T/2) high by ~+0.35%. Combined with midpoint
    # sample nodes (see generate_regular_samples) this drives the spurious
    # downstream tau_xx from ~+1.5% to ~+0.14% (7 groups, measured in 0-D).
    'n_sigma': 4.0,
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
    # With analytic_fit: solve every cell's maxent Newton in one compiled call
    # (physics/maxent_batch.fit_cells_analytic, ~100x the per-group Python
    # solver). Cold starts seed from the Maxwellian instead of CVXPY.
    'batched_fit': True,
    # Collision operator: 'mc' = sample grids + collide() (Monte Carlo);
    # 'surrogate' = pair-polynomial model (physics/collide_surrogate), trained
    # by collision_table/shock_pair for ONE partition, so it needs
    # AMR['fixed_partition_cuts'] to reproduce that partition.
    'collision_model': 'mc',
    'surrogate_model': None,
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
    #                 INLET group-dependent too. Overridable at runtime via env
    #                 MGME_OUTFLOW. With the tau_xx quadrature fix (midpoint sample
    #                 nodes + n_sigma=4) the downstream now sits on RH (+-0.3% across
    #                 Ma2-10) with no drift, so 'kinetic' needs no plateau lever --
    #                 the former 'matched' reservoir-vs-bulk BC was removed as
    #                 obsolete (see project_shock_kinetic_bc / project_dsmc_mfp_sync).
    'outflow_mode': 'kinetic',
}

# Auto-stop criterion. Runs CANNOT be restarted, so rather than guessing a fixed
# t_end the driver halts when the solution stops evolving. Two metrics, both of
# which must pass ('both' = the default and the conservative choice):
#
#  T_down  -- peak-to-peak spread of the downstream T plateau (median of the deep
#             post-shock cells) over `window` trailing samples, / T_down, below
#             `rel_tol`. Energy relaxation lags mass transport, so a flat T_down
#             says the STATE has settled. Validated on Ma3 (~7e-3 drifting,
#             ~6e-4 flat).
#
#  thickness -- the quantity the sweep actually reports, so converge on it
#             directly rather than trusting T_down as a proxy. Per-snapshot
#             max|d(n_scaled)/dx|. It is NOISY (measured Ma2 7g: 1.34% sd per
#             snapshot, lag-1 autocorr 0.24), so a peak-to-peak test would fire
#             on noise. Instead: split the trailing `th_window` samples in half
#             and compare the two half-MEANS -- averaging kills the fast noise,
#             while any residual trend shows up as a difference between halves.
#             Fires when |mean(2nd half) - mean(1st half)| / mean < th_rel_tol.
#
# MEASURED 2026-07-16 (Ma2 7g, 9000-step probe, CONVERGENCE off): the physical
# transient ends at step ~2000; thereafter thickness has NO trend, only ~1.34%
# per-snapshot fluctuation. So min_steps=2000 already excludes the transient and
# the old T_down-only stop at ~2800 was NOT badly wrong -- its 20-snapshot
# reporting window merely reached ~200 steps back into the ramp. The thickness
# gate makes that explicit instead of implicit, and generalizes across Mach
# (the transient length is Mach-dependent; min_steps alone is not).
# See [[project_thickness_convergence_noise]] for the noise floor.
CONVERGENCE = {
    'enable':      True,
    'metric':      'both',  # 'T_down' | 'thickness' | 'both'
    'rel_tol':     1e-3,    # peak-to-peak(T_down) / T_down over `window`
    'window':      10,      # trailing recorded samples (x the 50-step save cadence)
    'th_rel_tol':  0.01,    # |half-mean difference| / mean of thickness
    'th_window':   40,      # trailing samples for the split-half test (=2000 steps)
    'min_steps':   2000,    # never declare convergence before this step (IC transient)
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
    'Ma1': 3.0,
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
    # Nats PER PARTICLE (unit changed 2026-07-30; the retired
    # `entropy_coarsen_threshold` was absolute — see config_0d and AMR.md).
    # Inert here while rate_coarsen_threshold is 0, but kept in sync so
    # re-enabling coarsening does not resurrect the old unit.
    'info_loss_coarsen_threshold': 2e-4,
    'min_lifetime':             3,
    'max_depth':                3,
    'split_mode':               'binary',
    'split_axes':               [0],
    # Number of uniform root bisections before the main loop.
    'initial_splits':           2,
    # Fixed partition, no runtime AMR: vx cuts to make at startup (must include
    # the initial_splits / force_zero_split edges). None = runtime AMR as usual.
    # Ma3 settles on these 7 groups by step 51 (identical in every run):
    #   [-2.375, 0.0, 0.75, 2.3125, 3.875, 5.4375]
    'fixed_partition_cuts':     None,
}

# Master sample grid for the AMR signal machinery (NOT for collide samples).
# VelocityGroup.set_master_grid populates the per-leaf weights used by
# accumulate_kl, update_shadows, and coarsen_info_loss. The shock's
# collide+flux samples are still built per-cell by generate_regular_samples
# on its own 31^3 clipped grid.
MASTER_GRID = {
    'bounds':              ((-5.5, 7.0), (-6.5, 6.5), (-6.5, 6.5)),
    'spacing':             (0.01, 1.0, 1.0),
    'min_points_per_axis': 3,
}
