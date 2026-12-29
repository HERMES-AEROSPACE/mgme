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
    # Per-axis resolution of each group's sample grid (n_fine^3 midpoint
    # nodes), which is what collide() draws collision partners from. The
    # maxent fit itself uses the continuous (erf) moments over the group box
    # (physics/maxent_batch), so it has no quadrature error at any n_fine;
    # an earlier sample-sum fit left a ~0.6% downstream RH deficit and was
    # unstable under the kinetic BC, and was removed.
    'n_fine': 30,
    # Extent of that sample grid: u_g +/- n_sigma fitted thermal speeds,
    # clipped to the group box (physics.grid.clipped_sample_window). Too short
    # a window cuts the tails along the axes the box does not cut and gives a
    # spurious downstream stress.
    'n_sigma': 4.0,
    # KT central-scheme minmod limiter parameter. theta=1 is most
    # dissipative (TVD), theta=2 is least dissipative (still TVD for the
    # generalized minmod). Lower theta -> smoother, higher -> sharper.
    'theta': 1.0,
    # Interface flux in KT_central2: 'upwind' (each group's reconstructed flux
    # from its upwind side; exact for sign-definite groups, see KT_central2) or
    # 'kt' (Rusanov with one global a_plus = max|vx|), which smears the shock at
    # 151 cells: Ma 2, 14 groups, 10-90% density width +3.9% against DSMC where
    # upwind gives -1.2%. MGME_FLUX overrides.
    'flux': 'upwind',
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
    # A safety cap, not the stopping rule: at 8 no tested shock reaches it, and
    # rate_split_threshold sets the group count (4e4 samples: 13, 18, 27, 35
    # groups at Ma 2, 3, 6, 10). At 3 or 4 the cap itself set the count.
    'max_depth':                8,
    'split_mode':               'binary',
    'split_axes':               [0],
    # Number of uniform root bisections before the main loop. With 2, one group
    # holds both the cold and the hot gas; collisions inside it cancel in its
    # moments, its rate stays under rate_split_threshold and it may never split
    # (Ma 2 stayed at 5 groups, Ma 10 at 9).
    'initial_splits':           3,
    # Fixed partition, no runtime AMR: vx cuts to make at startup (must include
    # vx = 0; initial_splits is skipped). None = runtime AMR as usual.
    # Ma3 with initial_splits 2, max_depth 3 settled on these 7 groups:
    #   [-2.375, 0.0, 0.75, 2.3125, 3.875, 5.4375]
    'fixed_partition_cuts':     None,
}

# Master sample grid for the AMR signal machinery (NOT for collide samples).
# VelocityGroup.set_master_grid populates the per-leaf weights used by
# accumulate_kl, update_shadows, and coarsen_info_loss. The shock's collide
# samples are built per cell by generate_regular_samples on its own
# n_fine^3 clipped grid.
MASTER_GRID = {
    'bounds':              ((-5.5, 7.0), (-6.5, 6.5), (-6.5, 6.5)),
    'spacing':             (0.01, 1.0, 1.0),
    'min_points_per_axis': 3,
}

# drivers/shock_boxes: explicit Monte Carlo shock with AMR in vx and fixed
# (vy, vz) boxes. States, x range, omega and the other AMR knobs come from the
# sections above.
SHOCK_BOXES = {
    'mach':       3.0,
    'num_xj':     301,       # dx 0.1; dx 0.2 costs up to ~0.5% in slope
    'n_coll':     100000,    # per cell and step. 4e5 moves the slope <= 0.1 points (Ma 3, 8)
    't_end':      70.0,      # used: 70 at Ma 2-3, 54 at Ma 4, 44 at Ma 5-10
    'cfl':        0.5,
    'rho_floor':  1e-7,      # groups below this density are not fitted
    # Cuts in vy and vz at Ma 3, scaled with sqrt(T2/T1) to other Mach numbers.
    # Must be symmetric about 0. () = vx-only groups: slope +2-3% against DSMC.
    'transverse_cuts': (-1.5, 1.5),
    # Split thresholds per step at dx = dx_ref; the driver rescales them with dx
    # so that they mean the same per unit time.
    'dx_ref':               0.2,
    'rate_split_threshold': 7e-4,
    'KL_accum_threshold':   0.01,
    'rate_ema_gamma':       0.9,
    'n_dumps':    40,        # each dump is the average over 1/n_dumps of the run
    'threads':    28,
    # vx range and half width in vy, vz. None = VELOCITY_BOXES[mach].
    'velocity_box': None,
}
VELOCITY_BOXES = {           # mach: (vx min, vx max, vy and vz half width)
    2: (-4.0, 5.5, 5.0),     3: (-5.5, 7.0, 6.5),     4: (-6.5, 9.0, 8.0),
    5: (-8.0, 11.0, 9.5),    6: (-9.5, 13.0, 11.0),   7: (-11.0, 14.5, 13.0),
    8: (-12.5, 16.5, 14.5),  9: (-14.0, 18.5, 16.5), 10: (-15.5, 20.5, 18.0),
}
