import numpy as np


# Velocity space grid parameters
VELOCITY_SPACE = {
    'num_cx': 241,
    'num_cy': 241,
    'num_cz': 241,
    'cx_range': (-3.0, 3.0),
    'cy_range': (-3.0, 3.0),
    'cz_range': (-3.0, 3.0)
}

# Initial condition for the 0-D driver. Name is resolved through
# physics.initial_conditions.get_initial_condition; INITIAL_CONDITION_PARAMS is
# splatted in as keyword overrides (e.g. {'K': 0.7} for 'bkw', {'u': 1.5} for
# 'bimodal'). Available: 'bkw', 'bimodal', 'maxwellian', 'drifting_maxwellian'.
#
# 'bkw' is the validation default: it is an exact solution of the homogeneous
# Boltzmann equation for the pseudo-Maxwell model this config selects (omega=1,
# alpha=1: Maxwell collision frequency, isotropic scattering), so the run can be
# scored against analytic <v^4>(t). See validate_0d.py.
INITIAL_CONDITION = 'bkw'
INITIAL_CONDITION_PARAMS = {}

# Group parameters
GROUP_PARAMS = {
    'ci_cx': np.array([-5.0, -2.0, -0.5, 1.0, 2.5]),
    'cf_cx': np.array([-2.0, -0.5, 1.0, 2.5, 5.5]),
    'group_bounds_cx': np.array([[0, 31], [30, 46], [45, 61], [60, 76], [75, 106]]),
    'ci_cy': np.array([-5.0, 0]), 
    'cf_cy': np.array([0, 5.5]),
    'group_bounds_cy': np.array([[0, 51], [50, 106]]),
    'ci_cz': np.array([-5.0, 0]), 
    'cf_cz': np.array([0, 5.5]),
    'group_bounds_cz': np.array([[0, 51], [50, 106]])
}

# Master sample grid — shared by every leaf. Each leaf's samples are the
# subset of master-grid points falling inside its bounds, so per-leaf point
# count tracks leaf size automatically.
MASTER_GRID = {
    'bounds':  ((-3.0, 3.0), (-3.0, 3.0), (-3.0, 3.0)),
    'spacing': (0.1, 0.1, 0.1),     # per-axis (dx, dy, dz)
    'min_points_per_axis': 3,       # split-denial gate (per axis, per child)
}

# AMR parameters
AMR = {
    # Initial-refinement gate: keep splitting a leaf while
    # KL(f0 || its Maxent fit) exceeds this.
    #
    # NOTE it, not max_depth, is what stops refinement at the shipped value --
    # on the BKW f0, 0.04 halts after a single octree split (8 groups) and
    # max_depth 2 vs 3 vs 4 make no difference whatsoever. Raising max_depth to
    # buy accuracy does nothing until this comes down too.
    #
    # The cost lands on moments the closure does NOT transport. validate_0d.py
    # scores <v^4> against the exact BKW solution (n_coll=2e5, 30 steps):
    #
    #   KL       groups   <v^4> at t=0   deficit decay rate (exact 1/3)
    #   0.04     8            +9.50%     0.702  (+111%)
    #   0.01     176          +0.34%     0.352  (+5.5%)
    #   0.002    680          +0.34%     0.352  (+5.5%)
    #   0.0005   4096         -0.41%     0.336  (+0.9%)
    #
    # ~1.7 points of that rate error is forward Euler at dt=0.1, not the
    # closure. At 176 groups the +5.5% is ~1.7 Euler + ~3.8 closure.
    #
    # !! THE 4096 ROW IS UNDER-RESOLVED AT THE SHIPPED MASTER_GRID SPACING !!
    # A depth-4 leaf is 0.375 wide, so spacing 0.1 gives round(0.375/0.1) = 4
    # sample nodes per axis -- below the n>=8 accuracy floor, and the sign of
    # lam[4] needs ~16. Re-running the same 4096-leaf partition at finer
    # spacing (30 steps, n_coll=2e5):
    #
    #   spacing  nodes/axis   <v^4>(0)   rate     drift m2   fit failures
    #   0.1      4            -0.41%     +0.91%   7.1e-4     400
    #   0.05     8            -0.39%     +1.43%   3.4e-4      69
    #   0.025    15           -0.45%     +1.67%   1.5e-4      50
    #
    # <v^4> is robust, but the RATE converges UP to the +1.71% Euler floor:
    # the resolved closure error at 4096 groups is ~0, and the coarse +0.91%
    # was under-resolution partly cancelling Euler, not extra accuracy. The
    # conservation drift is likewise a node-count problem, not the
    # min_points_per_axis wall -- it improves ~5x at 15 nodes/axis.
    #
    # So: going below ~1e-3 here means dropping MASTER_GRID spacing too
    # (0.025 costs ~3x runtime at 4096 leaves, still only ~3.5 min for 30
    # steps). 0.01 is the balanced choice at the shipped spacing; 0.04 is kept
    # as the default only because it is what the published runs used.
    # Change this knob only with a validate_0d.py run to back the choice.
    'KL_threshold': 0.04,
    'KL_accum_threshold': 0.5,
    # Rate-based coarsen criterion: relative dmu/dt smoothed by EMA across
    # steps. At equilibrium the rate signal collapses below this floor (set
    # to live above the n_coll-driven noise floor ~ 1/sqrt(n_coll)) and the
    # tree coarsens cleanly. Doubles as a split veto inside accumulate_kl.
    'rate_coarsen_threshold': 0.0001,
    # Splits also need rate_ema above this floor — set well above
    # rate_coarsen_threshold to create a hysteresis band that suppresses
    # post-equilibrium splits driven solely by kl_accum's monotonic creep.
    # Without this, leaves keep splitting even after f is essentially
    # Maxwellian, which produces a visible dip in the rendered Maxent
    # entropy because every new leaf tightens the surrogate's max-entropy
    # ceiling.
    'rate_split_threshold': 0.005,
    'rate_ema_gamma': 0.9,
    # Structure-based veto on coarsening, in NATS PER PARTICLE. Merging 8
    # children into the parent destroys KL(f_children || f_parent) worth of
    # information; if that exceeds this per-particle budget, refuse — the
    # children captured non-Maxwellian structure (e.g. the BKW polynomial
    # factor) the parent's bigger box cannot represent.
    #
    # UNIT CHANGED 2026-07-30. The old `entropy_coarsen_threshold` compared the
    # ABSOLUTE KL in nats, which scales with the group's mass, so the veto
    # could never fire for a small group however much structure it held, and a
    # 176-group BKW tree eroded to 57. Reading the retired key now raises — the
    # two values are not interchangeable. See amr.group.coarsen_info_loss.
    #
    # NO LONGER TIED TO n_coll (changed 2026-08-10). This is now the STRUCTURAL
    # budget only: how much genuine information per particle a merge may
    # destroy. The estimator's own bias and MC-noise floor are added on top,
    # per family, by VelocityGroup.coarsen_veto_threshold — see
    # coarsen_noise_margin below and amr.group.coarsen_error_floor.
    #
    # It used to have to straddle both, which does not work: the noise floor
    # scales as 1/(mass * n_coll), so one constant cannot sit above it for a
    # 2.4e-4-mass leaf and below the structure signal for a 1.6e-2-mass one.
    # At 4096 groups the floor was 4.5e-3 — 22x this value — and 85% of
    # candidate merges were vetoed on measurement error alone.
    #
    # KNOWN LIMIT: this does NOT stop the shipped 8-group tree collapsing on
    # BKW, only delays it (t=2.6 -> 3.3). At 8 groups the surrogate captures so
    # little of the structure that its dS/n is ~1e-4 while the TRUE <v^4>
    # deficit is still 5.3% — indistinguishable from the noise floor, so no
    # threshold separates them. That is the self-confirming-veto limitation in
    # AMR.md, and it needs a speculative refinement probe, not tuning.
    'info_loss_coarsen_threshold': 2e-4,
    # Add the estimator's own bias + MC-noise floor to the veto threshold, per
    # family (VelocityGroup.coarsen_veto_threshold). OFF: the criterion this
    # replaces was over-strict, but its strictness turns out to be load-bearing.
    #
    # !! TRIED AND MEASURED 2026-08-10 — READ BEFORE TURNING THIS ON !!
    # 60 steps of BKW at n_coll=2e5, versus the same tree with coarsening off
    # ('ctrl') and with the constant threshold ('old'). <v^4> is the honest
    # metric: the closure does not transport it, so it is a real prediction.
    # Leaf count is NOT — BKW relaxes to equilibrium, so the correct partition
    # coarsens on its own and a smaller tree proves nothing on its own.
    #
    #  tree   mode  leaves end  frozen  <v^4> err end
    #  4096   ctrl     4096       597       +0.31%
    #  4096   old      2528       240       +0.20%     <- the documented stall
    #  4096   new        15         0       +1.49%
    #   512   ctrl       512       105       +1.13%
    #   512   old        428        41       +1.17%
    #   512   new          1         0       +2.16%
    #   176   ctrl/old/new: 176 leaves in all three, +0.24% — no change at all
    #
    # It PASSES what it was designed for: the ~2500-leaf stall is gone, the
    # frozen-leaf tail goes 597 -> 0, the entropy floor beats the 1e-3 target.
    # And it does NOT over-coarsen by this codebase's own refinement standard —
    # refining the EXACT BKW solution at each time asks for 176/120/8/1 groups
    # at t=0/1/2/3 (KL 0.01), so both 'new' and (far more so) 'old' stay finer
    # than the physics deserves throughout.
    #
    # WHAT IS WRONG is the accuracy at equal time: <v^4> costs 3-5x versus the
    # coarsening-off control, and already at t=1 where BKW is still strongly
    # non-Maxwellian. That is the KL family of criteria being too permissive for
    # untransported moments — the same effect as KL_threshold=0.04 stopping at 8
    # groups with <v^4> 9.5% off (see that knob above) — not a defect this floor
    # introduced. It just gets the tree to the KL criterion's own target faster
    # than the stall was allowing.
    #
    # So the blocker is UNITS: info_loss_coarsen_threshold is a KL budget in
    # nats/particle with no established mapping to moment error. Calibrate it
    # against <v^4>-vs-control before turning this on. Secondary but real:
    # merging is a ratchet — 0.0% of leaves clear rate_split_threshold (max
    # rate_ema 2.1e-4 vs 5e-3; max kl_accum 5.8e-3 vs KL_accum_threshold 0.5),
    # so nothing re-refines if a merge was wrong (AMR_CRITERION_DESIGN.md open
    # questions 1 and 3).
    'coarsen_noise_aware': False,
    # Safety factor on the MC-noise part of the coarsen floor (the bias part is
    # deterministic and takes no margin). The floor models the TYPICAL noise;
    # k=3 asks a family to beat it by 3x before its loss counts as structure.
    # Only read when coarsen_noise_aware is on.
    'coarsen_noise_margin': 3.0,
    # Which quantity the merge veto compares. See VelocityGroup.coarsen_allowed.
    #   'moment' (default) — the <v^4> error the merge would introduce, vs the
    #              tolerance below. Converts through y = c*phi*sqrt(dS/n), phi
    #              the family's mass fraction.
    #   'kl'     — information loss in nats/particle vs the budget above. The
    #              pre-2026-08-10 criterion; keep for reproducing old runs.
    #
    # DEFAULT CHANGED TO 'moment' 2026-08-10. Nats cannot be made to work at
    # any threshold: the entropy deficit of a relaxing distribution decays
    # ~2.1x faster than the <v^4> deficit (0.705 vs 0.333, exact BKW), because
    # KL is quadratic in the deviation from Maxwellian where a moment deficit
    # is linear, so a KL budget always retires structure ahead of the moments
    # it stands in for and the gap WIDENS as the run relaxes.
    #
    # 4096-group BKW, 60 steps, n_coll=2e5 (leaves / frozen / |m4err| end):
    #   coarsening off      4096 / 595 / 0.291%
    #   'kl', 2e-4          2689 / 284 / 0.182%
    #   'moment', 1e-5      1807 /  65 / 0.101%    <- shipped
    # i.e. 2.3x fewer groups AND ~3x better <v^4> than not coarsening at all,
    # because it retires the frozen leaves whose mass was held out of the
    # dynamics. Bimodal, scored on the deviator's exact exp(-t/2) decay: 288
    # leaves reproduce the rate as well as the full 512 do (0.5207 vs 0.5177,
    # exact 0.5).
    #
    # IT IS NOT FREE, and the 4096 row is the favourable case: that tree is
    # over-refined for n_coll=2e5, so retiring its 595 frozen leaves wins more
    # than the merges cost. On an ALREADY well-matched tree the trade goes the
    # other way — 512-leaf BKW to 288 leaves moves the late-time deficit floor
    # from 2.1e-4 to 9.2e-4 in <v^4> and 6.7e-4 to 4.3e-3 in <v^6> (exact:
    # 5.7e-4 and 1.7e-3). <v^6> pays disproportionately because c is fit to
    # <v^4>; see coarsen_moment_coeff. Lower the tolerance if a run is scored
    # on moments above the fourth.
    'coarsen_criterion': 'moment',
    # Per-merge <v^4> tolerance, RELATIVE. Only read for 'moment'. This is a
    # per-family budget and a run makes many merges, so the run-level error is
    # larger — treat it as a knob to calibrate against a validate_0d run, not
    # as a promise about the total. 1e-4 also works (4x group reduction at
    # coarsening-off accuracy); 1e-3 does NOT (4x the error for 15% fewer
    # leaves — that is the handful of large-phi merges doing the damage).
    'coarsen_m4_tolerance': 1e-5,
    # c in y = c*phi*sqrt(dS/n). 0.23 is the high-signal (top mass decile)
    # value, deliberately above the whole-population median 0.083: over-stating
    # the cost errs toward refusing the merge. Fit to <v^4>; does NOT transfer
    # to <v^6> (free exponent 0.92 there, not 0.5).
    'coarsen_moment_coeff': 0.23,
    'min_lifetime': 1,      # minimum steps before coarsening allowed
    'max_depth': 4,
    # 'octree' (default): each split halves all 3 axes simultaneously, 1->8 children.
    # 'binary': halve one axis per split, cycled by depth via split_axes (legacy mode).
    'split_mode': 'octree',
    'split_axes': [0],  # binary mode only — axes cycled by depth
}

# Collision parameters
COLLISION_PARAMS = {
    'n_coll': 200000,
    'n_t': 100,
    'omega': 1.0,
    'alpha': 1.0,
    'dt': 0.1,
    # RNG seed for collide()'s pair sampling and scattering angles. An int
    # makes the run bit-reproducible; None draws from numba's default
    # (nondeterministic) state — use None when generating an ensemble to
    # average MC noise, since every seeded run is otherwise identical.
    # Seeding must go through physics.collide.seed_collide: numba keeps its
    # own random state and np.random.seed() from Python does not reach it.
    'seed': 0,
}

CONSTANTS = {
    'm': 6.633521421485196e-26,
    'k': 1.380649e-23,
    'R': 208.12055672374083,
    'gamma': 1.6666666666666667,
    'd': 3.974e-10
}
