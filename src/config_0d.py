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
# Boltzmann equation for the Maxwell molecules this config selects (omega=1),
# so the run can be scored against analytic <v^4>(t). See validate_0d.py.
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
    # !! THIS VALUE IS TIED TO n_coll !! dS/n has a Monte-Carlo noise floor
    # that scales ~1/sqrt(n_coll), measured on a 64-group equilibrium
    # Maxwellian after 30 quiet steps (median / max):
    #     n_coll=2e6   4.1e-5 / 4.5e-5
    #     n_coll=2e5   7.4e-5 / 9.4e-5      <- shipped n_coll
    #     n_coll=4e4   1.6e-4 / 3.0e-4
    #     n_coll=1e4   6.7e-4 / 1.0e-3
    # The threshold must sit ABOVE that floor or nothing ever coarsens, and
    # below the structure signal. 2e-4 is ~2x the max noise at n_coll=2e5 while
    # the 176-group BKW signal is ~1e-2 early, i.e. ~50x margin. LOWER n_coll
    # ALSO NEEDS A HIGHER THRESHOLD — at n_coll=1e4 this value would freeze the
    # partition permanently. Re-measure if you change n_coll.
    #
    # KNOWN LIMIT: this does NOT stop the shipped 8-group tree collapsing on
    # BKW, only delays it (t=2.6 -> 3.3). At 8 groups the surrogate captures so
    # little of the structure that its dS/n is ~1e-4 while the TRUE <v^4>
    # deficit is still 5.3% — indistinguishable from the noise floor, so no
    # threshold separates them. That is the self-confirming-veto limitation in
    # AMR.md, and it needs a speculative refinement probe, not tuning.
    'info_loss_coarsen_threshold': 2e-4,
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
