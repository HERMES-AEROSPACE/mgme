import numpy as np
from numba import njit
from scipy.stats import qmc
from scipy import special
from matplotlib import pyplot as plt
from ..config_0d import AMR
from ..physics.grid import calculate_velocity_grid
from ..physics.maxent import solve_group_newton
from ..physics.collide import collide
import math


def _split_samples(node, dim):
    """
    Return (left_mask, right_mask, mid) for the requested axis.
    Shared by update_shadows, accumulate_kl, split.
    """
    samples   = [node.x_s, node.y_s, node.z_s]
    all_bounds = [node.xbounds, node.ybounds, node.zbounds]
    mid        = (all_bounds[dim][0] + all_bounds[dim][1]) / 2.0
    left_mask  = samples[dim] < mid
    return left_mask, ~left_mask, mid

def _child_bounds(node, side, mid, dim):
    """
    Return [xbounds, ybounds, zbounds] for child `side` (0=left, 1=right)
    when splitting along `dim`. Only the split dimension is halved.
    """
    all_bounds = [list(node.xbounds), list(node.ybounds), list(node.zbounds)]
    if side == 0:
        all_bounds[dim][1] = mid      # [lo, mid]
    else:
        all_bounds[dim][0] = mid      # [mid, hi]
    return all_bounds                  # [xb, yb, zb] — compatible with VelocityGroup(bounds=...)

def _split_octants(node):
    """
    Octree split helper: return 8 (sample_mask, child_bounds) tuples.

    Canonical octant index k = ix*4 + iy*2 + iz with ix,iy,iz in {0,1};
    0 = lower half on that axis, 1 = upper half. Sample boundary
    convention matches binary _split_samples: a sample exactly at a
    midpoint goes to the upper octant on that axis.
    """
    mx = 0.5 * (node.xbounds[0] + node.xbounds[1])
    my = 0.5 * (node.ybounds[0] + node.ybounds[1])
    mz = 0.5 * (node.zbounds[0] + node.zbounds[1])
    out = []
    for ix in (0, 1):
        mask_x = (node.x_s < mx) if ix == 0 else (node.x_s >= mx)
        xb = [node.xbounds[0], mx] if ix == 0 else [mx, node.xbounds[1]]
        for iy in (0, 1):
            mask_y = (node.y_s < my) if iy == 0 else (node.y_s >= my)
            yb = [node.ybounds[0], my] if iy == 0 else [my, node.ybounds[1]]
            for iz in (0, 1):
                mask_z = (node.z_s < mz) if iz == 0 else (node.z_s >= mz)
                zb = [node.zbounds[0], mz] if iz == 0 else [mz, node.zbounds[1]]
                out.append((mask_x & mask_y & mask_z, [xb, yb, zb]))
    return out

def amr_info_loss_threshold(amr_cfg):
    """Read the per-particle coarsen veto threshold out of an AMR config.

    Fails loudly on the retired key. `entropy_coarsen_threshold` held an
    ABSOLUTE entropy increase in nats; `info_loss_coarsen_threshold` holds a
    PER-PARTICLE one, and the two differ by the group's mass. Silently
    accepting the old key would reinterpret an existing number under a new unit
    -- for a group holding 1e-3 of the mass that is a factor-1000 change in
    strictness, in the direction of never coarsening. Better to stop.
    """
    if 'entropy_coarsen_threshold' in amr_cfg:
        raise KeyError(
            "AMR['entropy_coarsen_threshold'] has been replaced by "
            "AMR['info_loss_coarsen_threshold'], which is PER PARTICLE "
            "(nats/particle) rather than an absolute entropy increase. The "
            "values are not interchangeable — see AMR.md and "
            "VelocityGroup.coarsen_info_loss.")
    return amr_cfg.get('info_loss_coarsen_threshold', np.inf)


# --- Calibration of the coarsen criterion's OWN error floor -----------------
#
# `coarsen_info_loss` does not return KL_true. It returns
#
#     measured dS/n  =  KL_true  +  bias(h)  +  noise(m, n_coll)
#
# and at production settings BOTH error terms exceed a 2e-4 structural budget,
# which is why a constant threshold vetoed 85% of candidate merges at 4096
# groups and the tree stalled. The two constants below model those terms so the
# veto compares the signal against the floor the estimator actually has, rather
# than against a fixed number. They are properties of the ESTIMATOR — sample
# resolution and the collision sampler — not of the physics, so they do not
# change with the initial condition. See AMR_CRITERION_DESIGN.md for the
# measurements and for the four bias fixes that were tried and failed.
#
# BIAS. Measured on an exactly-mergeable family (8 octree children carrying the
# exact truncated-Maxwellian moments of one Maxwellian, so KL_true = 0
# identically and no MC noise exists), by child sample nodes per axis:
#
#       n:      4         8        15        30        60
#    dS/n:  9.24e-3   4.98e-4   3.33e-5   1.95e-6   1.22e-7
#
# Successive log-log slopes are -4.21, -4.30, -4.09, -4.00, i.e. h^4 — the fits
# recover lam to O(h^2) and KL is quadratic in (delta lam). B = 2.0 pins the
# n = 8 production point exactly (2.0/8^4 = 4.9e-4); it runs ~15% low at n = 4
# and ~20% high at n >= 15, which is well inside the margin this floor needs.
COARSEN_BIAS_COEFF = 2.0
#
# NOISE. Each child's moments carry independent MC error from collide's pair
# sampling, which reads as information the parent cannot represent. The ABSOLUTE
# KL noise of a family is ~ C * n_children / n_coll, independent of mass, so per
# particle it scales as 1/(merged_n * n_coll). Three independent measurements:
#
#   source                       groups   mass/leaf   n_coll   dS/n
#   AMR.md noise-floor study        64      1.6e-2      2e5    7.4e-5
#   4096-group census, no empties  4096     2.4e-4      2e5    4.95e-3
#   4096-group census, no empties  4096     2.4e-4      8e5    1.91e-3
#
# Row 1 gives C = 0.237, row 2 (after subtracting the 5e-4 bias) C = 0.217 —
# 6% apart from datasets taken independently. 0.22 splits them.
COARSEN_NOISE_COEFF = 0.22


def _nodes_per_axis(node):
    """Sample nodes along the WORST-resolved axis of a leaf.

    The bias term is set by the coarsest direction, so this takes the min
    rather than a mean — on the isotropic 0-D master grid all three agree
    anyway, but the 1-D shock grid is anisotropic (spacing 0.01, 1.0, 1.0).
    Mirrors _axis_grid_for_leaf's count exactly.
    """
    counts = []
    for dx, (lo, hi) in ((VelocityGroup._dx_master, node.xbounds),
                         (VelocityGroup._dy_master, node.ybounds),
                         (VelocityGroup._dz_master, node.zbounds)):
        counts.append(max(int(round((hi - lo) / dx)), 1))
    return min(counts)


def coarsen_error_floor(merged_n, n_children, nodes_per_axis, n_coll,
                        margin=3.0):
    """The estimator's own bias + noise floor, in nats per particle.

    A family whose measured loss sits below this is indistinguishable from an
    exactly-mergeable one: nothing in the measurement is signal. `margin`
    multiplies the NOISE term only — noise is a random variate and the veto
    should sit some standard deviations above its typical size, whereas the
    bias is a deterministic offset that is already where it is.
    """
    floor = COARSEN_BIAS_COEFF / float(nodes_per_axis) ** 4
    if merged_n > 0.0 and n_coll > 0:
        floor += margin * COARSEN_NOISE_COEFF * n_children / (merged_n * n_coll)
    return floor


def _axis_grid_for_leaf(dx, lo, hi):
    """
    Per-leaf 1-D sample grid: strictly-interior MIDPOINT quadrature nodes
    spanning (lo, hi) at master-grid density dx. n = round((hi-lo)/dx) cells
    (>=1), nodes at the cell centres lo + h*(k+0.5), h = (hi-lo)/n.

    Midpoints, NOT endpoint-inclusive nodes: the maxent weights are summed
    equal-weight, so nodes carrying full weight AT the leaf walls make it a
    rectangle rule (O(1/n)). A truncated Maxwellian does not vanish at an
    interior split wall, so that rule biases the second moment -> spurious
    tau_xx (a normal-stress anisotropy) whenever a leaf is split along an
    axis. Midpoints make it a midpoint rule (O(1/n^2)); at production dx the
    tau_xx bias drops ~30x. See project_0d_tauxx_quadrature and the twin fix
    in physics.grid.midpoints / shock_helper.

    Strictly interior (k in [0, n-1] never reaches lo or hi) also means no
    node can land on a shared sibling wall, so collide.find_group's
    closed-closed first-match never mis-routes a wall sample, and adjacent
    siblings' grids are disjoint for free -- the old lo+eps/hi-eps boundary
    points existed only to buy those two properties, and midpoints give them
    without the quadrature cost.
    """
    n = max(int(round((hi - lo) / dx)), 1)
    h = (hi - lo) / n
    return lo + h * (np.arange(n) + 0.5)


class VelocityGroup:
    # Master sample grid — shared across all leaves. Set once via
    # set_master_grid(MASTER_GRID) before any VelocityGroup is created.
    # Per-leaf grids are strictly-interior midpoint nodes at these spacings
    # (see _axis_grid_for_leaf). Only the spacings are stored; _dx_master
    # None also backs the "master grid configured?" guard.
    _dx_master = None
    _dy_master = None
    _dz_master = None
    min_points_per_axis = None

    # AMR config knobs read at runtime by update_rate / accumulate_kl /
    # can_coarsen. Defaults to config_0d.AMR; the shock driver overrides
    # via set_amr_config(config_1d.AMR) at startup.
    _amr_cfg = AMR

    @classmethod
    def set_amr_config(cls, amr_dict):
        cls._amr_cfg = amr_dict

    @classmethod
    def set_master_grid(cls, master_grid_cfg):
        # Per-leaf grids are strictly-interior midpoint nodes generated on
        # demand from these spacings (see _axis_grid_for_leaf), so only the
        # spacings are stored -- no global node array is materialized.
        (dx, dy, dz) = master_grid_cfg['spacing']
        cls._dx_master, cls._dy_master, cls._dz_master = dx, dy, dz
        cls.min_points_per_axis = master_grid_cfg['min_points_per_axis']

    def __init__(self, bounds, depth=0, max_depth=1, created_at=0,
                 split_axes=None, split_mode=None):
        """
        bounds: (cx_lo, cx_hi) index bounds into the full grid
        split_axes: binary mode only — axes cycled by depth
                    (split_axes[depth % len(split_axes)]).
                    initial_refine may override self.split_dim per leaf
                    after a per-axis f0 evaluation.
        split_mode: 'octree' (1->8 children, isotropic) or 'binary'
                    (1->2 along self.split_dim). Defaults to AMR config.
        """
        self.is_empty = False
        self.n_threshold = 1e-6  # below this, treat as empty

        self.xbounds      = bounds[0]        # (lo, hi) value bounds
        self.ybounds      = bounds[1]        # (lo, hi) value bounds
        self.zbounds      = bounds[2]        # (lo, hi) value bounds

        self.depth       = depth
        self.max_depth   = max_depth
        self.created_at  = created_at

        self.children    = []            # empty = leaf node
        self.parent      = None

        self.split_mode = (split_mode if split_mode is not None
                           else AMR.get('split_mode', 'binary'))

        # Cycled split-axis list (inherited by children); split_dim is the
        # default axis for this leaf in BINARY mode. In octree mode both
        # are unused — the split halves all three axes at once.
        self.split_axes = list(split_axes) if split_axes is not None else [0]
        if self.split_mode == 'octree':
            self.split_dim = None
            n_shadows = 8
        else:
            self.split_dim = self.split_axes[self.depth % len(self.split_axes)]
            n_shadows = 2

        # State
        self.w           = None          # current fitted max entropy weights
        self.lam         = np.zeros(5)   # lagrange multipliers
        self.mu          = None          # moments
        self.x_s = None
        self.y_s = None
        self.z_s = None

        # Shadow children — trial split. Binary: 2 halves along split_dim.
        # Octree: 8 octants in canonical _split_octants order.
        self.shadow_mu      = [None] * n_shadows
        self.shadow_bounds  = [None] * n_shadows

        # KL accumulator (drift signal — see accumulate_kl).
        self.kl_accum = 0.0

        # EMA of relative ||coll * dt|| / ||mu||. Initialized to inf so a
        # newly-created leaf never trips the coarsen criterion or the split
        # veto until it has actually been measured by collide() at least
        # once (the EMA replaces inf on first update_rate call).
        self.rate_ema = np.inf

    def is_leaf(self):
        return len(self.children) == 0

    def has_split_density(self, dim):
        """
        True iff both halves of a split along `dim` would each get at least
        min_points_per_axis midpoint sample nodes along that axis.

        Counts nodes exactly as _axis_grid_for_leaf would generate them for
        each child (n = round(child_width / dx)), so the gate matches the
        fit grid. A child with too few nodes gives a degenerate Maxent fit
        (points carrying more moments than they can resolve) and makes
        leaf_entropy underestimate the true Maxent entropy.
        """
        if VelocityGroup.min_points_per_axis is None:
            return True  # gate disabled when master grid not configured
        dx = (VelocityGroup._dx_master,
              VelocityGroup._dy_master,
              VelocityGroup._dz_master)[dim]
        lo, hi = (self.xbounds, self.ybounds, self.zbounds)[dim]
        mid = (lo + hi) / 2.0
        n_left  = max(int(round((mid - lo) / dx)), 1)
        n_right = max(int(round((hi - mid) / dx)), 1)
        return (n_left  >= VelocityGroup.min_points_per_axis and
                n_right >= VelocityGroup.min_points_per_axis)

    def split_block_reason(self, dim=None):
        """
        None if the leaf can split, else a short reason.
        Binary: pass `dim`. Octree: omit `dim` — gates on all three axes.
        """
        if self.depth >= self.max_depth:
            return 'max_depth'
        if self.split_mode == 'octree':
            for d in (0, 1, 2):
                if not self.has_split_density(d):
                    return f'insufficient_density_axis{d}'
            return None
        if not self.has_split_density(dim):
            return 'insufficient_density'
        return None

    def can_split(self, dim=None):
        return self.split_block_reason(dim) is None

    def can_coarsen(self, current_t, min_lifetime=None):
        """
        Node must have existed for min_lifetime steps before coarsening.
        """
        if min_lifetime is None:
            min_lifetime = VelocityGroup._amr_cfg['min_lifetime']
        return (current_t - self.created_at) > min_lifetime

    def update_rate(self, coll_vec, dt, mu_total_norm):
        """
        Update the EMA of the leaf's rate of change, expressed as the
        fraction of total system mass moving in this leaf per step:
        r = ||coll * dt|| / ||mu_total||.

        Normalizing by the GLOBAL total instead of the per-leaf ||mu||
        keeps the noise floor uniform across leaves of any size — small
        tail leaves don't get their rate signal blown up by a tiny
        denominator, so the coarsen criterion and split veto behave the
        same way for them as for big leaves.
        """
        if mu_total_norm < 1e-12:
            return
        r = np.linalg.norm(coll_vec * dt) / mu_total_norm
        if not np.isfinite(self.rate_ema):
            self.rate_ema = r          # first measurement: seed the EMA
        else:
            g = VelocityGroup._amr_cfg['rate_ema_gamma']
            self.rate_ema = g * self.rate_ema + (1.0 - g) * r

    def get_sibling(self):
        """
        Return the sibling node — the other child of our parent.
        Returns None if we are root or parent has unexpected children.
        """
        if self.parent is None:
            return None
        siblings = [c for c in self.parent.children if c is not self]
        if len(siblings) == 1:
            return siblings[0]
        return None

    def get_leaves(self):
        if self.is_leaf():
            return [self]
        leaves = []
        for child in self.children:
            leaves.extend(child.get_leaves())
        return leaves

    def update_shadows(self):
        """
        Update shadow_mu / shadow_bounds for a hypothetical split.
        Binary: 2 halves along self.split_dim.
        Octree: 8 octants in canonical _split_octants order.
        Called at split time, after merge, after reactivate, and from
        initial_refine after the trigger fires.
        """
        if self.split_mode == 'octree':
            partition = _split_octants(self)
        else:
            d = self.split_dim
            left_mask, right_mask, mid = _split_samples(self, d)
            partition = [
                (left_mask,  _child_bounds(self, 0, mid, d)),
                (right_mask, _child_bounds(self, 1, mid, d)),
            ]

        for k, (mask, cb) in enumerate(partition):
            self.shadow_bounds[k] = cb

            if not np.any(mask):
                self.shadow_mu[k] = np.zeros(5)
                continue

            n = np.sum(self.w[mask])
            if n < self.n_threshold:
                self.shadow_mu[k] = np.zeros(5)
                continue

            ux = np.sum(self.w[mask] * self.x_s[mask])
            uy = np.sum(self.w[mask] * self.y_s[mask])
            uz = np.sum(self.w[mask] * self.z_s[mask])
            r2 = (self.x_s[mask]**2 + self.y_s[mask]**2
                + self.z_s[mask]**2)
            e  = np.sum(self.w[mask] * r2)
            self.shadow_mu[k] = np.array([n, ux, uy, uz, e])

    def split(self, current_t=0):
        """
        Promote shadow children to real children. Binary: 2 children along
        self.split_dim. Octree: 8 children, one per octant. update_shadows()
        must have been called first (it is, as part of the normal lifecycle:
        split / merge / reactivate all call update_shadows, and
        initial_refine calls it after the trigger fires).
        """
        if self.split_mode == 'octree':
            partition = _split_octants(self)
        else:
            d = self.split_dim
            left_mask, right_mask, mid = _split_samples(self, d)
            partition = [
                (left_mask,  self.shadow_bounds[0]),
                (right_mask, self.shadow_bounds[1]),
            ]

        for mask, cb in partition:
            child = VelocityGroup(
                bounds      = cb,
                depth       = self.depth + 1,
                max_depth   = self.max_depth,
                created_at  = current_t,
                split_axes  = self.split_axes,
                split_mode  = self.split_mode,
            )
            child.parent = self

            if not np.any(mask):
                child.mu = np.zeros(5)
                child.is_empty = True
                self.children.append(child)
                continue

            n  = np.sum(self.w[mask])
            ux = np.sum(self.w[mask] * self.x_s[mask])
            uy = np.sum(self.w[mask] * self.y_s[mask])
            uz = np.sum(self.w[mask] * self.z_s[mask])
            r2 = (self.x_s[mask]**2 + self.y_s[mask]**2
                  + self.z_s[mask]**2)
            e  = np.sum(self.w[mask] * r2)
            child.mu = np.array([n, ux, uy, uz, e])

            if child.mu[0] < child.n_threshold:
                child.is_empty = True
            else:
                result = fit_maxent_weights(
                    child.mu, child.xbounds, child.ybounds, child.zbounds, child.lam)
                if result is None:
                    child.is_empty = True
                else:
                    child.w, child.lam, child.x_s, child.y_s, child.z_s = result
                    child.update_shadows()

            self.children.append(child)

    def split_at(self, value, dim=0, current_t=0):
        """Binary split at an EXPLICIT coordinate `value` along `dim`, instead
        of the midpoint used by split(). Used to force a permanent group
        boundary at a fixed velocity (e.g. vx=0) so no group straddles it and
        the kinetic-upwinding BC can classify every group as purely incoming or
        outgoing. Mirrors split()'s binary child construction but takes child
        bounds from `_child_bounds(self, side, value, dim)` rather than
        shadow_bounds (which are pinned at the midpoint). Returns True if the
        split was performed, False if `value` is not strictly interior to this
        leaf along `dim` (nothing to do). Children are fit from the leaf's
        current samples; the driver re-seeds them from cell-summed moments
        afterwards, so a rough sample split here is fine."""
        lo, hi = [self.xbounds, self.ybounds, self.zbounds][dim]
        if not (lo < value < hi):
            return False
        samples = [self.x_s, self.y_s, self.z_s]
        left_mask = samples[dim] < value
        partition = [
            (left_mask,  _child_bounds(self, 0, value, dim)),
            (~left_mask, _child_bounds(self, 1, value, dim)),
        ]
        for mask, cb in partition:
            child = VelocityGroup(
                bounds      = cb,
                depth       = self.depth + 1,
                max_depth   = self.max_depth,
                created_at  = current_t,
                split_axes  = self.split_axes,
                split_mode  = self.split_mode,
            )
            child.parent = self
            if not np.any(mask):
                child.mu = np.zeros(5)
                child.is_empty = True
                self.children.append(child)
                continue
            n  = np.sum(self.w[mask])
            ux = np.sum(self.w[mask] * self.x_s[mask])
            uy = np.sum(self.w[mask] * self.y_s[mask])
            uz = np.sum(self.w[mask] * self.z_s[mask])
            r2 = (self.x_s[mask]**2 + self.y_s[mask]**2
                  + self.z_s[mask]**2)
            e  = np.sum(self.w[mask] * r2)
            child.mu = np.array([n, ux, uy, uz, e])
            if child.mu[0] < child.n_threshold:
                child.is_empty = True
            else:
                result = fit_maxent_weights(
                    child.mu, child.xbounds, child.ybounds, child.zbounds, child.lam)
                if result is None:
                    child.is_empty = True
                else:
                    child.w, child.lam, child.x_s, child.y_s, child.z_s = result
                    child.update_shadows()
            self.children.append(child)
        return True

    def accumulate_kl(self):
        """
        Drift signal: KL between (refit on current samples to STALE
        shadow_mu set at split/merge time) and (current Maxent fit).
        Grows as leaf moments evolve away from the configuration captured
        at the last update_shadows() call. When kl_accum > threshold the
        driver triggers a split.

        Binary: 2 sub-fits to shadow_mu[0..1] (halves along split_dim).
        Octree: 8 sub-fits to shadow_mu[0..7] (octants). Both signals are
        structural-drift-agnostic — they measure total mismatch with the
        shadow configuration, not which axis is most mismatched.
        """
        if self.split_mode == 'octree':
            if not self.can_split():
                return
        else:
            if not self.can_split(self.split_dim):
                return

        # Rate-based split veto: at equilibrium, KL noise would otherwise
        # eventually cross the accum threshold and force a needless split.
        if self.rate_ema < VelocityGroup._amr_cfg['rate_coarsen_threshold']:
            return

        if self.split_mode == 'octree':
            partition = [(mask, None) for (mask, _) in _split_octants(self)]
        else:
            left_mask, right_mask, _ = _split_samples(self, self.split_dim)
            partition = [(left_mask, None), (right_mask, None)]

        p = np.zeros_like(self.w)
        for k, (mask, _) in enumerate(partition):
            if not np.any(mask):
                continue
            if self.shadow_mu[k] is None or self.shadow_mu[k][0] < self.n_threshold:
                continue
            w, _, success, _ = solve_group_newton(
                self.x_s[mask], self.y_s[mask], self.z_s[mask],
                self.shadow_mu[k], self.lam.copy())
            if success:
                p[mask] = w

        nz = p > 0
        if not np.any(nz):
            return
        p_nz = p[nz] / p[nz].sum()
        q_nz = self.w[nz] / self.w[nz].sum()
        kl = float(np.sum(p_nz * np.log(p_nz / q_nz)))

        self.kl_accum += kl

    def coarsen_veto_threshold(self, n_coll, amr_cfg=None):
        """
        Veto threshold for merging THIS node's children, in nats per particle.

            thr = thr_struct + bias(h) + k * noise(merged_n, n_coll)

        `thr_struct` (config `info_loss_coarsen_threshold`) is the genuine
        information budget: how much structure the run is willing to destroy
        per particle. It is now a PHYSICAL knob — independent of n_coll and of
        group count — because the two n_coll-dependent terms it used to have to
        straddle are modelled explicitly by coarsen_error_floor.

        WHY THIS IS NOT A CONSTANT. The measured loss is per particle, but its
        MC noise floor scales as 1/(mass * n_coll). A constant threshold is
        therefore incoherent: it vetoes SMALL leaves hardest, which are exactly
        the ones that should merge. At 4096 groups / n_coll 2e5 the noise floor
        alone is 4.5e-3, 22x the shipped 2e-4, so 85% of candidate families were
        refused a merge on the estimator's own error and the tree stalled at
        ~2600 leaves with a permanent tail of dead corner leaves.

        This is the mirror image of the bug the per-particle normalization fixed
        (see coarsen_info_loss): raw KL scaled WITH mass so small groups never
        vetoed; per-particle KL made their noise scale with 1/mass so they
        always vetoed. The right object is neither — it is KL measured against
        its own noise floor.

        Rejected alternative: EMA the measured loss over steps. The noise
        VARIANCE would average down, but E[KL_noise] > 0 is a positive bias, not
        a zero-mean fluctuation, so averaging moves nothing.

        n_coll is passed in rather than read from config because the criterion
        must track the value the CALLER is actually colliding with — the tests
        run at n_coll well below production, and the threshold has to move with
        them or they measure a different criterion than the driver uses.

        WHY THIS IS OFF BY DEFAULT. It removes the stall it was designed to
        remove, and does not over-coarsen by this codebase's own refinement
        standard — but <v^4>, which the closure does not transport, costs 3-5x
        against a coarsening-off control at equal time (0.31% -> 1.49% on the
        4096-group BKW tree). That is the KL family of criteria being too
        permissive for untransported moments rather than a fault in this floor,
        and it means the structural budget needs calibrating in units of moment
        error before this is safe to enable. See AMR['coarsen_noise_aware'] in
        config_0d for the full measurement table.
        """
        cfg = VelocityGroup._amr_cfg if amr_cfg is None else amr_cfg
        thr_struct = amr_info_loss_threshold(cfg)
        if (not cfg.get('coarsen_noise_aware', False)
                or not np.isfinite(thr_struct) or not self.children):
            return thr_struct

        merged_n = float(sum(c.mu[0] for c in self.children if c.mu is not None))
        nodes = min(_nodes_per_axis(c) for c in self.children)
        return thr_struct + coarsen_error_floor(
            merged_n, len(self.children), nodes, n_coll,
            margin=cfg.get('coarsen_noise_margin', 3.0))

    def coarsen_allowed(self, dS, n_coll, n_total, amr_cfg=None):
        """
        Decide one merge. Returns (allow, score, threshold) — the extra two for
        logging, so a run's decisions can be read back without re-deriving them.

        Selected by AMR['coarsen_criterion']:

        'kl' — compare the measured loss against a budget in nats per
        particle, optionally widened by the estimator's own error floor
        (coarsen_noise_aware). The unit problem: nats have no fixed exchange
        rate with the moment errors that actually matter, and worse, the
        entropy deficit of a relaxing distribution decays at ~2.1x the rate of
        the <v^4> deficit (measured on exact BKW: 0.705 vs 0.333), because KL is
        quadratic in the deviation from Maxwellian where a moment deficit is
        linear. A KL budget therefore retires structure ahead of the moments it
        stands in for, and no constant fixes that — the gap widens as the run
        relaxes.

        'moment' (default since 2026-08-10) — convert the loss into the <v^4>
        error the merge would introduce and compare THAT against a tolerance:

            y_hat = c * phi * sqrt(dS/n),    phi = merged_n / n_total

        Measured over 6256 families on a 512-group BKW relaxation
        (scratchpad/nats_to_moments.py): in the top mass decile, where dS/n
        sits above its own noise floor, corr(log dS/n, log |dm4|/m4) = +0.874
        and c = 0.23 with a 1.3x median-to-p90 spread. c is taken from that
        decile rather than the whole-population median (0.083) deliberately:
        over-predicting the cost errs toward vetoing.

        WHY THIS SHAPE FIXES BOTH FAILURES. The tolerance implied on dS/n is
        (y_tol/(c*phi))^2, which scales as 1/phi^2, while the noise floor scales
        as 1/phi. They cross at phi* = y_tol^2 * n_coll / (8*k*C*c^2) — about
        0.7% of the mass at y_tol=1e-4, n_coll=2e5. Below phi*, merging a family
        whose loss is unmeasurable is SAFE, because its moment cost is bounded
        by its mass however the KL reads: that unstalls the fine end. Above
        phi*, the tolerance binds first and "below the noise floor" must not
        license a merge: that blocks the coarse-end merges which did the damage
        (in the 4096-group run the error jumps +0.39% at 120 leaves to +1.46% at
        36 leaves — the late, high-mass merges, not the early ones).

        The raw dS/n is used, noise and all. It is an over-estimate of the true
        loss, so the predicted cost is an over-estimate too — conservative in
        the direction that matters.

        Calibration caveats: c is fit to <v^4> and does NOT transfer to <v^6>
        (free-fit exponent 0.92, not 0.5), and 46% of families were excluded
        from the fit for having an unfitted child.
        """
        cfg = VelocityGroup._amr_cfg if amr_cfg is None else amr_cfg

        if cfg.get('coarsen_criterion', 'kl') != 'moment':
            thr = self.coarsen_veto_threshold(n_coll, cfg)
            return dS <= thr, dS, thr

        tol = cfg.get('coarsen_m4_tolerance', 0.0)
        if not (n_total > 0) or not np.isfinite(dS) or dS < 0:
            return False, np.inf, tol
        merged_n = float(sum(c.mu[0] for c in self.children if c.mu is not None))
        phi = merged_n / n_total
        y_hat = cfg.get('coarsen_moment_coeff', 0.23) * phi * math.sqrt(dS)
        return y_hat <= tol, y_hat, tol

    def coarsen_info_loss(self):
        """
        Information lost, PER PARTICLE, by merging this node's children into it.

        Continuous-Maxent entropy on a leaf:
            S = -lam . mu + mu[0] * log(V_leaf / N_samples)
        The first term is the Maxent identity for f = exp(lam . phi);
        the second corrects for the fact that our stored lam is the
        DISCRETE dual (where w_i approx f(v_i)*dv), so log(dv) =
        log(V/N) is the missing offset to recover continuous entropy.

        `S_parent - sum(S_child)` is not merely "an entropy increase": it is
        EXACTLY KL(f_children || f_parent). Both reconstructions carry the same
        total moments, so Int f_C ln f_P = lam_P . merged_mu = -S_P, giving
        KL = -S_C + S_P. So this is the information the merge would destroy.

        THIS FORM CARRIES A RESOLUTION-DEPENDENT BIAS (measured 2026-07-31).
        On a family that is EXACTLY mergeable -- 8 children carrying the exact
        truncated-Maxwellian moments of one Maxwellian, so the true KL is 0 --
        it returns, by child nodes/axis: 4 -> 9.2e-3, 8 -> 5.0e-4,
        15 -> 3.3e-5, 30 -> 2.0e-6 nats/particle. At production settings
        (depth 4, spacing 0.05 -> 8 nodes/axis) that 5.0e-4 is 2.5x the 2e-4
        veto threshold, so families get refused a merge on the estimator's own
        error. The bias is in the FITS, not this formula: lam_c is fit to
        discrete sums on the child subgrids and lam_P to discrete sums on the
        parent's coarser grid, so the two recover slightly different lam for
        the same density and KL ~ (delta lam)^2 ~ h^4.

        Three replacements were measured and are WORSE or equivalent -- do not
        re-try them (see AMR_CRITERION_DESIGN.md):
          * continuous (analytic erf) moments instead of the stored sums:
            2.9x WORSE, because sum_c mu_c^cont no longer equals the merged_mu
            lam_P was fit to;
          * evaluating the parent at the children's node density: worse, and
            drives the KL NEGATIVE (-3.1e-4 on a 3.0-wide parent);
          * an explicit common-grid KL, sum p ln(p/q) at the child nodes:
            reproduces this formula to 4 digits, i.e. this IS that estimator.

                WHY PER PARTICLE. That KL is UNNORMALIZED -- it scales with the group's
        mass -- and it used to be compared against an absolute threshold in
        nats. A group holding 1e-3 of the mass therefore produced a ~1e-3-scale
        dS no matter how much structure it held, so the veto could never fire
        for small groups and the tree eroded from the fine end (a 176-group BKW
        run decayed to 57). Dividing by the merged mass gives per-particle nats,
        which is scale-free and comparable across groups. Same bug class as the
        absolute accept_floor in physics.maxent -- see residual_scale there.

        Returns >= 0 by Maxent's partition-monotonicity, or +inf if the parent
        fit fails (an unfittable parent must never be merged into).

        NOTE this measures loss against the CURRENT children's surrogate, so an
        already-too-coarse partition understates it and can license its own
        further coarsening. Known limitation -- see AMR.md.
        """
        if not self.children:
            return 0.0

        merged_mu = sum(c.mu for c in self.children)
        merged_n = float(merged_mu[0])
        if not (merged_n > 0.0):
            # No mass to lose information about; merging is free.
            return 0.0
        result = fit_maxent_weights(
            merged_mu, self.xbounds, self.ybounds, self.zbounds, np.zeros(5))
        if result is None:
            return np.inf
        _, parent_lam, parent_xs, _, _ = result
        V_parent = ((self.xbounds[1] - self.xbounds[0])
                    * (self.ybounds[1] - self.ybounds[0])
                    * (self.zbounds[1] - self.zbounds[0]))
        N_parent = len(parent_xs)
        S_parent = (-float(parent_lam @ merged_mu)
                    + float(merged_mu[0]) * np.log(V_parent / N_parent))

        S_children = 0.0
        for c in self.children:
            if c.mu is None:
                continue
            if c.is_empty or c.lam is None or c.x_s is None:
                # No valid fit, so no claim about this child's SHAPE. Score its
                # mass under the parent's reconstruction instead -- parent lam
                # AND parent dv, which is what makes the terms telescope, so
                # the child contributes exactly zero KL. Asserting "no
                # information here" is the honest reading of an unknown shape.
                #
                # Dropping the child from the sum instead (what this used to
                # do) is NOT neutral: the parent side still counts its mass via
                # merged_mu, so its entropy went missing from S_children only,
                # inflating the loss. Measured on a 4096-leaf BKW tree, that
                # overstated the loss on affected families by 6x (median 9.8e-1
                # vs 1.6e-1 nats/particle) and vetoed merges that should have
                # gone through.
                #
                # NB pairing matters: parent lam with the CHILD's dv would
                # manufacture merged_n*[ln(dv_P) - ln(dv_c)] of loss out of
                # pure geometry (~0.19 nats/particle at depth 4, spacing 0.05).
                S_children += (-float(parent_lam @ c.mu)
                               + float(c.mu[0]) * np.log(V_parent / N_parent))
                continue
            V_c = ((c.xbounds[1] - c.xbounds[0])
                   * (c.ybounds[1] - c.ybounds[0])
                   * (c.zbounds[1] - c.zbounds[0]))
            N_c = len(c.x_s)
            S_children += (-float(c.lam @ c.mu)
                           + float(c.mu[0]) * np.log(V_c / N_c))

        return (S_parent - S_children) / merged_n

    def merge_children(self, current_t=0):
        expected_n = 8 if self.split_mode == 'octree' else 2
        assert len(self.children) == expected_n

        # Conserve moments exactly; refit on parent box.
        merged_mu = sum(c.mu for c in self.children)

        # Warm-start from zeros, NOT self.lam. The parent's old lam was
        # fit to its pre-split moments — possibly hundreds of steps ago,
        # before any of the children's moment evolution. Reusing it here
        # can land Newton far from the new optimum and cause exp() to
        # overflow on the first step. Fresh zeros lets Newton converge
        # cleanly from a neutral point.
        result = fit_maxent_weights(
            merged_mu, self.xbounds, self.ybounds, self.zbounds, np.zeros(5))
        if result is None:
            # Refit failed — abort the merge, leave children in place.
            # They'll attempt to merge again next step. If they're stuck,
            # at least no NaN gets injected into the parent's state.
            return False

        self.mu = merged_mu
        self.w, self.lam, self.x_s, self.y_s, self.z_s = result
        self.update_shadows()

        self.children         = []
        self.kl_accum         = 0.0
        self.created_at       = current_t
        self.rate_ema         = np.inf       # reseed; new state, new measurement
        return True

    def reactivate(self, current_t=0):
        """
        Called when mu[0] rises above threshold after a moment update.
        Fits weights from scratch and resets shadow reference.
        """
        result = fit_maxent_weights(self.mu, self.xbounds, self.ybounds, self.zbounds, self.lam)
        if result is None:
            return  # still can't fit, stay empty
        self.w, self.lam, self.x_s, self.y_s, self.z_s = result
        self.update_shadows()
        self.is_empty = False
        self.created_at = current_t
        self.kl_accum  = 0.0                 # fresh start, don't trigger immediate re-split

def mu_is_realizable(mu, n_threshold):
    """Could ANY truncated Maxwellian match these moments?

    A maxent fit needs positive mass and positive temperature. Below
    n_threshold the leaf is starved; with n <= 0 or T <= 0 the moment vector
    is outside the realizable set entirely, so no fit will EVER succeed and
    the failure is permanent rather than transient.

    That distinction is what callers need on a failed fit. Keeping the
    previous w/lam frozen (the old blanket fallback) is only defensible while
    feasibility can come back. It cannot come back here: in the fixed-partition
    BKW test 735 of 4096 leaves had failed by t=4 and 1016 by t=9, never
    recovering -- 20% with negative mass, 47% with negative temperature, all
    of them far-corner boxes at |v| ~ 3.2 holding ~2.6e-7 of mass each. Their
    frozen weights kept counting mass that mu had already lost, and because
    the frozen mass sits at high |v| it inflated the RECONSTRUCTED energy by
    ~1% by t=18 (sum(mu) itself stays conserved to 1e-15). That is what made
    the BKW entropy curve climb past its own equilibrium after t~7.5.
    """
    n = mu[0]
    if not np.isfinite(n) or n < n_threshold:
        return False
    u2 = (mu[1]**2 + mu[2]**2 + mu[3]**2) / (n * n)
    T = 2.0 * (mu[4] / n - u2) / 3.0
    return bool(np.isfinite(T) and T > 0.0)


def fit_maxent_weights(mu, xbounds, ybounds, zbounds, lam0):
    """
    Fit max-entropy weights on the per-leaf sample grid.

    Sample grid = strictly-interior midpoint nodes spanning the leaf bounds
    at master-grid density, per axis. See _axis_grid_for_leaf for why
    midpoints (not endpoint-inclusive nodes) and the tau_xx-bias rationale.
    """
    if VelocityGroup._dx_master is None:
        raise RuntimeError(
            "Master grid not initialized. Call VelocityGroup.set_master_grid"
            " before constructing or fitting any VelocityGroup.")

    gx = _axis_grid_for_leaf(VelocityGroup._dx_master, xbounds[0], xbounds[1])
    gy = _axis_grid_for_leaf(VelocityGroup._dy_master, ybounds[0], ybounds[1])
    gz = _axis_grid_for_leaf(VelocityGroup._dz_master, zbounds[0], zbounds[1])

    GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing='ij')
    x_slice = GX.ravel()
    y_slice = GY.ravel()
    z_slice = GZ.ravel()

    solution, lam, success, _ = solve_group_newton(x_slice, y_slice, z_slice, mu, lam0)

    if success:
        return solution, lam, x_slice, y_slice, z_slice
    return None

def calc_moment(f, cx, cy, cz, cx_vec, cy_vec, cz_vec):
    mu = np.zeros(5)

    mu[0] = np.trapezoid(np.trapezoid(np.trapezoid(f, cz_vec), cy_vec), cx_vec)

    mu[1] = np.trapezoid(np.trapezoid(np.trapezoid(cx * f, cz_vec), cy_vec), cx_vec)
    mu[2] = np.trapezoid(np.trapezoid(np.trapezoid(cy * f, cz_vec), cy_vec), cx_vec)
    mu[3] = np.trapezoid(np.trapezoid(np.trapezoid(cz * f, cz_vec), cy_vec), cx_vec)

    mu[4] = np.trapezoid(np.trapezoid(np.trapezoid((cx**2 + cy**2 + cz**2) * f, cz_vec), cy_vec), cx_vec)

    return mu

def _f0_half_kl(f0, xb, yb, zb, n_fine):
    """
    Fit Maxent on the (xb, yb, zb) half-leaf to f0-derived moments and
    return KL(f0 || maxent) on the leaf's master-grid samples for that
    half. Returns +inf if the fit fails or the half is empty.
    """
    v0 = np.linspace(xb[0], xb[1], n_fine)
    v1 = np.linspace(yb[0], yb[1], n_fine)
    v2 = np.linspace(zb[0], zb[1], n_fine)
    ccx, ccy, ccz = np.meshgrid(v0, v1, v2, indexing='ij')
    f_slice = f0(ccx, ccy, ccz)
    mu_h = calc_moment(f_slice, ccx, ccy, ccz, v0, v1, v2)
    if mu_h[0] < 1e-4:
        return np.inf
    res = fit_maxent_weights(mu_h, xb, yb, zb, np.zeros(5))
    if res is None:
        return np.inf
    w_h, _, xs, ys, zs = res
    dv = ((xb[1]-xb[0])*(yb[1]-yb[0])*(zb[1]-zb[0])) / (n_fine - 1)**3
    f0_w = f0(xs, ys, zs) * dv
    s = float(np.sum(f0_w))
    if s < 1e-12:
        return np.inf
    p = f0_w / s
    q = w_h / np.sum(w_h)
    nz = (p > 0) & (q > 0)
    if not np.any(nz):
        return np.inf
    return float(np.sum(p[nz] * np.log(p[nz] / q[nz])))


def initial_refine(root, f0, cx, cy, cz, cx_vec, cy_vec, cz_vec, KL_threshold, max_passes=5):
    """
    Refine the AMR tree based on entropy difference on each leaf.
    f0-vs-Maxent KL on the parent leaf is the trigger; the split axis is
    picked adaptively as argmin over candidate axes of the sum of per-half
    KL(f0 || half-Maxent). Runs until no splits occur or max_passes hit.
    """
    n_fine = 50  # accuracy of f0 moment integrals
    for pass_idx in range(max_passes):
        leaves = root.get_leaves()
        splits_this_pass = 0

        for leaf in leaves:
            xb = leaf.xbounds
            yb = leaf.ybounds
            zb = leaf.zbounds

            # f0 fine grid for parent moments + parent KL
            v0 = np.linspace(xb[0], xb[1], n_fine)
            v1 = np.linspace(yb[0], yb[1], n_fine)
            v2 = np.linspace(zb[0], zb[1], n_fine)
            ccx, ccy, ccz = np.meshgrid(v0, v1, v2, indexing='ij')
            f_slice = f0(ccx, ccy, ccz)

            mu = calc_moment(f_slice, ccx, ccy, ccz, v0, v1, v2)
            leaf.mu = mu
            fit = fit_maxent_weights(
                mu, leaf.xbounds, leaf.ybounds, leaf.zbounds, leaf.lam)
            if fit is None:
                # Unfittable at this leaf: either mu is unrealizable, or the
                # box holds so little of f0 that the Maxent dual has no usable
                # solution on this sample grid. Mark it empty and move on --
                # the mass is still carried in mu, and reactivate() picks the
                # leaf back up if collisions later refill it.
                #
                # This used to unpack None and crash. It never fired while
                # accept_floor was an ABSOLUTE bound, because virtually every
                # fit was "accepted" however wrong it was; making acceptance
                # relative (physics.maxent.residual_scale) turned a silent
                # bad fit into an honest failure and exposed the missing
                # branch. Seen on a full depth-4 octree at fine master-grid
                # spacing, where the outermost boxes hold ~0 of f0.
                leaf.is_empty = True
                if leaf.w is not None:
                    leaf.update_shadows()   # only if a prior fit left samples
                continue
            leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = fit
            leaf.is_empty = False

            # Parent f0-vs-Maxent KL — the split trigger.
            dv_parent = ((xb[1]-xb[0])*(yb[1]-yb[0])*(zb[1]-zb[0])) / (n_fine - 1)**3
            f0_weights = f0(leaf.x_s, leaf.y_s, leaf.z_s) * dv_parent
            p = f0_weights / np.sum(f0_weights)
            q = leaf.w / np.sum(leaf.w)
            nz = (p > 0) & (q > 0)   # 0 * log(0/q) → NaN; drop those samples
            kl = float(np.sum(p[nz] * np.log(p[nz] / q[nz])))

            if kl <= KL_threshold:
                # No split needed; still refresh shadows for runtime.
                leaf.update_shadows()
                continue

            if leaf.split_mode == 'octree':
                # No axis to pick — splitting halves all three axes.
                if not leaf.can_split():
                    print(f'Warning: cannot split depth={leaf.depth} '
                          f'bounds={leaf.xbounds}, '
                          f'reason={leaf.split_block_reason()}')
                    leaf.update_shadows()
                    continue
                leaf.update_shadows()
                print(f'pass {pass_idx}: octree-splitting depth={leaf.depth} '
                      f'bounds=(x={xb},y={yb},z={zb}), KL={kl:.4f}')
                leaf.split(current_t=0)
                splits_this_pass += 1
                continue

            # Binary mode: adaptive axis pick. For each splittable axis,
            # evaluate the sum of KL(f0 || half-Maxent) over the two halves.
            # Smallest = the structural mismatch is most reduced by splitting
            # along this axis.
            axis_kls = np.full(3, np.inf)
            for d in range(3):
                if not leaf.can_split(d):
                    continue
                lo, hi = (xb, yb, zb)[d]
                mid = 0.5 * (lo + hi)
                hb_L = [list(xb), list(yb), list(zb)]; hb_L[d] = [lo, mid]
                hb_R = [list(xb), list(yb), list(zb)]; hb_R[d] = [mid, hi]
                kl_L = _f0_half_kl(f0, hb_L[0], hb_L[1], hb_L[2], n_fine)
                kl_R = _f0_half_kl(f0, hb_R[0], hb_R[1], hb_R[2], n_fine)
                axis_kls[d] = kl_L + kl_R

            d_pick = int(np.argmin(axis_kls))
            if not np.isfinite(axis_kls[d_pick]):
                reasons = {d: leaf.split_block_reason(d) for d in range(3)}
                print(f'Warning: cannot split depth={leaf.depth} '
                      f'bounds={leaf.xbounds}, reasons={reasons}')
                leaf.update_shadows()
                continue

            leaf.split_dim = d_pick
            leaf.update_shadows()  # for the chosen axis
            print(f'pass {pass_idx}: splitting depth={leaf.depth} '
                  f'bounds=(x={xb},y={yb},z={zb}), KL={kl:.4f}, '
                  f'axis={d_pick} (half_kl_sums={axis_kls})')
            leaf.split(current_t=0)
            splits_this_pass += 1

        print(f'Pass {pass_idx}: {splits_this_pass} split(s), '
              f'{len(root.get_leaves())} leaves total')

        if splits_this_pass == 0:
            print(f'Initial refinement converged after {pass_idx + 1} pass(es).')
            break

