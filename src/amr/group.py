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


_BOUND_EPS = 1e-10  # matches the old fit_maxent_weights barely-interior offset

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

def _axis_grid_for_leaf(G_master, lo, hi):
    """
    Per-leaf 1-D sample grid: master-grid points strictly inside (lo, hi),
    plus a leaf-specific boundary point at each end (lo+eps, hi-eps).

    The boundary points restore full compact support of the leaf so the
    Newton solve sees samples reaching the leaf walls. Adjacent siblings
    pick up boundary points at mid+eps and mid-eps respectively, so they
    are disjoint by 2*eps — collide() never sees coincident samples.
    """
    interior = G_master[(G_master > lo + _BOUND_EPS) & (G_master < hi - _BOUND_EPS)]
    return np.concatenate(([lo + _BOUND_EPS], interior, [hi - _BOUND_EPS]))


class VelocityGroup:
    # Master sample grid — shared across all leaves. Set once via
    # set_master_grid(MASTER_GRID) before any VelocityGroup is created.
    # Built strictly interior to the global bounds; per-leaf slices add
    # leaf-local boundary points (see _axis_grid_for_leaf).
    _gx_master = None
    _gy_master = None
    _gz_master = None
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
        def _build_axis(lo, hi, dx):
            n = max(int(np.floor((hi - lo) / dx)) - 1, 0)
            return lo + dx * (np.arange(n) + 1)
        (xb, yb, zb) = master_grid_cfg['bounds']
        (dx, dy, dz) = master_grid_cfg['spacing']
        cls._gx_master = _build_axis(xb[0], xb[1], dx)
        cls._gy_master = _build_axis(yb[0], yb[1], dy)
        cls._gz_master = _build_axis(zb[0], zb[1], dz)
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
        True iff both halves of a split along `dim` would have at least
        min_points_per_axis INTERIOR master-grid points along that axis
        (boundary-aug points at lo+eps/hi-eps don't count).

        Interior-only is the right gate: when a child has only boundary-
        aug points on an axis, the Maxent fit is degenerate (2 points
        carrying 2 axis-related moments) and leaf_entropy underestimates
        the true Maxent entropy by a lot.
        """
        if VelocityGroup.min_points_per_axis is None:
            return True  # gate disabled when master grid not configured
        G_master = (VelocityGroup._gx_master,
                    VelocityGroup._gy_master,
                    VelocityGroup._gz_master)[dim]
        lo, hi = (self.xbounds, self.ybounds, self.zbounds)[dim]
        mid = (lo + hi) / 2.0
        n_left  = int(np.sum((G_master > lo + _BOUND_EPS) & (G_master < mid - _BOUND_EPS)))
        n_right = int(np.sum((G_master > mid + _BOUND_EPS) & (G_master < hi - _BOUND_EPS)))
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

    def coarsen_entropy_increase(self):
        """
        Speculatively compute the Maxent entropy increase that would
        result from merging children into self.

        Continuous-Maxent entropy on a leaf:
            S = -lam . mu + mu[0] * log(V_leaf / N_samples)
        The first term is the Maxent identity for f = exp(lam . phi);
        the second corrects for the fact that our stored lam is the
        DISCRETE dual (where w_i approx f(v_i)*dv), so log(dv) =
        log(V/N) is the missing offset to recover continuous entropy.

        Returns S_parent - sum(S_child) (>= 0 by Maxent's partition-
        monotonicity), or +inf if the parent fit fails. Used as a
        structure-based veto on coarsening: if children captured
        non-Maxwellian structure the parent's bigger box can't, this
        will be large.
        """
        if not self.children:
            return 0.0

        merged_mu = sum(c.mu for c in self.children)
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
            if c.is_empty or c.lam is None or c.mu is None or c.x_s is None:
                continue
            V_c = ((c.xbounds[1] - c.xbounds[0])
                   * (c.ybounds[1] - c.ybounds[0])
                   * (c.zbounds[1] - c.zbounds[0]))
            N_c = len(c.x_s)
            S_children += (-float(c.lam @ c.mu)
                           + float(c.mu[0]) * np.log(V_c / N_c))

        return S_parent - S_children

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

def fit_maxent_weights(mu, xbounds, ybounds, zbounds, lam0):
    """
    Fit max-entropy weights on the per-leaf sample grid.

    Sample grid = master grid points strictly inside leaf bounds,
    plus (lo+eps, hi-eps) boundary points on each axis. See
    _axis_grid_for_leaf for the rationale.
    """
    if VelocityGroup._gx_master is None:
        raise RuntimeError(
            "Master grid not initialized. Call VelocityGroup.set_master_grid"
            " before constructing or fitting any VelocityGroup.")

    gx = _axis_grid_for_leaf(VelocityGroup._gx_master, xbounds[0], xbounds[1])
    gy = _axis_grid_for_leaf(VelocityGroup._gy_master, ybounds[0], ybounds[1])
    gz = _axis_grid_for_leaf(VelocityGroup._gz_master, zbounds[0], zbounds[1])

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
            leaf.w, leaf.lam, leaf.x_s, leaf.y_s, leaf.z_s = fit_maxent_weights(
                mu, leaf.xbounds, leaf.ybounds, leaf.zbounds, leaf.lam)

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

