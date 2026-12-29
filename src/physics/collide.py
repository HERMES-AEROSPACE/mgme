"""Shared collision kernel for 0-D and 1-D drivers.

VHS/VSS scattering on Maxent samples; loss/gain accumulated per leaf.
The 0-D driver passes sigma_coeff_hat=1.0 to preserve its σ-exact-1
simplification; the 1-D driver passes the physically computed value.
"""
import numpy as np
from numba import njit

# collide() scans the leaf boxes linearly up to this many groups and uses the
# O(1) cell index (build_group_index) above it. Results do not depend on it
# (both lookups agree off shared faces); only speed does. The scan exits early
# and costs ~0.4 ns per extra group, so it stays cheaper than the index's ~30
# ns fixed cost for a long way. Measured 2026-12-09 inside collide(), ms per
# 2e5 collisions, scan vs index: 8 vx slabs 105 vs 131, 64 slabs 120 vs 130,
# 64-leaf octree 121 vs 116, 3326-leaf octree 1027 vs 138.
SCAN_MAX_GROUPS = 64

# Cap on uniform buckets per axis in the cell index. Each bucket holds the
# cell its left end lies in; a lookup corrects by walking edges, so a cap
# coarser than the narrowest cell costs a few extra steps, never a wrong cell.
_MAX_BUCKETS = 4096


@njit
def seed_collide(seed):
    """Seed the RNG that collide() draws from, for reproducible runs.

    MUST be called from inside an @njit function like this one: numba keeps
    its OWN random state, entirely separate from numpy's. Calling
    np.random.seed() from Python seeds numpy's global generator and has NO
    effect on the np.random.* calls compiled into collide() — so a run
    "seeded" that way is still nondeterministic. This is the only way to
    make a 0-D or 1-D run reproducible.
    """
    np.random.seed(seed)


@njit
def _axis_buckets(edges):
    """Uniform buckets over [edges[0], edges[-1]] -> cell of each bucket's start.

    Returns (table, inv_width). Bucket width is the narrowest cell, capped at
    _MAX_BUCKETS buckets, so a bucket usually overlaps at most two cells.
    """
    n_cells = edges.size - 1
    span = edges[-1] - edges[0]
    gap = np.min(edges[1:] - edges[:-1])
    nb = min(max(int(np.ceil(span / gap)), 1), _MAX_BUCKETS)
    inv = nb / span
    table = np.empty(nb, dtype=np.int64)
    c = 0
    for k in range(nb):
        x = edges[0] + k / inv
        while c < n_cells - 1 and x >= edges[c + 1]:
            c += 1
        table[k] = c
    return table, inv


@njit
def _axis_cell(edges, table, inv, v):
    """Cell c with edges[c] <= v < edges[c+1] (last cell for v == edges[-1]).

    O(1): bucket guess, then walk. The backward walk only ever fires when
    rounding in the bucket index lands v one bucket high, so the result is
    exact, not approximate. A value on an interior edge goes to the UPPER cell.
    """
    k = int((v - edges[0]) * inv)
    if k < 0:
        k = 0
    elif k >= table.size:
        k = table.size - 1
    c = table[k]
    n_cells = edges.size - 1
    while c < n_cells - 1 and v >= edges[c + 1]:
        c += 1
    while c > 0 and v < edges[c]:
        c -= 1
    return c


@njit
def build_group_index(bounds_list):
    """O(1) point -> leaf index over a partition of axis-aligned boxes.

    bounds_list : (G, 6) rows [xlo, xhi, ylo, yhi, zlo, zhi].

    The sorted distinct box faces on each axis (ex, ey, ez) cut space into a
    rectilinear grid on which every leaf is an exact block of cells -- its own
    faces are among the edges -- so cell_map[ix, iy, iz] is the one leaf owning
    that cell. Each axis also gets a uniform bucket table so finding the cell
    is O(1) rather than a bisection. Works for octree, binary and split_at
    partitions alike: no dyadic or uniform-width assumption. Cells no leaf
    covers map to 0, which is what the old linear scan returned on a miss.

    Returns (ex, ey, ez, tx, ty, tz, inv, cell_map) for lookup_group; inv holds
    the three bucket inverse widths.
    """
    G = bounds_list.shape[0]
    ex = np.unique(np.concatenate((bounds_list[:, 0], bounds_list[:, 1])))
    ey = np.unique(np.concatenate((bounds_list[:, 2], bounds_list[:, 3])))
    ez = np.unique(np.concatenate((bounds_list[:, 4], bounds_list[:, 5])))
    cell_map = np.zeros((ex.size - 1, ey.size - 1, ez.size - 1), dtype=np.int64)
    # Fill in reverse so that, if two leaves ever overlapped, a cell keeps the
    # LOWER index -- the old scan's first-match rule.
    for g in range(G - 1, -1, -1):
        ix0 = np.searchsorted(ex, bounds_list[g, 0])
        ix1 = np.searchsorted(ex, bounds_list[g, 1])
        iy0 = np.searchsorted(ey, bounds_list[g, 2])
        iy1 = np.searchsorted(ey, bounds_list[g, 3])
        iz0 = np.searchsorted(ez, bounds_list[g, 4])
        iz1 = np.searchsorted(ez, bounds_list[g, 5])
        cell_map[ix0:ix1, iy0:iy1, iz0:iz1] = g
    tx, invx = _axis_buckets(ex)
    ty, invy = _axis_buckets(ey)
    tz, invz = _axis_buckets(ez)
    inv = np.array([invx, invy, invz])
    return ex, ey, ez, tx, ty, tz, inv, cell_map


@njit
def lookup_group(ex, ey, ez, tx, ty, tz, inv, cell_map, vx, vy, vz):
    """Leaf containing (vx, vy, vz), from build_group_index's arrays.

    Agrees with the closed-box first-match scan everywhere except a point
    exactly on a shared interior face (scan: lower-index leaf; here: the leaf
    on the upper side). Maxent sample nodes are midpoints, strictly interior
    to their leaf (physics.grid.clipped_sample_window), so pre-collision
    lookups never sit on a face, and a post-collision velocity does so with
    probability zero. A point outside the leaves' bounding box returns 0, as
    the scan did; collide() rejects such collisions before looking them up.
    """
    if (vx < ex[0] or vx > ex[-1] or vy < ey[0] or vy > ey[-1]
            or vz < ez[0] or vz > ez[-1]):
        return 0
    return cell_map[_axis_cell(ex, tx, inv[0], vx),
                    _axis_cell(ey, ty, inv[1], vy),
                    _axis_cell(ez, tz, inv[2], vz)]


def _make_collide(use_index):
    """Build the collision kernel with its group lookup fixed at compile time.

    use_index=False: linear scan over the leaf boxes, O(G) per lookup.
    use_index=True : O(1) cell index (build_group_index).
    `use_index` is a closure constant, so numba prunes the other branch. One
    kernel with a runtime switch cost the scan path 3-10% (more state captured
    by find_group), which the shock's 7-12 groups would have paid.
    """
    @njit
    def kernel(x_sample, y_sample, z_sample, weights, num_valid_samples, bounds_list, n_groups, n_coll,
               CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB, key_type, sigma_coeff_hat, omega, alpha):

        group_n  = np.zeros(n_groups)
        group_px = np.zeros(n_groups)
        group_py = np.zeros(n_groups)
        group_pz = np.zeros(n_groups)
        group_e  = np.zeros(n_groups)

        # Group lookup, 4 per collision. Both modes return the same group for
        # every point off a shared face, so the mode never changes results
        # (checked bitwise under a fixed seed); see SCAN_MAX_GROUPS.
        ci_cx = bounds_list[:, 0]
        cf_cx = bounds_list[:, 1]
        ci_cy = bounds_list[:, 2]
        cf_cy = bounds_list[:, 3]
        ci_cz = bounds_list[:, 4]
        cf_cz = bounds_list[:, 5]
        if use_index:
            ex, ey, ez, tx, ty, tz, inv, cell_map = build_group_index(bounds_list)
        else:
            # Placeholders so the index branch still types; it is pruned.
            ex = ey = ez = inv = np.zeros(3)
            tx = ty = tz = np.zeros(1, dtype=np.int64)
            cell_map = np.zeros((1, 1, 1), dtype=np.int64)
        invx = inv[0]
        invy = inv[1]
        invz = inv[2]
        ex_lo = ex[0]; ex_hi = ex[-1]
        ey_lo = ey[0]; ey_hi = ey[-1]
        ez_lo = ez[0]; ez_hi = ez[-1]

        def find_group(vx, vy, vz):
            if use_index:
                # lookup_group(), written out: as a function call it measured
                # 25-45 ns per lookup against ~16 ns inline (inline='always'
                # did not recover it). Keep the two in step; the tests check
                # lookup_group against the scan.
                if (vx < ex_lo or vx > ex_hi or vy < ey_lo or vy > ey_hi
                        or vz < ez_lo or vz > ez_hi):
                    return 0
                return cell_map[_axis_cell(ex, tx, invx, vx),
                                _axis_cell(ey, ty, invy, vy),
                                _axis_cell(ez, tz, invz, vz)]
            for g in range(len(ci_cx)):
                if ci_cx[g] <= vx <= cf_cx[g] and ci_cy[g] <= vy <= cf_cy[g] and ci_cz[g] <= vz <= cf_cz[g]:
                    return g
            return 0

        def outside(vx, vy, vz):
            return (vx < CX_LB or vx > CX_UB or vy < CY_LB or vy > CY_UB
                    or vz < CZ_LB or vz > CZ_UB)

        # --- Generate collision pairs ---
        nonzero_indices = np.where(weights > 1e-12)[0]
        w_nonzero   = weights[nonzero_indices]
        W           = w_nonzero.sum()
        w_cdf       = np.cumsum(w_nonzero) / W   # normalized CDF, goes from 0 to 1

        # Sample using searchsorted with cdf. Clip to prevent out of bounds errors.
        u1 = np.random.uniform(0.0, 1.0, n_coll)
        u2 = np.random.uniform(0.0, 1.0, n_coll)
        i1 = np.clip(np.searchsorted(w_cdf, u1), 0, len(nonzero_indices) - 1)
        i2 = np.clip(np.searchsorted(w_cdf, u2), 0, len(nonzero_indices) - 1)

        # For each uniform sample, find which bin it falls into
        depl_idx1 = nonzero_indices[i1]
        depl_idx2 = nonzero_indices[i2]

        Rf1      = np.random.uniform(0.0, 1.0, n_coll)
        Rf2      = np.random.uniform(0.0, 1.0, n_coll)

        mask      = depl_idx1 != depl_idx2
        depl_idx1 = depl_idx1[mask]
        depl_idx2 = depl_idx2[mask]
        Rf1       = Rf1[mask]
        Rf2       = Rf2[mask]
        n_actual  = depl_idx1.size

        for i in range(n_actual):
            vx1 = x_sample[depl_idx1[i]]
            vy1 = y_sample[depl_idx1[i]]
            vz1 = z_sample[depl_idx1[i]]
            vx2 = x_sample[depl_idx2[i]]
            vy2 = y_sample[depl_idx2[i]]
            vz2 = z_sample[depl_idx2[i]]

            # Pre-collision groups
            g1 = find_group(vx1, vy1, vz1)
            g2 = find_group(vx2, vy2, vz2)

            # Post-collision velocities
            gx = vx2 - vx1
            gy = vy2 - vy1
            gz = vz2 - vz1
            g  = np.sqrt(gx**2 + gy**2 + gz**2)

            # VHS isotropic scattering. If alpha != 1, then VSS anisotropic scattering.
            phi       = 2 * np.pi * Rf1[i]
            cos_theta = 2 * Rf2[i]**(1 / alpha) - 1
            sin_theta = np.sqrt(1 - cos_theta**2)

            V_x = 0.5 * (vx1 + vx2)
            V_y = 0.5 * (vy1 + vy2)
            V_z = 0.5 * (vz1 + vz2)

            if alpha == 1.0:
                gxp = 0.5 * g * sin_theta * np.cos(phi)
                gyp = 0.5 * g * sin_theta * np.sin(phi)
                gzp = 0.5 * g * cos_theta
            else:
                # Bird's VSS rotation (1994 §2.5) divides by g_perp = sqrt(gx²+gy²).
                # MGME's structured 31³ sample grid + single y/z group makes
                # gx=gy=0 collisions routine (every step), so we have to handle
                # the degeneracy explicitly. In that limit g aligns with z and the
                # x-y basis of the "g-aligned" frame is arbitrary — pick the lab
                # axes, which collapses the rotation to the isotropic form (with
                # the sign of gz preserved so VSS forward-peaking still points
                # along the original relative velocity).
                g_perp = np.sqrt(gx**2 + gy**2)
                if g_perp < 1e-12:
                    sgn = 1.0 if gz >= 0.0 else -1.0
                    gxp = 0.5 * g * sin_theta * np.cos(phi)
                    gyp = 0.5 * g * sin_theta * np.sin(phi)
                    gzp = 0.5 * g * cos_theta * sgn
                else:
                    gxp = 0.5 * (gx * cos_theta + (sin_theta * (g * gy * np.cos(phi) - gz * gx * np.sin(phi))) / g_perp)
                    gyp = 0.5 * (gy * cos_theta - (sin_theta * (g * gx * np.cos(phi) + gz * gy * np.sin(phi))) / g_perp)
                    gzp = 0.5 * (gz * cos_theta + np.sin(phi) * sin_theta * g_perp)

            vx1p = V_x - gxp
            vy1p = V_y - gyp
            vz1p = V_z - gzp
            vx2p = V_x + gxp
            vy2p = V_y + gyp
            vz2p = V_z + gzp

            # A collision that sends either particle out of the velocity box is
            # rejected whole: no loss, no gain, so all five moments stay exact.
            # n_actual still counts it (a null collision). Crediting it to the
            # nearest end group instead pulls that group's mean out of its box
            # once the group is narrower than the typical overshoot; the group
            # then cannot be fitted, and gains mass it never loses.
            if outside(vx1p, vy1p, vz1p) or outside(vx2p, vy2p, vz2p):
                continue

            # Post-collision groups
            g1r = find_group(vx1p, vy1p, vz1p)
            g2r = find_group(vx2p, vy2p, vz2p)

            # Single collision weight — used for BOTH loss and gain
            C = 0.5 * W**2 / n_actual * g**(2 - 2*omega) * sigma_coeff_hat

            # Loss from pre-collision groups
            group_n[g1]  -= C;       group_n[g2]  -= C
            group_px[g1] -= C * vx1
            group_py[g1] -= C * vy1
            group_pz[g1] -= C * vz1
            group_e[g1]  -= C * (vx1**2 + vy1**2 + vz1**2)
            group_px[g2] -= C * vx2
            group_py[g2] -= C * vy2
            group_pz[g2] -= C * vz2
            group_e[g2]  -= C * (vx2**2 + vy2**2 + vz2**2)

            # Gain into post-collision groups
            group_n[g1r]  += C;       group_n[g2r]  += C
            group_px[g1r] += C * vx1p
            group_py[g1r] += C * vy1p
            group_pz[g1r] += C * vz1p
            group_e[g1r]  += C * (vx1p**2 + vy1p**2 + vz1p**2)
            group_px[g2r] += C * vx2p
            group_py[g2r] += C * vy2p
            group_pz[g2r] += C * vz2p
            group_e[g2r]  += C * (vx2p**2 + vy2p**2 + vz2p**2)

        return [group_n, group_px, group_py, group_pz, group_e]
    return kernel


_collide_scan = _make_collide(False)
_collide_index = _make_collide(True)


def collide(x_sample, y_sample, z_sample, weights, num_valid_samples, bounds_list, n_groups, n_coll,
            CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB, key_type, sigma_coeff_hat, omega, alpha):
    """Monte Carlo collision step: per-group [n, px, py, pz, e] rates.

    Collisions that would leave the box [CX_LB, CX_UB] x ... are rejected, so
    the equilibrium is the Maxwellian truncated to the box.

    Plain-Python dispatcher over two compiled kernels that differ only in the
    group lookup (see SCAN_MAX_GROUPS). Both draw from numba's RNG, so
    seed_collide() governs either.
    """
    kern = _collide_scan if bounds_list.shape[0] <= SCAN_MAX_GROUPS else _collide_index
    return kern(x_sample, y_sample, z_sample, weights, num_valid_samples, bounds_list, n_groups, n_coll,
                CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB, key_type, sigma_coeff_hat, omega, alpha)
