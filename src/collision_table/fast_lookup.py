"""collide() with an O(1) destination-group lookup, for timing comparison.

physics/collide.py's find_group() scans every leaf's box in order, 4 times per
collision, so one collision costs O(G). This copy replaces that scan with a
precomputed finest-cell -> leaf index map (the 0-D tree is an octree over one
fixed root, so every leaf is a union of finest cells). Everything else --
pair sampling, RNG consumption order, scattering, loss/gain accumulation -- is
line-for-line the live kernel, so with the same seed both return the same
moments (barring a velocity landing exactly on a shared box face, which
find_group assigns to the earlier leaf and this map to the upper cell).

This is an experiment copy, not a replacement: if the live kernel changes,
this file does not follow it.
"""
import numpy as np
from numba import njit


def build_cell_map(bounds_list, lo, hi):
    """Map each finest cell of the root box to the leaf that contains it.

    bounds_list : (G, 6) rows [xlo, xhi, ylo, yhi, zlo, zhi], as collide() takes.
    lo, hi      : (3,) root box corners.

    The finest cell size per axis is the narrowest leaf width on that axis.
    Raises if any leaf does not align with that cell grid (non-dyadic splits,
    e.g. split_at), since then a cell would straddle two leaves.
    """
    lo = np.asarray(lo, dtype=float)
    hi = np.asarray(hi, dtype=float)
    widths = np.stack([bounds_list[:, 1] - bounds_list[:, 0],
                       bounds_list[:, 3] - bounds_list[:, 2],
                       bounds_list[:, 5] - bounds_list[:, 4]], axis=1)
    h = widths.min(axis=0)
    nc = np.rint((hi - lo) / h).astype(np.int64)

    cell_map = -np.ones((nc[0], nc[1], nc[2]), dtype=np.int64)
    for g, b in enumerate(bounds_list):
        idx = []
        for ax in range(3):
            a = (b[2 * ax] - lo[ax]) / h[ax]
            c = (b[2 * ax + 1] - lo[ax]) / h[ax]
            ia, ic = int(np.rint(a)), int(np.rint(c))
            if abs(a - ia) > 1e-9 or abs(c - ic) > 1e-9:
                raise ValueError(f'leaf {g} is not aligned to the finest cell grid')
            idx.append((ia, ic))
        cell_map[idx[0][0]:idx[0][1], idx[1][0]:idx[1][1], idx[2][0]:idx[2][1]] = g
    if (cell_map < 0).any():
        raise ValueError('leaves do not tile the root box')
    return cell_map, h


@njit
def collide_fast(x_sample, y_sample, z_sample, weights, num_valid_samples, cell_map, h,
                 n_groups, n_coll, CX_LB, CX_UB, CY_LB, CY_UB, CZ_LB, CZ_UB,
                 sigma_coeff_hat, omega, alpha):

    group_n  = np.zeros(n_groups)
    group_px = np.zeros(n_groups)
    group_py = np.zeros(n_groups)
    group_pz = np.zeros(n_groups)
    group_e  = np.zeros(n_groups)

    ncx = cell_map.shape[0]
    ncy = cell_map.shape[1]
    ncz = cell_map.shape[2]
    hx = h[0]
    hy = h[1]
    hz = h[2]

    def find_group(vx, vy, vz):
        ix = min(max(int((vx - CX_LB) / hx), 0), ncx - 1)
        iy = min(max(int((vy - CY_LB) / hy), 0), ncy - 1)
        iz = min(max(int((vz - CZ_LB) / hz), 0), ncz - 1)
        return cell_map[ix, iy, iz]

    def clamp_and_find_group(vx, vy, vz):
        vx_c = np.minimum(np.maximum(vx, CX_LB), CX_UB)
        vy_c = np.minimum(np.maximum(vy, CY_LB), CY_UB)
        vz_c = np.minimum(np.maximum(vz, CZ_LB), CZ_UB)
        return find_group(vx_c, vy_c, vz_c)

    nonzero_indices = np.where(weights > 1e-12)[0]
    w_nonzero   = weights[nonzero_indices]
    W           = w_nonzero.sum()
    w_cdf       = np.cumsum(w_nonzero) / W

    u1 = np.random.uniform(0.0, 1.0, n_coll)
    u2 = np.random.uniform(0.0, 1.0, n_coll)
    i1 = np.clip(np.searchsorted(w_cdf, u1), 0, len(nonzero_indices) - 1)
    i2 = np.clip(np.searchsorted(w_cdf, u2), 0, len(nonzero_indices) - 1)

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

        g1 = find_group(vx1, vy1, vz1)
        g2 = find_group(vx2, vy2, vz2)

        gx = vx2 - vx1
        gy = vy2 - vy1
        gz = vz2 - vz1
        g  = np.sqrt(gx**2 + gy**2 + gz**2)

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

        g1r = clamp_and_find_group(vx1p, vy1p, vz1p)
        g2r = clamp_and_find_group(vx2p, vy2p, vz2p)

        C = 0.5 * W**2 / n_actual * g**(2 - 2*omega) * sigma_coeff_hat

        group_n[g1]  -= C;       group_n[g2]  -= C
        group_px[g1] -= C * vx1
        group_py[g1] -= C * vy1
        group_pz[g1] -= C * vz1
        group_e[g1]  -= C * (vx1**2 + vy1**2 + vz1**2)
        group_px[g2] -= C * vx2
        group_py[g2] -= C * vy2
        group_pz[g2] -= C * vz2
        group_e[g2]  -= C * (vx2**2 + vy2**2 + vz2**2)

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
