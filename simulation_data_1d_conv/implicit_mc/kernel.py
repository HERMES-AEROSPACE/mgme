"""box_mc.half_rates that also returns S, the moments of the sampled partners: their mean is U, group by group."""
import math
import numpy as np
from numba import njit, prange
from src.physics.box_mc import BINS, LAM4_MAX, alias_table


@njit(parallel=True, error_model='numpy')
def half_rates_s(U, lam, ok, boxes, ex, ey, ez, n_coll, sigma, omega):
    """Collision rates from n_coll VHS pairs per cell (isotropic scattering),
    tallied on the two vx halves of every slab: (cells, 2 slabs * ny * nz, 5).
    ex, ey, ez are the group edges. A pair with a post-collision velocity
    outside the domain is skipped whole, so every moment is conserved."""
    N, G = U.shape[:2]
    ny = len(ey) - 1
    nz = len(ez) - 1
    nt = ny * nz
    nx = len(ex) - 1
    R = np.zeros((N, 2 * G, 5))
    S = np.zeros((N, 2 * G, 5))
    half = np.empty(2 * nx + 1)                   # edges of the half slabs
    for i in range(nx):
        half[2*i] = ex[i]
        half[2*i+1] = .5 * (ex[i] + ex[i+1])
    half[2*nx] = ex[nx]
    for i in prange(N):
        P = np.empty((G, 3, BINS))
        J = np.empty((G, 3, BINS), np.int64)
        lo = np.empty((G, 3))
        wd = np.empty((G, 3))
        cdf = np.empty(G)
        W = 0.
        for g in range(G):
            if ok[i, g]:
                W += U[i, g, 0]
                l4 = lam[i, g, 4]
                for a in range(3):
                    x0 = boxes[g, 2*a]
                    x1 = boxes[g, 2*a+1]
                    l1 = lam[i, g, 1+a]
                    if l4 < LAM4_MAX:             # keep where f > 1e-14 of its peak in the box
                        m = -.5 * l1 / l4
                        q = min(max(m, x0), x1)
                        h = math.sqrt((q - m)**2 - 32. / l4)
                        x0 = max(x0, m - h)
                        x1 = min(x1, m + h)
                    lo[g, a] = x0
                    wd[g, a] = (x1 - x0) / BINS
                    alias_table(l1, l4, x0, wd[g, a], P[g, a], J[g, a])
            cdf[g] = W
        r = R[i]
        sm = S[i]
        wt = .5 * W / n_coll
        v = np.empty((4, 3))
        gg = np.empty(4, np.int64)
        g1 = 0
        pre = .5 * W * W / n_coll * sigma
        for k in range(n_coll):
            # First partner stratified over the mass, second one random.
            t = (k + np.random.random()) / n_coll * W
            while g1 < G - 1 and cdf[g1] <= t:
                g1 += 1
            g2 = min(np.searchsorted(cdf, np.random.random() * W, side='right'), G - 1)
            gg[0] = g1
            gg[1] = g2
            for p in range(2):
                g = gg[p]
                for a in range(3):
                    z = np.random.random() * BINS
                    c = int(z)
                    z -= c
                    q = P[g, a, c]
                    if z < q:
                        z /= q
                    else:
                        z = (z - q) / (1 - q)
                        c = J[g, a, c]
                    v[p, a] = lo[g, a] + (c + z) * wd[g, a]
                s = g // nt
                gg[p] = (2 * s + (1 if v[p, 0] >= half[2*s+1] else 0)) * nt + g % nt
                sm[gg[p], 0] += wt
                sm[gg[p], 1] += wt * v[p, 0]
                sm[gg[p], 2] += wt * v[p, 1]
                sm[gg[p], 3] += wt * v[p, 2]
                sm[gg[p], 4] += wt * (v[p, 0]**2 + v[p, 1]**2 + v[p, 2]**2)
            q2 = 0.
            for a in range(3):
                q2 += (v[0, a] - v[1, a])**2
            q = math.sqrt(q2)
            ct = 2 * np.random.random() - 1
            st = math.sqrt(1 - ct * ct)
            ph = 2 * math.pi * np.random.random()
            e = (ct, st * math.cos(ph), st * math.sin(ph))
            outside = False
            for a in range(3):
                h = .5 * (v[0, a] + v[1, a])
                v[2, a] = h + .5 * q * e[a]
                v[3, a] = h - .5 * q * e[a]
                ed = (ex, ey, ez)[a]
                if min(v[2, a], v[3, a]) < ed[0] or max(v[2, a], v[3, a]) > ed[-1]:
                    outside = True
            if outside:
                continue
            for p in range(2, 4):
                a0 = 0
                a1 = 2 * nx
                while a1 - a0 > 1:
                    c = (a0 + a1) // 2
                    if v[p, 0] >= half[c]:
                        a0 = c
                    else:
                        a1 = c
                j = 0
                while j < ny - 1 and v[p, 1] >= ey[j+1]:
                    j += 1
                c = 0
                while c < nz - 1 and v[p, 2] >= ez[c+1]:
                    c += 1
                gg[p] = (a0 * ny + j) * nz + c
            C = pre * q**(2 - 2 * omega)
            for p in range(4):
                h = -C if p < 2 else C
                g = gg[p]
                r[g, 0] += h
                s2 = 0.
                for a in range(3):
                    r[g, 1+a] += h * v[p, a]
                    s2 += v[p, a]**2
                r[g, 4] += h * s2
    return R, S
