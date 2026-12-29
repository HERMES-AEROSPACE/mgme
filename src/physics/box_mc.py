"""Monte Carlo collisions, fits and upwind transport for a row of cells whose
groups are vx slabs cut into (vy, vz) boxes. Used by drivers/shock_boxes.

Differences from collide() + generate_regular_samples:
  - velocities are drawn from the continuous group fits (one alias table per
    axis), not from sample nodes;
  - rates are tallied on the two vx halves of every slab, which is the AMR
    signal (amr/shock_amr.update_slab_signals). Summing the halves gives the
    group rate;
  - a box whose moments need lam[4] >= 0 (cold and hot gas in one corner box)
    is fitted on its finite box by quadrature (wide_fit) instead of dropped.

Array layout: U, lam, F are (cells, groups, 5); groups run over vx, then vy,
then vz; boxes is (groups, 6) = [xlo, xhi, ylo, yhi, zlo, zhi].
"""
import math

import numpy as np
from numba import njit, prange

from .maxent_batch import LAM4_MAX, _fittable, axis_moments, newton_analytic

GX, GW = np.polynomial.legendre.leggauss(64)
BINS = 256            # alias-table bins per axis
N_SIGMA = 4.0         # _fittable's window


@njit(error_model='numpy')
def wide_fit(U, lam0, box, lam, m):
    """Maxent fit on a finite box with any sign of lam[4]: damped Newton on the
    dual, centred on the mean, by quadrature. Fills lam (lam[0] = 1, unused)
    and the axis moments m[a, k] = <v_a^k>; returns False if there is no fit."""
    n = U[0]
    u = U[1:4] / n
    V = U[4] / n - (u * u).sum()
    if not V > 0:
        return False
    for a in range(3):
        if not box[2*a] < u[a] < box[2*a+1]:
            return False
    p = np.zeros(4)
    c = np.empty((3, 64))
    f = np.empty((3, 64))
    w = np.empty(3)
    for a in range(3):
        w[a] = .5 * (box[2*a+1] - box[2*a])
        c[a] = w[a] * GX + w[a] + box[2*a] - u[a]
    if lam0[0] != 0 and lam0[4] >= LAM4_MAX:      # warm start from a wide fit
        p[3] = lam0[4]
        for a in range(3):
            p[a] = lam0[1+a] + 2 * lam0[4] * u[a]

    def dual(q):
        D = -q[3] * V
        for a in range(3):
            e = q[a] * c[a] + q[3] * c[a]**2
            t = e.max()
            f[a] = GW * w[a] * np.exp(e - t)
            z = f[a].sum()
            f[a] /= z
            D += t + math.log(z)
        return D

    D = dual(p)
    for it in range(60):
        g = np.zeros(4)
        H = np.zeros((4, 4))
        g[3] = -V
        for a in range(3):
            c2 = c[a]**2
            m1 = (f[a] * c[a]).sum()
            m2 = (f[a] * c2).sum()
            g[a] = m1
            g[3] += m2
            H[a, a] = m2 - m1 * m1
            H[a, 3] = H[3, a] = (f[a] * c2 * c[a]).sum() - m1 * m2
            H[3, 3] += (f[a] * c2 * c2).sum() - m2 * m2
        s = math.sqrt(V)
        r = max(abs(g[0]) / s, abs(g[1]) / s, abs(g[2]) / s, abs(g[3]) / V)
        if r < 1e-9:
            break
        if not min(H[0, 0], H[1, 1], H[2, 2]) > 0:
            break
        # Arrowhead solve. np.linalg.solve raises on a singular H, which would
        # kill a whole prange chunk.
        d = np.empty(4)
        sc = H[3, 3]
        d[3] = g[3]
        for a in range(3):
            sc -= H[a, 3]**2 / H[a, a]
            d[3] -= H[a, 3] * g[a] / H[a, a]
        if not sc > 0:
            break
        d[3] /= sc
        for a in range(3):
            d[a] = (g[a] - H[a, 3] * d[3]) / H[a, a]
        dec = (g * d).sum()
        st = 1.
        good = False
        if not dec > 0:
            break
        for _ in range(30):
            q = p - st * d
            Dt = dual(q)
            if Dt <= D - 1e-4 * st * dec + 1e-14 * (1 + abs(D)):
                good = True
                break
            st *= .5
        if not good:
            dual(p)
            break
        p = q
        D = Dt
    if r > 1e-5 or not np.isfinite(D):
        return False
    lam[0] = 1.
    lam[4] = p[3]
    for a in range(3):
        lam[1+a] = p[a] - 2 * p[3] * u[a]
        x = c[a] + u[a]
        for k in range(4):
            m[a, k] = (f[a] * x**k).sum()
    return True


@njit(parallel=True, error_model='numpy')
def fit_flux(U, lam0, boxes, floor):
    """Fit every group (warm start lam0) and take the vx flux of its moments.
    Returns lam, ok, F. A group without a fit moves at its clamped mean vx, so
    its mass is not trapped."""
    N, G = U.shape[:2]
    lam = np.zeros_like(U)
    F = np.zeros_like(U)
    ok = np.zeros((N, G), np.bool_)
    for i in prange(N):
        W = np.empty((4, 5, 5))
        mm = np.empty((3, 4))
        mx = mm[0]
        my = mm[1]
        mz = mm[2]
        w = np.empty(5)
        for g in range(G):
            u = U[i, g]
            n = u[0]
            b = boxes[g]
            if (_fittable(u, b, floor, N_SIGMA)
                    and newton_analytic(u, lam0[i, g], b, lam[i, g], 50, 1e-10, 1e-4, 0., W)
                    and lam[i, g, 4] < LAM4_MAX):
                l = lam[i, g]
                ok[i, g] = True
                beta = -l[4]
                axis_moments(b[0], b[1], .5 * l[1] / beta, beta, mx, w)
                axis_moments(b[2], b[3], .5 * l[2] / beta, beta, my, w)
                axis_moments(b[4], b[5], .5 * l[3] / beta, beta, mz, w)
            else:
                lam[i, g] = 0.
                ok[i, g] = n > floor and wide_fit(u, lam0[i, g], b, lam[i, g], mm)
            if ok[i, g]:
                F[i, g, 0] = n * mx[1]
                F[i, g, 1] = n * mx[2]
                F[i, g, 2] = n * mx[1] * my[1]
                F[i, g, 3] = n * mx[1] * mz[1]
                F[i, g, 4] = n * (mx[3] + mx[1] * (my[2] + mz[2]))
            else:
                lam[i, g] = 0.
                if n > 1e-30:
                    uc = min(max(u[1] / n, b[0]), b[1])
                    for k in range(5):
                        F[i, g, k] = uc * u[k]
    return lam, ok, F


@njit(error_model='numpy')
def alias_table(l1, l4, x0, h, P, J):
    """Alias table of exp(l1 v + l4 v^2) on BINS bins of width h from x0."""
    e = np.empty(BINS)
    for k in range(BINS):
        x = x0 + (k + .5) * h
        e[k] = (l1 + l4 * x) * x
    e = np.exp(e - e.max())
    e *= BINS / e.sum()
    small = np.empty(BINS, np.int64)
    big = np.empty(BINS, np.int64)
    ns = nb = 0
    P[:] = 1.
    for k in range(BINS):
        J[k] = k
        if e[k] < 1:
            small[ns] = k
            ns += 1
        else:
            big[nb] = k
            nb += 1
    while ns and nb:
        ns -= 1
        j = small[ns]
        k = big[nb-1]
        P[j] = e[j]
        J[j] = k
        e[k] -= 1 - e[j]
        if e[k] < 1:
            nb -= 1
            small[ns] = k
            ns += 1


@njit(parallel=True, error_model='numpy')
def half_rates(U, lam, ok, boxes, ex, ey, ez, n_coll, sigma, omega):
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
    return R


@njit(error_model='numpy')
def mirror_cell(r, nx, ny, nz):
    """mirror_average for one cell, in place: r (nx ny nz, 5)."""
    for s in range(nx):
        o = s * ny * nz
        for a in range((ny + 1) // 2):                        # vy -> -vy
            for c in range(nz):
                p, q = o + a * nz + c, o + (ny - 1 - a) * nz + c
                for k in range(5):
                    w = -1. if k == 2 else 1.
                    x, y = r[p, k], r[q, k]
                    r[p, k] = .5 * (x + w * y); r[q, k] = .5 * (y + w * x)
        for a in range(ny):                                   # vz -> -vz
            for c in range((nz + 1) // 2):
                p, q = o + a * nz + c, o + a * nz + nz - 1 - c
                for k in range(5):
                    w = -1. if k == 3 else 1.
                    x, y = r[p, k], r[q, k]
                    r[p, k] = .5 * (x + w * y); r[q, k] = .5 * (y + w * x)
        if ny == nz:                                          # vy <-> vz
            for a in range(ny):
                for c in range(a + 1):
                    p, q = o + a * nz + c, o + c * nz + a
                    for k in range(5):
                        m = 5 - k if k in (2, 3) else k
                        if p == q:
                            continue
                        x, y = r[p, k], r[q, m]
                        r[p, k] = r[q, m] = .5 * (x + y)
                    if p == q:
                        r[p, 2] = r[p, 3] = .5 * (r[p, 2] + r[p, 3])


@njit(parallel=True, error_model='numpy')
def _mirror(R, nx, ny, nz):
    out = R.copy()
    for i in prange(len(out)):
        mirror_cell(out[i], nx, ny, nz)
    return out


def mirror_average(R, shape):
    """Average rates (cells, nx ny nz, 5) over the symmetries of a planar shock: vy -> -vy,
    vz -> -vz and, with equal cuts, vy <-> vz. shape = (nx, ny, nz)."""
    return _mirror(np.ascontiguousarray(R), *shape)


@njit(parallel=True, error_model='numpy')
def upwind_divergence(F, positive, dx):
    """-dF/dx, each group's flux reconstructed (minmod) from its upwind side.
    positive[g]: the group has vx >= 0; no group may straddle vx = 0. The first
    and last cells are ghosts and get zero."""
    N, G = F.shape[:2]
    K = np.zeros_like(F)

    def minmod(a, b):
        return 0. if a * b <= 0 else (min(a, b) if a > 0 else max(a, b))

    for g in prange(G):
        for k in range(5):
            f = F[:, g, k]
            for l in range(N - 1):
                edge = l == 0 or l == N - 2
                if positive[g]:
                    H = f[l] if edge else f[l] + .5 * minmod(f[l] - f[l-1], f[l+1] - f[l])
                else:
                    H = f[l+1] if edge else f[l+1] - .5 * minmod(f[l+1] - f[l], f[l+2] - f[l+1])
                K[l, g, k] -= H / dx
                K[l+1, g, k] += H / dx
            K[0, g, k] = 0
            K[N-1, g, k] = 0
    return K
