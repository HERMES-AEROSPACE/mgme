"""Compiled kernels of the box operator (box_delta): pair losses, pair frames
and receiver geometry, for partitions cut in vx AND vy (vz unbounded).

Per pair (b, c) of colliding groups (weight n_b n_c, 1/2 for b = c):

  loss  deterministic quadrature: per axis the exact law of g = w - v with
        V = (v + w)/2 | g a truncated Gaussian (_axis_g), gz
        integrated in closed form, E[(q + gz^2)^p] and E[(q + gz^2)^p gz^2]
        via the Tricomi U function (tabulated).

Units: groups as BoxGroup (variance T = -1/(2 lam4)), the 2-D solver's lam;
losses follow the collide() / slab_labels convention times sigma_hat.
"""
import math

import numpy as np
from numba import njit, prange
from scipy import special

from .box_density import LEV_R, LT, NPAN, TN

TN = np.ascontiguousarray(TN)
NNODE = NPAN * 4

# ------------------------------------------------------------ gz integrals

KT_LO, KT_HI, KT_H = math.log(1e-12), math.log(1e6), 2e-3


def k_table(p):
    """log K0, log K2, log K4 on a uniform grid in log u:
    K_2m(u) = E[(u + z^2)^p z^2m], z ~ N(0, 1)
            = 2^(p+m) Gamma(m+1/2)/sqrt(pi) c^(p+m+1/2) U(m+1/2, p+m+3/2, c), c = u/2."""
    s = np.arange(KT_LO, KT_HI + 2 * KT_H, KT_H)
    c = 0.5 * np.exp(s)
    K0 = 2 ** p * c ** (p + 0.5) * special.hyperu(0.5, p + 1.5, c)
    K2 = 2 ** p * c ** (p + 1.5) * special.hyperu(1.5, p + 2.5, c)
    K4 = 3 * 2 ** p * c ** (p + 2.5) * special.hyperu(2.5, p + 3.5, c)
    return np.ascontiguousarray(np.stack([np.log(K0), np.log(K2), np.log(K4)]))


@njit(cache=True)
def _k(u, p, tab):
    if u <= math.exp(KT_LO):
        return math.exp(tab[0, 0]), math.exp(tab[1, 0]), math.exp(tab[2, 0])
    s = math.log(u)
    if s >= KT_HI:
        up = u ** p
        return up * (1.0 + p / u), up * (1.0 + 3.0 * p / u), 3.0 * up * (1.0 + 5.0 * p / u)
    x = (s - KT_LO) / KT_H
    i = int(x)
    f = x - i
    return (math.exp((1 - f) * tab[0, i] + f * tab[0, i + 1]),
            math.exp((1 - f) * tab[1, i] + f * tab[1, i + 1]),
            math.exp((1 - f) * tab[2, i] + f * tab[2, i + 1]))


# ------------------------------------------------------------ axis g nodes

@njit(cache=True)
def _Phi(z):
    return 0.5 * math.erfc(-z * 0.7071067811865476)


@njit(cache=True)
def _log_diff_Phi(a, b):
    """log(Phi(b) - Phi(a)), a < b, stable in both tails."""
    if a > 0.0:
        a, b = -b, -a
    pb = _Phi(b)
    pa = _Phi(a)
    if pb > 1e-300 and pb - pa > 1e-300:
        return math.log(pb - pa)
    # deep lower tail: Phi(x) ~ phi(x)/|x| (1 - 1/x^2)
    lb = -0.5 * b * b - math.log(-b) - 0.9189385332046727
    la = -0.5 * a * a - math.log(-a) - 0.9189385332046727 if a > -1e300 else -math.inf
    return lb + math.log1p(-math.exp(min(la - lb, 0.0)))


@njit(cache=True)
def _tn_m12(lo, hi, mu, s):
    """E[V], E[V^2] for V ~ N(mu, s^2) on [lo, hi]."""
    a, b = (lo - mu) / s, (hi - mu) / s
    sg = 1.0
    if a > 0.0:                       # use the reflected lower tail
        a, b, sg = -b, -a, -1.0
    lZ = _log_diff_Phi(a, b)
    pa = math.exp(-0.5 * a * a - 0.9189385332046727 - lZ)
    pb = math.exp(-0.5 * b * b - 0.9189385332046727 - lZ)
    m1 = pa - pb
    m2 = 1.0 + (a * pa if a > -1e300 else 0.0) - (b * pb if b < 1e300 else 0.0)
    if m2 < m1 * m1:
        m2 = m1 * m1
    e1 = mu + s * sg * m1
    return e1, mu * mu + 2.0 * mu * s * sg * m1 + s * s * m2


@njit(cache=True)
def _log_Z(a, b, m, s):
    return _log_diff_Phi((a - m) / s, (b - m) / s)


@njit(cache=True)
def _axis_nodes(ab, bb, mb, Tb, ac, bc, mc, Tc, glx, glw, out, growth=2.5, tail=40.0, n_sing=4):
    """Nodes of g = w - v on one axis (_axis_g): out[k] = (g, weight,
    E[v|g], E[v^2|g], E[w|g], E[w^2|g]). Returns the node count."""
    S = Tb + Tc
    sV = math.sqrt(Tb * Tc / S)
    lZ = _log_Z(ab, bb, mb, math.sqrt(Tb)) + _log_Z(ac, bc, mc, math.sqrt(Tc))
    glo, ghi = ac - bb, bc - ab
    gm = mc - mb
    c = min(max(gm, glo), ghi)
    R = math.sqrt((c - gm) ** 2 + 2 * tail * S)
    lo, hi = max(glo, gm - R), min(ghi, gm + R)
    brk = np.empty(64)
    nb = 0
    brk[nb] = lo; nb += 1
    brk[nb] = hi; nb += 1
    for x in (ac - ab, bc - bb, 0.0):
        if lo < x < hi:
            brk[nb] = x; nb += 1
    sS = math.sqrt(S)
    if lo < 0.0 < hi:
        for k in range(1, n_sing + 1):
            for sg in (-1.0, 1.0):
                x = sg * sS * 0.5 * growth ** (-k + 1) / growth
                if lo < x < hi:
                    brk[nb] = x; nb += 1
    x = lo
    while x < hi and nb < 63:
        x += 0.75 * sS
        if x < hi:
            brk[nb] = x; nb += 1
    brk = np.sort(brk[:nb])
    n = 0
    lnorm = -0.5 * math.log(2 * math.pi * S)
    for q in range(nb - 1):
        e0, e1 = brk[q], brk[q + 1]
        if e1 - e0 <= 1e-14 * max(1.0, abs(e1)):
            continue
        h = 0.5 * (e1 - e0)
        mid = 0.5 * (e0 + e1)
        for j in range(glx.size):
            t = mid + h * glx[j]
            Ilo = max(ab + 0.5 * t, ac - 0.5 * t)
            Ihi = min(bb + 0.5 * t, bc - 0.5 * t)
            if Ihi <= Ilo:
                continue
            mu = (Tc * (mb + 0.5 * t) + Tb * (mc - 0.5 * t)) / S
            lP = _log_diff_Phi((Ilo - mu) / sV, (Ihi - mu) / sV)
            lw = math.log(h * glw[j]) + lnorm - 0.5 * (t - gm) ** 2 / S - lZ + lP
            if lw < -700.0:
                continue
            EV, EV2 = _tn_m12(Ilo, Ihi, mu, sV)
            out[n, 0] = t
            out[n, 1] = math.exp(lw)
            out[n, 2] = EV - 0.5 * t
            out[n, 3] = EV2 - t * EV + 0.25 * t * t
            out[n, 4] = EV + 0.5 * t
            out[n, 5] = EV2 + t * EV + 0.25 * t * t
            n += 1
    return n


@njit(cache=True)
def pair_loss(gb, gc, p, glx, glw, tab, Lb, Lc, EC):
    """Losses (mass, px, py, |v|^2) of unit-density groups gb, gc (rows
    ax, bx, mx, ay, by, my, T) under the weight g^(2p), and for the gain's
    vz model EC = (E[vz'^2], E[vz'^2 |v'_xy - c|^2]) summed over both
    post-collision particles, c = the gain centroid (= loss momentum / mass).

    Post-collision v' = V + r n, r = g/2, n isotropic: averaging over n,
      vz'^2 |A|^2 -> Vz^2 |A|^2 + (2/3) Vz^2 r^2 + (1/3) r^2 |A|^2 + (2/15) r^4,
      vz'^2       -> Vz^2 + r^2/3,                       A = V_xy - c."""
    Tb, Tc = gb[6], gc[6]
    nx = np.empty((512, 6))
    ny = np.empty((512, 6))
    kx = _axis_nodes(gb[0], gb[1], gb[2], Tb, gc[0], gc[1], gc[2], Tc, glx, glw, nx)
    ky = _axis_nodes(gb[3], gb[4], gb[5], Tb, gc[3], gc[4], gc[5], Tc, glx, glw, ny)
    _pair_loss_sum(Tb, Tc, p, tab, nx, kx, ny, ky, Lb, Lc, EC)


@njit(cache=True)
def _pair_loss_sum(Tb, Tc, p, tab, nx, kx, ny, ky, Lb, Lc, EC):
    """pair_loss from the pair's axis nodes nx[:kx], ny[:ky] (_axis_nodes)."""
    S = Tb + Tc
    Sp = S ** p
    cz = Tb * Tc / S
    ab2, ac2 = (Tb / S) ** 2 * S, (Tc / S) ** 2 * S
    for q in range(4):
        Lb[q] = 0.0; Lc[q] = 0.0
    for i in range(kx):
        for j in range(ky):
            W = nx[i, 1] * ny[j, 1]
            if W < 1e-300:
                continue
            K0, K2, K4 = _k((nx[i, 0] ** 2 + ny[j, 0] ** 2) / S, p, tab)
            A = W * Sp * K0
            B = W * Sp * K2
            Lb[0] += A; Lc[0] += A
            Lb[1] += A * nx[i, 2]; Lc[1] += A * nx[i, 4]
            Lb[2] += A * ny[j, 2]; Lc[2] += A * ny[j, 4]
            Lb[3] += A * (nx[i, 3] + ny[j, 3] + cz) + B * ab2
            Lc[3] += A * (nx[i, 5] + ny[j, 5] + cz) + B * ac2
    M0 = Lb[0] + Lc[0]
    cx, cy = (Lb[1] + Lc[1]) / M0, (Lb[2] + Lc[2]) / M0
    c1 = ((Tc - Tb) / (2.0 * S)) ** 2
    Ez = 0.0
    C = 0.0
    for i in range(kx):
        t = nx[i, 0]
        EV = nx[i, 2] + 0.5 * t
        EV2 = nx[i, 3] + t * EV - 0.25 * t * t
        Ax = EV2 - 2.0 * cx * EV + cx * cx
        for j in range(ky):
            W = nx[i, 1] * ny[j, 1]
            if W < 1e-300:
                continue
            u = ny[j, 0]
            EVy = ny[j, 2] + 0.5 * u
            EVy2 = ny[j, 3] + u * EVy - 0.25 * u * u
            A2 = Ax + EVy2 - 2.0 * cy * EVy + cy * cy
            q = t * t + u * u
            K0, K2, K4 = _k(q / S, p, tab)
            J0 = Sp * K0
            J2 = Sp * S * K2
            J4 = Sp * S * S * K4
            Vz2 = cz * J0 + c1 * J2                       # E[g^2p Vz^2]
            r2 = 0.25 * (q * J0 + J2)                      # E[g^2p r^2]
            Ez += 2.0 * W * (Vz2 + r2 / 3.0)
            C += 2.0 * W * (A2 * Vz2 + (1.0 / 6.0) * (cz * (q * J0 + J2) + c1 * (q * J2 + J4))
                            + A2 * r2 / 3.0 + (1.0 / 120.0) * (q * q * J0 + 2.0 * q * J2 + J4))
    EC[0] = Ez
    EC[1] = C


# ------------------------------------------------------------ preparation

@njit(cache=True)
def _fixed_layout(e4, out):
    e = np.sort(e4)
    kn = np.empty(6)
    kn[0] = e[0] - LT
    kn[1:5] = e
    kn[5] = e[3] + LT
    out[0] = kn[0]
    k = 1
    for q in range(5):
        a, b = kn[q], kn[q + 1]
        h = 0.5 * (b - a)
        out[k] = a + LEV_R * h; out[k + 1] = a + h; out[k + 2] = b - LEV_R * h; out[k + 3] = b
        k += 4


@njit(cache=True)
def _pair_frame(gb, gc, X, PX, PY, CS):
    """Network features (13), layouts and frame (cx, cy, sS) of one pair."""
    sS = math.sqrt(gb[6] + gc[6])
    cx = 0.5 * (min(gb[0], gc[0]) + max(gb[1], gc[1]))
    cy = 0.5 * (min(gb[3], gc[3]) + max(gb[4], gc[4]))
    nb = np.array([(gb[0] - cx) / sS, (gb[1] - cx) / sS, (gb[2] - cx) / sS,
                   (gb[3] - cy) / sS, (gb[4] - cy) / sS, (gb[5] - cy) / sS])
    nc = np.array([(gc[0] - cx) / sS, (gc[1] - cx) / sS, (gc[2] - cx) / sS,
                   (gc[3] - cy) / sS, (gc[4] - cy) / sS, (gc[5] - cy) / sS])
    X[0] = nb[0]; X[1] = nb[1]; X[2] = nc[0]; X[3] = nc[1]; X[4] = nb[2]; X[5] = nc[2]
    X[6] = nb[3]; X[7] = nb[4]; X[8] = nc[3]; X[9] = nc[4]; X[10] = nb[5]; X[11] = nc[5]
    X[12] = math.log(gb[6] / gc[6])
    _fixed_layout(np.array([nb[0], nb[1], nc[0], nc[1]]), PX)
    _fixed_layout(np.array([nb[3], nb[4], nc[3], nc[4]]), PY)
    CS[0] = cx; CS[1] = cy; CS[2] = sS


@njit(parallel=True, cache=True)
def _prepare(pc, pb_, pg, grp, p, glx, glw, tab, Lb, Lc, EC, X, PX, PY, CS):
    """Per pair: losses, network features (13), layouts, frame (cx, cy, sS)."""
    for k in prange(pc.size):
        gb = grp[pc[k], pb_[k]]
        gc = grp[pc[k], pg[k]]
        pair_loss(gb, gc, p, glx, glw, tab, Lb[k], Lc[k], EC[k])
        _pair_frame(gb, gc, X[k], PX[k], PY[k], CS[k])


# ------------------------------------------------------------ gains

@njit(cache=True)
def _lag(t, L):
    for j in range(4):
        v = 1.0
        for m in range(4):
            if m != j:
                v *= (t - TN[m]) / (TN[j] - TN[m])
        L[j] = v


@njit(cache=True)
def _factor_moments(th, pe, edges, x0, gx, gw, out):
    """out[i, m] = int over receiver interval i of (x - x0)^m exp(th . L(x)),
    m = 0..4, normalized so that sum_i out[i, 0] = 1 (the factor's mass on
    the layout)."""
    K = edges.size - 1
    for i in range(K):
        for m in range(5):
            out[i, m] = 0.0
    L = np.empty(4)
    # shift by the max over the points actually evaluated: nodes of zero-width
    # panels are never used and can hold anything, and the cubic can overshoot
    sh = -np.inf
    for pnl in range(NPAN):
        a, b = pe[pnl], pe[pnl + 1]
        if b <= a:
            continue
        for q in range(gx.size):
            _lag(gx[q], L)
            F = (L[0] * th[4 * pnl] + L[1] * th[4 * pnl + 1] + L[2] * th[4 * pnl + 2]
                 + L[3] * th[4 * pnl + 3])
            if F > sh:
                sh = F
        for q in range(4):
            if th[4 * pnl + q] > sh:
                sh = th[4 * pnl + q]
    tot = 0.0
    for pnl in range(NPAN):
        a, b = pe[pnl], pe[pnl + 1]
        if b <= a:
            continue
        # break the panel at receiver edges inside it
        lo = a
        i = 0
        while i < K and edges[i + 1] <= lo:
            i += 1
        while lo < b and i < K:
            hi = min(b, edges[i + 1])
            if hi > lo:
                hh = 0.5 * (hi - lo)
                mm = 0.5 * (hi + lo)
                for q in range(gx.size):
                    x = mm + hh * gx[q]
                    t = 2.0 * (x - a) / (b - a) - 1.0
                    _lag(t, L)
                    F = (L[0] * th[4 * pnl] + L[1] * th[4 * pnl + 1] + L[2] * th[4 * pnl + 2]
                         + L[3] * th[4 * pnl + 3])
                    v = hh * gw[q] * math.exp(F - sh)
                    d = x - x0
                    d2 = d * d
                    out[i, 0] += v
                    out[i, 1] += v * d
                    out[i, 2] += v * d2
                    out[i, 3] += v * d2 * d
                    out[i, 4] += v * d2 * d2
                    tot += v
            lo = hi
            i += 1
    if tot > 0.0:
        for i in range(K):
            for m in range(5):
                out[i, m] /= tot


@njit(cache=True)
def _theta(Z, R, r, off, pe, s2, th):
    """Factor r's node values: network output + the Gaussian base -x^2/(2 s_r^2)."""
    for pnl in range(NPAN):
        mid = 0.5 * (pe[pnl] + pe[pnl + 1])
        half = 0.5 * (pe[pnl + 1] - pe[pnl])
        for q in range(4):
            x = mid + half * TN[q]
            th[4 * pnl + q] = Z[R + off + r * NNODE + 4 * pnl + q] - 0.5 * x * x / s2[r]


@njit(cache=True)
def _scatter(out, pc, pb, pg, w, sig, G, Lb, Lc, rmap, skip):
    for k in range(pc.size):
        if skip[k]:
            continue
        c = pc[k]
        f = sig * w[k]
        Kx, Ky = G.shape[1], G.shape[2]
        for i in range(Kx):
            for j in range(Ky):
                r = rmap[i, j]
                out[c, r, 0] += f * G[k, i, j, 0]
                out[c, r, 1] += f * G[k, i, j, 1]
                out[c, r, 2] += f * G[k, i, j, 2]
                out[c, r, 4] += f * G[k, i, j, 3]
        b_, g_ = pb[k], pg[k]
        out[c, b_, 0] -= f * Lb[k, 0]; out[c, g_, 0] -= f * Lc[k, 0]
        out[c, b_, 1] -= f * Lb[k, 1]; out[c, g_, 1] -= f * Lc[k, 1]
        out[c, b_, 2] -= f * Lb[k, 2]; out[c, g_, 2] -= f * Lc[k, 2]
        out[c, b_, 4] -= f * Lb[k, 3]; out[c, g_, 4] -= f * Lc[k, 3]
