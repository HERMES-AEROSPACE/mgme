"""Box-group collision operator from the low-rank box-pair gain network
(box_lowrank), for partitions cut in vx AND vy (vz unbounded).

Per cell and pair (b, c) of colliding groups (weight n_b n_c, 1/2 for b = c):

  loss  deterministic quadrature: per axis the exact law of g = w - v with
        V = (v + w)/2 | g a truncated Gaussian (box_labels.axis_g), gz
        integrated in closed form, E[(q + gz^2)^p] and E[(q + gz^2)^p gz^2]
        via the Tricomi U function (tabulated).
  gain  the network's density of post-collision (vx, vy) in the pair's
        S = 1 centred frame (S = Tb + Tc), integrated over the receiver
        boxes (moments 0, 1, 2 per axis of each separable term). Total mass
        = the exact loss mass. Momentum is matched to the exact loss by a
        uniform velocity shift of every receiver's gain, and the in-plane
        energy deficit (the vz part, which the network does not model) is
        spread over receivers in proportion to mass: conservation of
        (n, px, py, e) per pair is exact by construction.

Units: groups as BoxGroup (variance T = -1/(2 lam4)), the 2-D solver's lam;
rates follow the collide() / box_labels convention times sigma_hat.
"""
import math
import time

import numpy as np
from numba import njit, prange
from scipy import special

from . import box_mle as M

TN = np.ascontiguousarray(M.TN)
NPAN = 20
NNODE = NPAN * 4
LT = 6.0                    # box_net.LT, the layout tails
LEV_R = M.LEV_R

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
    """Nodes of g = w - v on one axis (box_labels.axis_g): out[k] = (g, weight,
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


@njit(parallel=True, cache=True)
def _gains(Z, R, s2, PX, PY, CS, Lb, Lc, EC, xe, ye, gx, gw, G, bad, fb, sh, vz_model, shift_max, dz):
    """Per pair gain (Kx, Ky, 4) = (mass, px, py, e) in the physical frame,
    conserving the exact loss totals. Z: raw network outputs (npair, R(1 + 2*80)).

    vz energy per receiver: vz_model 0 = uniform per unit mass (the total from
    energy conservation); 1 = t(v_xy) = alpha + beta |v_xy - c|^2 with alpha,
    beta from energy conservation and the exact cross moment EC[1]. dz[k]
    records (conservation vz energy - exact E[vz'^2] = EC[0]) / EC[0], the
    net's in-plane energy error in units of the exact vz energy (diagnostic
    only, BoxRates.last['dz']). Where the rule-1
    2x2 solve is degenerate or non-finite the pair falls back to rule 0 and
    fb[k] is set. A pair whose Galilean momentum correction exceeds
    shift_max * sqrt(S) is rejected (bad[k] and sh[k]): the uniform shift would
    carry light tail receivers' means outside their boxes (unrealizable groups)."""
    npair = Z.shape[0]
    Kx, Ky = xe.size - 1, ye.size - 1
    for k in prange(npair):
        Ak = np.empty(R)
        zm = -np.inf
        for r in range(R):
            zm = max(zm, Z[k, r])
        zs = 0.0
        for r in range(R):
            Ak[r] = math.exp(Z[k, r] - zm)
            zs += Ak[r]
        for r in range(R):
            Ak[r] /= zs
        th = np.empty(NNODE)
        fx, fy, sS = CS[k, 0], CS[k, 1], CS[k, 2]
        M0 = Lb[k, 0] + Lc[k, 0]
        ax = (Lb[k, 1] + Lc[k, 1]) / M0              # exact gain centroid
        ay = (Lb[k, 2] + Lc[k, 2]) / M0
        exn = np.empty(Kx + 1); eyn = np.empty(Ky + 1)
        for i in range(Kx + 1):
            exn[i] = (xe[i] - fx) / sS
        for j in range(Ky + 1):
            eyn[j] = (ye[j] - fy) / sS
        exn[0] = -1e300; exn[Kx] = 1e300; eyn[0] = -1e300; eyn[Ky] = 1e300
        Fx = np.empty((R, Kx, 5)); Fy = np.empty((R, Ky, 5))
        tmpx = np.empty((Kx, 5)); tmpy = np.empty((Ky, 5))
        Zk = Z[k]
        for r in range(R):
            _theta(Zk, R, r, 0, PX[k], s2, th)
            _factor_moments(th, PX[k], exn, (ax - fx) / sS, gx, gw, tmpx)
            _theta(Zk, R, r, R * NNODE, PY[k], s2, th)
            _factor_moments(th, PY[k], eyn, (ay - fy) / sS, gx, gw, tmpy)
            Fx[r] = tmpx; Fy[r] = tmpy
        g = G[k]
        S = sS * sS
        Qb = np.empty((Kx, Ky))
        Q2b = np.empty((Kx, Ky))
        sp = 0.0; sq = 0.0; se = 0.0; sQ = 0.0; sQ2 = 0.0
        for i in range(Kx):
            for j in range(Ky):
                m00 = 0.0; m10 = 0.0; m01 = 0.0; m2 = 0.0; m4 = 0.0
                for r in range(R):
                    a0 = Ak[r]
                    m00 += a0 * Fx[r, i, 0] * Fy[r, j, 0]
                    m10 += a0 * Fx[r, i, 1] * Fy[r, j, 0]
                    m01 += a0 * Fx[r, i, 0] * Fy[r, j, 1]
                    m2 += a0 * (Fx[r, i, 2] * Fy[r, j, 0] + Fx[r, i, 0] * Fy[r, j, 2])
                    m4 += a0 * (Fx[r, i, 4] * Fy[r, j, 0] + 2.0 * Fx[r, i, 2] * Fy[r, j, 2]
                                + Fx[r, i, 0] * Fy[r, j, 4])
                g[i, j, 0] = M0 * m00
                g[i, j, 1] = M0 * (ax * m00 + sS * m10)
                g[i, j, 2] = M0 * (ay * m00 + sS * m01)
                g[i, j, 3] = M0 * ((ax * ax + ay * ay) * m00 + 2 * sS * (ax * m10 + ay * m01) + S * m2)
                Qb[i, j] = M0 * S * m2
                Q2b[i, j] = M0 * S * S * m4
                sp += g[i, j, 1]; sq += g[i, j, 2]; sQ += Qb[i, j]; sQ2 += Q2b[i, j]
        # Galilean shift to the exact momentum
        dux = (Lb[k, 1] + Lc[k, 1] - sp) / M0
        duy = (Lb[k, 2] + Lc[k, 2] - sq) / M0
        if not (dux * dux + duy * duy <= shift_max * shift_max * S):
            bad[k] = True
            sh[k] = True
            continue
        mtot = 0.0
        for i in range(Kx):
            for j in range(Ky):
                m = g[i, j, 0]
                g[i, j, 3] += 2 * (dux * g[i, j, 1] + duy * g[i, j, 2]) + (dux * dux + duy * duy) * m
                g[i, j, 1] += dux * m
                g[i, j, 2] += duy * m
                se += g[i, j, 3]
                mtot += m
        Ez = Lb[k, 3] + Lc[k, 3] - se                  # vz energy of the gain (conservation)
        if not (Ez > 0.0) or not (abs(mtot - M0) <= 1e-10 * M0):
            bad[k] = True
            continue
        dz[k] = (Ez - EC[k, 0]) / EC[k, 0]
        uniform = vz_model == 0
        pos = 0.0
        if not uniform:
            # (alpha, beta) solve; det -> 0 (gain in one receiver, Cauchy-Schwarz
            # equality) gives inf * 0 = NaN below, so fall back to the uniform rule
            det = M0 * sQ2 - sQ * sQ
            if not (det > 1e-12 * M0 * sQ2):
                uniform = True
            else:
                alpha = (Ez * sQ2 - sQ * EC[k, 1]) / det
                beta = (M0 * EC[k, 1] - sQ * Ez) / det
                for i in range(Kx):
                    for j in range(Ky):
                        v = alpha * g[i, j, 0] + beta * Qb[i, j]
                        if v < 0.0:
                            v = 0.0
                        Qb[i, j] = v
                        pos += v
                if not (math.isfinite(alpha) and math.isfinite(beta) and math.isfinite(pos)):
                    uniform = True
            if uniform:
                fb[k] = True
        if uniform:
            for i in range(Kx):
                for j in range(Ky):
                    g[i, j, 3] += Ez / M0 * g[i, j, 0]
            continue
        if not (pos > 0.0):
            bad[k] = True
            continue
        for i in range(Kx):
            for j in range(Ky):
                g[i, j, 3] += Qb[i, j] * (Ez / pos)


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


# ------------------------------------------------------------ operator

class BoxRates:
    """Collision rates k (nc, G, 5) for all cells from the box network."""

    def __init__(self, net_path, omega, sigma_hat, bounds, rho_floor, pair_thr=1e-14, n_loss=6,
                 n_gain=8, chunk=20000, threads=None, vz_model=1, shift_max=0.5):
        import torch
        from . import box_lowrank as BL
        from . import box_net as BN
        self.torch = torch
        if threads:
            torch.set_num_threads(int(threads))
        self.net, self.c = BL.load(net_path)
        self.R = int(self.c['R'])
        self.BN = BN
        self.omega, self.p = float(omega), 1.0 - float(omega)
        self.sigma_hat, self.rho_floor, self.pair_thr = float(sigma_hat), float(rho_floor), float(pair_thr)
        self.chunk = int(chunk)
        self.vz_model = int(vz_model)
        self.shift_max = float(shift_max)
        b = np.asarray(bounds, float)
        if not (np.all(np.isinf(b[:, 4])) or np.unique(b[:, 4:6], axis=0).shape[0] == 1):
            raise ValueError('box groups must all span the same vz range')
        self.xe = np.unique(np.concatenate([b[:, 0], b[:, 1]]))
        self.ye = np.unique(np.concatenate([b[:, 2], b[:, 3]]))
        Kx, Ky = self.xe.size - 1, self.ye.size - 1
        if Kx * Ky != b.shape[0]:
            raise ValueError('groups must tile a rectilinear vx-vy grid')
        self.rmap = np.full((Kx, Ky), -1, np.int64)
        for g in range(b.shape[0]):
            i = int(np.searchsorted(self.xe, b[g, 0])); j = int(np.searchsorted(self.ye, b[g, 2]))
            self.rmap[i, j] = g
        self.bounds = b
        self.glx, self.glw = np.polynomial.legendre.leggauss(int(n_loss))
        self.gx, self.gw = np.polynomial.legendre.leggauss(int(n_gain))
        self.tab = k_table(self.p)
        self.timers = dict(prepare=0.0, net=0.0, gains=0.0, scatter=0.0)
        self.stats = dict(pairs=0, bad=0, bad_weight=0.0, vz_fallback=0, shift_reject=0, shift_reject_weight=0.0)
        self.s2 = BL.base_widths(self.R) ** 2          # box_lowrank.params_of's Gaussian base

    def groups(self, lam, ok, U):
        """(nc, G, 7) BoxGroup rows and the collider mask."""
        b = self.bounds
        lam4 = lam[:, :, 4]
        col = ok & (lam4 < -1e-12) & (U[:, :, 0] > self.rho_floor)
        T = np.where(col, -1.0 / (2.0 * np.where(col, lam4, -1.0)), 1.0)
        grp = np.empty(U.shape[:2] + (7,))
        grp[..., 0] = b[None, :, 0]; grp[..., 1] = b[None, :, 1]; grp[..., 2] = lam[:, :, 1] * T
        grp[..., 3] = b[None, :, 2]; grp[..., 4] = b[None, :, 3]; grp[..., 5] = lam[:, :, 2] * T
        grp[..., 6] = T
        return grp, col

    def pairs(self, U, col):
        nc, G = col.shape
        iu, ju = np.triu_indices(G)
        n = np.where(col, U[:, :, 0], 0.0)
        w = n[:, iu] * n[:, ju] * np.where(iu == ju, 0.5, 1.0)[None, :]
        wsum = w.sum(1, keepdims=True)
        keep = w > self.pair_thr * wsum
        pc, pk = np.nonzero(keep)
        return pc, iu[pk], ju[pk], w[pc, pk]

    def network(self, X):
        """Raw network outputs (npair, R(1 + 2*80)) in float64."""
        torch = self.torch
        xmu = self.c['xmu'].float(); xsd = self.c['xsd'].float()
        Z = np.empty((X.shape[0], self.R * (1 + 2 * NNODE)))
        with torch.no_grad():
            for i in range(0, X.shape[0], self.chunk):
                xb = (torch.from_numpy(X[i:i + self.chunk]) - xmu) / xsd
                Z[i:i + self.chunk] = self.net(xb).numpy()
        return Z

    def __call__(self, U, lam, ok):
        t0 = time.perf_counter()
        grp, col = self.groups(lam, ok, U)
        pc, pb, pg, w = self.pairs(U, col)
        npair = pc.size
        Lb = np.empty((npair, 4)); Lc = np.empty((npair, 4)); EC = np.empty((npair, 2))
        X = np.empty((npair, 13)); PX = np.empty((npair, NPAN + 1)); PY = np.empty((npair, NPAN + 1))
        CS = np.empty((npair, 3))
        _prepare(pc, pb, pg, np.ascontiguousarray(grp), self.p, self.glx, self.glw, self.tab, Lb, Lc, EC, X, PX, PY, CS)
        t1 = time.perf_counter()
        Z = self.network(X.astype(np.float32))
        t2 = time.perf_counter()
        Kx, Ky = self.rmap.shape
        Gn = np.empty((npair, Kx, Ky, 4))
        bad = np.zeros(npair, np.bool_)
        fb = np.zeros(npair, np.bool_)
        sh = np.zeros(npair, np.bool_)
        dz = np.full(npair, np.nan)
        _gains(Z, self.R, self.s2, PX, PY, CS, Lb, Lc, EC, self.xe, self.ye, self.gx, self.gw, Gn, bad, fb, sh,
               self.vz_model, self.shift_max, dz)
        t3 = time.perf_counter()
        out = np.zeros(U.shape)
        _scatter(out, pc, pb, pg, w, self.sigma_hat, Gn, Lb, Lc, self.rmap, bad)
        t4 = time.perf_counter()
        self.last = dict(pc=pc, pb=pb, pg=pg, w=w, X=X, Lb=Lb, Lc=Lc, EC=EC, bad=bad, vz_fallback=fb, shift_reject=sh, dz=dz)
        tm = self.timers
        tm['prepare'] += t1 - t0; tm['net'] += t2 - t1; tm['gains'] += t3 - t2; tm['scatter'] += t4 - t3
        self.stats['pairs'] += npair; self.stats['bad'] += int(bad.sum()); self.stats['vz_fallback'] += int(fb.sum())
        self.stats['shift_reject'] += int(sh.sum())
        self.stats['shift_reject_weight'] = float(w[sh].sum() / max(w.sum(), 1e-300))
        self.stats['bad_weight'] = float(w[bad].sum() / max(w.sum(), 1e-300))
        return out
