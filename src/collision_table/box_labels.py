"""Exact collision labels for BOX groups (bounded in vx AND vy, vz unbounded).

Setting
-------
A box group is the maxent density exp(lam1 vx + lam2 vy + lam4 |v|^2) on
vx in [ax, bx], vy in [ay, by], vz free. Per unit density it is separable:

    f(v) = N_trunc(vx; mx, T on [ax, bx]) N_trunc(vy; my, T on [ay, by]) N(vz; 0, T),

so a group is (ax, bx, mx, ay, by, my, T). This is the 2-D analogue of
slab_labels.SlabGroup; planar 2-D flows keep vz symmetric.

What is computed
----------------
For an ordered pair of unit-density groups (b, c), with VHS weight
g^(2p), p = 1 - omega, and isotropic scattering (alpha = 1):

    loss_b = E[g^(2p) phi(v)],  loss_c = E[g^(2p) phi(w)],
    gain_R = E[g^(2p) (phi(v') 1{v'_xy in R} + phi(w') 1{w'_xy in R})]

for phi = (1, vx, vy, |v|^2) and every cell R of a rectilinear receiver grid
(x edges xe, y edges ye; +-inf allowed). A cell of densities n_g gets
sigma_hat * (sum_{b<c} n_b n_c X^{bc} + 1/2 sum_b n_b^2 X^{bb}), the
slab_labels / collide() convention.

Method
------
Given the pre-collision pair, v' = V + r n with r = g/2 and n uniform on the
unit sphere; w' = V - r n has the same law. The (x, y) projection of a
uniform sphere point has density 1 / (2 pi sqrt(1 - x^2 - y^2)) on the unit
disk (both hemispheres), so the probability of landing in a rectangle, and
its first moments, are CLOSED FORM corner functions (H, Hx, Hy below,
checked against 2-D quadrature to 1e-10). Because |n| = 1 the energy needs
nothing more:

    E[|v'|^2 1_R] = (|V_xy|^2 + r^2 + E[Vz^2 | gz]) P_R + 2 r (Vx Ex_R + Vy Ey_R).

vz enters only through gz = wz - vz ~ N(0, Tb + Tc) (Gaussian conditioning
gives E[Vz^2 | gz], E[vz^2 | gz], E[wz^2 | gz]). What remains is a smooth
5-D integral over (vx, wx, vy, wy, gz): per-axis truncated-normal Gauss
rules in centre-of-mass / relative variables per axis (axis_pairs: g split
at 0, where g^(2p) has its kink, and at the support corners; V exact
Gaussian given g) and Gauss-Hermite in gz, switched to a rule graded toward
gz = 0 where the in-plane relative speed is small (q < q_frac S). Gain and loss use the same nodes, so every receiver grid conserves
(1, vx, vy, |v|^2) to round-off at any resolution. The corner values are
accumulated per node and differenced into cells once at the end.

Accuracy is algebraic, not spectral: the corner functions have
square-root kinks where a receiver edge is tangent to the scattering sphere
(|edge - V| = r). check with `converge`; compare to `mc_pair`.
"""
import math
from dataclasses import dataclass

import numpy as np
from numba import njit, prange
from scipy import special

TWO_PI = 2.0 * math.pi


# ------------------------------------------------------------------ groups

@dataclass
class BoxGroup:
    """Unit-density box group: truncated normals in vx and vy (common T), N(0, T) in vz."""
    ax: float
    bx: float
    mx: float
    ay: float
    by: float
    my: float
    T: float

    @classmethod
    def from_lam(cls, lam, bounds):
        """From maxent multipliers lam = [lam0, lam1, lam2, lam3, lam4] and a
        box row (ax, bx, ay, by, ...); lam3 (vz) must be 0."""
        if lam[4] >= 0:
            raise ValueError('box group needs lam4 < 0 (vz is unbounded)')
        T = -1.0 / (2.0 * lam[4])
        return cls(bounds[0], bounds[1], lam[1] * T, bounds[2], bounds[3], lam[2] * T, T)

    def moments(self):
        """(1, <vx>, <vy>, <|v|^2>) per unit density."""
        s = math.sqrt(self.T)
        out = [1.0]
        e = 0.0
        for a, b, m in ((self.ax, self.bx, self.mx), (self.ay, self.by, self.my)):
            m1, m2 = _tn_moments(a, b, m, s)
            out.append(m1)
            e += m2
        out.append(e + self.T)
        return np.array(out)


def _tn_moments(a, b, m, s):
    """First and second raw moments of N(m, s^2) truncated to [a, b]."""
    al, be = (a - m) / s, (b - m) / s
    if al > 0:          # stable in the upper tail
        Z = special.ndtr(-al) - special.ndtr(-be)
    else:
        Z = special.ndtr(be) - special.ndtr(al)
    pa = math.exp(-0.5 * al * al) / math.sqrt(2 * math.pi) if np.isfinite(al) else 0.0
    pb = math.exp(-0.5 * be * be) / math.sqrt(2 * math.pi) if np.isfinite(be) else 0.0
    if Z <= 0:
        # deep tail: use the log form
        lZ = _log_diff_ndtr(al, be)
        ra, rb = (math.exp(-0.5 * al * al - lZ) / math.sqrt(2 * math.pi) if np.isfinite(al) else 0.0,
                  math.exp(-0.5 * be * be - lZ) / math.sqrt(2 * math.pi) if np.isfinite(be) else 0.0)
    else:
        ra, rb = pa / Z, pb / Z
    ea = al * ra if np.isfinite(al) else 0.0
    eb = be * rb if np.isfinite(be) else 0.0
    mu = m + s * (ra - rb)
    var = s * s * (1.0 + ea - eb - (ra - rb) ** 2)
    return mu, var + mu * mu


def _log_diff_ndtr(a, b):
    if a > 0:
        a, b = -b, -a
    lb, la = special.log_ndtr(b), special.log_ndtr(a)
    return lb + math.log1p(-math.exp(la - lb))


def axis_rule(a, b, m, s, n=6, growth=2.5, tail=35.0):
    """Gauss-Legendre nodes and weights for the truncated normal N(m, s^2) on
    [a, b] (weights include the normalized density). Panels grow
    geometrically from the density peak (the box point nearest m) out to
    where the density has fallen by e^-tail."""
    c = min(max(m, a), b)
    d = abs(c - m)
    R = math.sqrt(d * d + 2.0 * tail * s * s)
    lo, hi = max(a, m - R), min(b, m + R)
    h0 = 0.5 * min(s, s * s / d) if d > 0 else 0.5 * s
    edges = {c, lo, hi}
    for side, end in ((-1.0, lo), (1.0, hi)):
        k, x = 1, c
        while (x - end) * side < 0:
            x = c + side * h0 * (growth ** k - 1.0) / (growth - 1.0)
            edges.add(min(max(x, lo), hi))
            k += 1
    edges = np.array(sorted(edges))
    gx, gw = np.polynomial.legendre.leggauss(n)
    xs, ws = [], []
    for e0, e1 in zip(edges[:-1], edges[1:]):
        if e1 <= e0:
            continue
        xs.append(0.5 * (e0 + e1) + 0.5 * (e1 - e0) * gx)
        ws.append(0.5 * (e1 - e0) * gw)
    x, w = np.concatenate(xs), np.concatenate(ws)
    logp = -0.5 * ((x - m) / s) ** 2
    p = np.exp(logp - logp.max())
    w = w * p
    return x, w / w.sum()


def _log_Z(a, b, m, s):
    al, be = (a - m) / s, (b - m) / s
    return _log_diff_ndtr(al, be)


def _log_npdf(x, m, var):
    return -0.5 * (x - m) ** 2 / var - 0.5 * math.log(2 * math.pi * var)


def axis_g(ab, bb, mb, Tb, ac, bc, mc, Tc, n=6, growth=2.5, tail=40.0, n_sing=6):
    """g = w - v nodes for one velocity axis of the pair (v ~ group b, w ~
    group c), with the exact law of V = (v + w)/2 given g.

    f_b(V - g/2) f_c(V + g/2) = N(g; mc - mb, S) N(V; mu(g), TbTc/S) / (Zb Zc),
    S = Tb + Tc, so given g, V is an exact Gaussian N(mu, sV^2) on [Ilo, Ihi],
    the interval where both v and w are in their boxes. The g axis is split at
    0 (where g^(2p) has its kink; graded geometrically toward it) and at the
    four support corners (where the V-interval changes form).

    Returns t (g nodes), wg (weight of the node: g-quadrature weight x
    density x probability of the V interval; sums to 1), Ilo, Ihi, mu, sV."""
    S = Tb + Tc
    sV = math.sqrt(Tb * Tc / S)
    lZ = _log_Z(ab, bb, mb, math.sqrt(Tb)) + _log_Z(ac, bc, mc, math.sqrt(Tc))
    glo, ghi = ac - bb, bc - ab
    gm = mc - mb
    c = min(max(gm, glo), ghi)
    R = math.sqrt((c - gm) ** 2 + 2 * tail * S)
    lo, hi = max(glo, gm - R), min(ghi, gm + R)
    brk = {lo, hi}
    for x in (ac - ab, bc - bb, 0.0):
        if lo < x < hi:
            brk.add(x)
    sS = math.sqrt(S)
    if lo < 0.0 < hi:
        for k in range(1, n_sing + 1):
            for sg in (-1.0, 1.0):
                x = sg * sS * 0.5 * growth ** (-k + 1) / growth
                if lo < x < hi:
                    brk.add(x)
    x = lo
    while x < hi:
        x += 0.75 * sS
        if x < hi:
            brk.add(x)
    brk = np.array(sorted(brk))
    gx, gw = np.polynomial.legendre.leggauss(n)
    out = []
    for e0, e1 in zip(brk[:-1], brk[1:]):
        if e1 - e0 <= 1e-14 * max(1.0, abs(e1)):
            continue
        for t, wt in zip(0.5 * (e0 + e1) + 0.5 * (e1 - e0) * gx, 0.5 * (e1 - e0) * gw):
            Ilo, Ihi = max(ab + 0.5 * t, ac - 0.5 * t), min(bb + 0.5 * t, bc - 0.5 * t)
            if Ihi <= Ilo:
                continue
            mu = (Tc * (mb + 0.5 * t) + Tb * (mc - 0.5 * t)) / S
            lP = _log_diff_ndtr((Ilo - mu) / sV, (Ihi - mu) / sV)
            lw = math.log(wt) + _log_npdf(t, gm, S) - lZ + lP
            if lw < -700:
                continue
            out.append((t, lw, Ilo, Ihi, mu))
    t, lw, Ilo, Ihi, mu = (np.array(z) for z in zip(*out))
    return t, np.exp(lw), Ilo, Ihi, mu, sV


def axis_pairs(ab, bb, mb, Tb, ac, bc, mc, Tc, n=6, growth=2.5, tail=40.0, n_sing=6):
    """Nodes (v, w, weight) for one velocity axis of the pair: the g nodes of
    axis_g, each expanded into a graded Gauss rule for V on [Ilo, Ihi]. The
    weights sum to 1 (to quadrature accuracy)."""
    t, wg, Ilo, Ihi, mu, sV = axis_g(ab, bb, mb, Tb, ac, bc, mc, Tc, n, growth, tail, n_sing)
    V_, G_, W_ = [], [], []
    for k in range(t.size):
        Vn, Vw = axis_rule(Ilo[k], Ihi[k], mu[k], sV, n, growth)
        V_.append(Vn); G_.append(np.full(Vn.size, t[k])); W_.append(Vw * wg[k])
    V, G, W = np.concatenate(V_), np.concatenate(G_), np.concatenate(W_)
    keep = W > W.max() * 1e-18
    V, G, W = V[keep], G[keep], W[keep]
    return V - 0.5 * G, V + 0.5 * G, W


def gz_rule(S, n=24):
    """Gauss-Hermite nodes/weights for gz ~ N(0, S)."""
    x, w = np.polynomial.hermite_e.hermegauss(n)
    return x * math.sqrt(S), w / w.sum()


def gz_rule_graded(S, n=6, growth=2.5, depth=10, tail=40.0):
    """Gauss-Legendre panels for gz ~ N(0, S), graded geometrically toward 0:
    used when the in-plane relative speed is small, where (q + gz^2)^p has a
    kink at gz = 0 that Gauss-Hermite resolves poorly."""
    s = math.sqrt(S)
    top = math.sqrt(2 * tail) * s
    e = [0.0] + [s * growth ** (-k) for k in range(depth, 0, -1)] + [s]
    x = s
    while x < top:
        x = min(x * growth, top)
        e.append(x)
    gx, gw = np.polynomial.legendre.leggauss(n)
    xs, ws = [], []
    for e0, e1 in zip(e[:-1], e[1:]):
        t = 0.5 * (e0 + e1) + 0.5 * (e1 - e0) * gx
        xs.append(t); ws.append(0.5 * (e1 - e0) * gw * np.exp(-0.5 * t * t / S))
    x, w = np.concatenate(xs), np.concatenate(ws)
    x, w = np.concatenate([-x[::-1], x]), np.concatenate([w[::-1], w])
    return x, w / w.sum()


# ------------------------------------------------- corner functions (numba)

@njit(cache=True)
def _H(a, b):
    """int_0^a int_0^b dx dy / sqrt(1 - x^2 - y^2) over the unit disk (signed)."""
    sg = (1.0 if a >= 0 else -1.0) * (1.0 if b >= 0 else -1.0)
    a = min(abs(a), 1.0)
    b = min(abs(b), 1.0)
    if a == 0.0 or b == 0.0:
        return 0.0
    if a * a + b * b < 1.0:
        q = 1.0 - a * a - b * b
        v = (a * math.asin(min(1.0, b / math.sqrt(1.0 - a * a))) + b * math.asin(min(1.0, a / math.sqrt(1.0 - b * b)))
             - math.atan2(a * b, math.sqrt(q)))
    else:
        s = math.sqrt(max(1.0 - b * b, 0.0))
        # K(s, b) on the circle: s*asin(1) + b*asin(s/sqrt(1-b^2)) - pi/2 = s*pi/2 + b*pi/2 - pi/2 ... (s>0)
        if s > 0.0:
            v = s * 0.5 * math.pi + b * math.asin(min(1.0, s / math.sqrt(1.0 - b * b))) - 0.5 * math.pi
        else:
            v = 0.0
        v += 0.5 * math.pi * (a - s)
    return sg * v


@njit(cache=True)
def _Hx(a, b):
    """int_0^a int_0^b x dx dy / sqrt(1 - x^2 - y^2) over the unit disk (signed: odd in b, even in a)."""
    sg = 1.0 if b >= 0 else -1.0
    a = min(abs(a), 1.0)
    b = min(abs(b), 1.0)
    if a == 0.0 or b == 0.0:
        return 0.0
    c = 1.0 - b * b
    ac = min(a * a, c)
    t1 = math.sqrt(max(c - ac, 0.0))
    t0 = math.sqrt(c)
    asn = math.asin(min(1.0, b / math.sqrt(1.0 - ac))) if ac < 1.0 else 0.5 * math.pi
    I = 0.5 * (ac - c) * asn + 0.5 * c * math.asin(b) \
        - 0.5 * b * ((t1 - b * math.atan(t1 / b)) - (t0 - b * math.atan(t0 / b)))
    I += 0.25 * math.pi * max(a * a - c, 0.0)
    return sg * I


@njit(parallel=True, cache=True)
def _accumulate(vxs, wxs, wtx, vys, wys, wty, gzA, wgzA, gzB, wgzB, qthr, Tb, Tc, p, xe, ye, rc=0.0):
    """Corner accumulators (4, nxe, nye) for gain (P, x, y, e), and loss_b,
    loss_c (4,), over x-axis pair nodes x y-axis pair nodes x gz nodes.
    Parallel over x-axis nodes (private accumulators, summed at the end)."""
    S = Tb + Tc
    nxe, nye = xe.size, ye.size
    nb = vxs.size
    C = np.zeros((nb, 4, nxe, nye))
    Lb = np.zeros((nb, 4))
    Lc = np.zeros((nb, 4))
    for ib in prange(nb):
        ux = np.empty(nxe)
        uy = np.empty(nye)
        vx = vxs[ib]
        wx = wxs[ib]
        w1 = wtx[ib]
        Vx = 0.5 * (vx + wx)
        gx = wx - vx
        for jb in range(vys.size):
            vy = vys[jb]
            wy = wys[jb]
            w2 = w1 * wty[jb]
            if w2 < 1e-300:
                continue
            Vy = 0.5 * (vy + wy)
            gy = wy - vy
            q = gx * gx + gy * gy
            if q >= qthr:
                gz = gzA
                wgz = wgzA
            else:
                gz = gzB
                wgz = wgzB
            for k in range(gz.size):
                z = gz[k]
                g2 = q + z * z
                if g2 <= 0.0:
                    continue
                W = w2 * wgz[k] * g2 ** p
                r = 0.5 * math.sqrt(g2)
                EVz2 = Tb * Tc / S + ((Tc - Tb) / (2.0 * S)) ** 2 * z * z
                Evz2 = Tb * Tc / S + (Tb / S) ** 2 * z * z
                Ewz2 = Tb * Tc / S + (Tc / S) ** 2 * z * z
                Lb[ib, 0] += W; Lb[ib, 1] += W * vx; Lb[ib, 2] += W * vy
                Lb[ib, 3] += W * (vx * vx + vy * vy + Evz2)
                Lc[ib, 0] += W; Lc[ib, 1] += W * wx; Lc[ib, 2] += W * wy
                Lc[ib, 3] += W * (wx * wx + wy * wy + Ewz2)
                if r < rc:
                    continue          # gain of small spheres: _small_r_gain
                for i in range(nxe):
                    ux[i] = (xe[i] - Vx) / r
                for j in range(nye):
                    uy[j] = (ye[j] - Vy) / r
                f = 2.0 * W / TWO_PI
                e0 = Vx * Vx + Vy * Vy + r * r + EVz2
                for i in range(nxe):
                    for j in range(nye):
                        h = _H(ux[i], uy[j])
                        hx = _Hx(ux[i], uy[j])
                        hy = _Hx(uy[j], ux[i])
                        C[ib, 0, i, j] += f * h
                        C[ib, 1, i, j] += f * (Vx * h + r * hx)
                        C[ib, 2, i, j] += f * (Vy * h + r * hy)
                        C[ib, 3, i, j] += f * (e0 * h + 2.0 * r * (Vx * hx + Vy * hy))
    return C.sum(axis=0), Lb.sum(axis=0), Lc.sum(axis=0)


@njit(cache=True)
def _ndtr(z):
    return 0.5 * math.erfc(-z * 0.7071067811865476)


@njit(cache=True)
def _npdf(z):
    return 0.3989422804014327 * math.exp(-0.5 * z * z)


@njit(cache=True)
def _interval_moments(lo, hi, Ilo, Ihi, mu, sV, Pn):
    """Mass, E[V 1], E[V^2 1] of V ~ N(mu, sV^2) restricted to [Ilo, Ihi]
    and normalized there (total mass Pn = P(Ilo<V<Ihi)), over [lo, hi]."""
    a = max(lo, Ilo)
    b = min(hi, Ihi)
    if b <= a:
        return 0.0, 0.0, 0.0
    za = (a - mu) / sV
    zb = (b - mu) / sV
    if za > 0.0:
        P = _ndtr(-za) - _ndtr(-zb)
    else:
        P = _ndtr(zb) - _ndtr(za)
    pa, pb = _npdf(za), _npdf(zb)
    c1 = -sV * (pb - pa)                                  # E[(V-mu) 1]
    c2 = sV * sV * (P - (zb * pb - za * pa))              # E[(V-mu)^2 1]
    P /= Pn; c1 /= Pn; c2 /= Pn
    return P, mu * P + c1, mu * mu * P + 2.0 * mu * c1 + c2


@njit(parallel=True, cache=True)
def _small_r_gain(tx, wgx, Ilox, Ihix, mux, ty, wgy, Iloy, Ihiy, muy, sV,
                  gzA, wgzA, gzB, wgzB, qthr, Tb, Tc, p, rc, xe, ye, dnx, dny, dnz, dw):
    """Gain (4, ncx, ncy) of all (gx, gy, gz) nodes with r < rc: V integrated
    exactly over each cell (it is a truncated Gaussian per axis given g), the
    scattering direction by quadrature (dnx, dny, dnz, dw; symmetric in nz so
    the Vz nz cross term vanishes, as in the corner path)."""
    S = Tb + Tc
    ncx, ncy = xe.size - 1, ye.size - 1
    nd = dw.size
    nb = tx.size
    G = np.zeros((nb, 4, ncx, ncy))
    for ib in prange(nb):
        gx = tx[ib]
        Pnx = _interval_moments(-1e300, 1e300, Ilox[ib], Ihix[ib], mux[ib], sV, 1.0)[0]
        Px = np.empty(ncx); Ax = np.empty(ncx); Bx = np.empty(ncx)
        Py = np.empty(ncy); Ay = np.empty(ncy); By = np.empty(ncy)
        for jb in range(ty.size):
            gy = ty[jb]
            q = gx * gx + gy * gy
            if q >= 4.0 * rc * rc:
                continue
            w2 = wgx[ib] * wgy[jb]
            if w2 < 1e-300:
                continue
            Pny = _interval_moments(-1e300, 1e300, Iloy[jb], Ihiy[jb], muy[jb], sV, 1.0)[0]
            if q >= qthr:
                gz = gzA
                wgz = wgzA
            else:
                gz = gzB
                wgz = wgzB
            for k in range(gz.size):
                z = gz[k]
                g2 = q + z * z
                r = 0.5 * math.sqrt(g2)
                if g2 <= 0.0 or r >= rc:
                    continue
                f = 2.0 * w2 * wgz[k] * g2 ** p
                EVz2 = Tb * Tc / S + ((Tc - Tb) / (2.0 * S)) ** 2 * z * z
                for d in range(nd):
                    nx, ny, nz = dnx[d], dny[d], dnz[d]
                    for i in range(ncx):
                        P, M1, M2 = _interval_moments(xe[i] - r * nx, xe[i + 1] - r * nx,
                                                      Ilox[ib], Ihix[ib], mux[ib], sV, Pnx)
                        Px[i] = P
                        Ax[i] = M1 + r * nx * P
                        Bx[i] = M2 + 2.0 * r * nx * M1 + r * r * nx * nx * P
                    for j in range(ncy):
                        P, M1, M2 = _interval_moments(ye[j] - r * ny, ye[j + 1] - r * ny,
                                                      Iloy[jb], Ihiy[jb], muy[jb], sV, Pny)
                        Py[j] = P
                        Ay[j] = M1 + r * ny * P
                        By[j] = M2 + 2.0 * r * ny * M1 + r * r * ny * ny * P
                    fd = f * dw[d]
                    ez = EVz2 + r * r * nz * nz
                    for i in range(ncx):
                        if Px[i] == 0.0:
                            continue
                        for j in range(ncy):
                            if Py[j] == 0.0:
                                continue
                            G[ib, 0, i, j] += fd * Px[i] * Py[j]
                            G[ib, 1, i, j] += fd * Ax[i] * Py[j]
                            G[ib, 2, i, j] += fd * Px[i] * Ay[j]
                            G[ib, 3, i, j] += fd * (Bx[i] * Py[j] + Px[i] * By[j] + Px[i] * Py[j] * ez)
    return G.sum(axis=0)


def sphere_rule(n_t=12, n_p=24):
    """Directions uniform on the unit sphere: Gauss-Legendre in nz (symmetric)
    x uniform in phi. Weights sum to 1."""
    z, wz = np.polynomial.legendre.leggauss(n_t)
    ph = (np.arange(n_p) + 0.5) * 2 * np.pi / n_p
    Z, PH = np.meshgrid(z, ph, indexing='ij')
    rho = np.sqrt(1 - Z ** 2)
    W = np.repeat(0.5 * wz, n_p) / n_p
    return (rho * np.cos(PH)).ravel(), (rho * np.sin(PH)).ravel(), Z.ravel(), W


def pair_labels(gb, gc, omega, xe, ye, n=6, n_gz=24, growth=2.5, q_frac=4.0, rc_frac=0.5,
                n_dir=(12, 24)):
    """Exact (to quadrature) gains into the cells of the grid xe x ye and the
    two losses, for unit-density groups gb, gc.

    xe, ye: increasing edges (may include +-inf). Returns
      gain (4, len(xe)-1, len(ye)-1): (mass, px, py, energy) per cell,
      Lb, Lc (4,): (mass, px, py, energy) lost by each group.

    Nodes whose scattering sphere is small (r < rc_frac * sqrt(Tb + Tc)) land
    through _small_r_gain (V exact per cell, direction by quadrature): the
    corner path would deposit each V node almost as a point, so cells would
    count V nodes (O(1) per-cell errors where much weight sits at small
    relative speed: self and overlapping pairs). rc_frac = 0 disables it.

    gz is integrated with the graded rule wherever the in-plane relative speed
    q = gx^2 + gy^2 < q_frac * (Tb + Tc), Gauss-Hermite above. The old
    q_frac = 0.25 left (q + gz^2)^p x the gain's tangency kinks to a 24-node
    Gauss-Hermite rule at moderate q: totals off by 6.5e-5 (self) / 3.6e-5
    (overlap) and bulk cells by p99 6e-3 for a self pair. Checked against
    1.9e9-pair direct Monte Carlo (2026-12-16): q_frac = 4 is within MC noise
    in the bulk for disjoint / overlap / hot-cold / self; q_frac = 1 fixes
    totals but not quite cell shapes.
    """
    xe = np.asarray(xe, float)
    ye = np.asarray(ye, float)
    sb, sc = math.sqrt(gb.T), math.sqrt(gc.T)
    vx, wx, wtx = axis_pairs(gb.ax, gb.bx, gb.mx, gb.T, gc.ax, gc.bx, gc.mx, gc.T, n, growth)
    vy, wy, wty = axis_pairs(gb.ay, gb.by, gb.my, gb.T, gc.ay, gc.by, gc.my, gc.T, n, growth)
    S = gb.T + gc.T
    gzA, wgzA = gz_rule(S, n_gz)
    gzB, wgzB = gz_rule_graded(S, n, growth)
    # map +-inf edges to a finite far value (corner functions clip at |u| = 1)
    big = 1e6
    xf = np.clip(xe, -big, big)
    yf = np.clip(ye, -big, big)
    rc = rc_frac * math.sqrt(S)
    C, Lb, Lc = _accumulate(vx, wx, wtx, vy, wy, wty, gzA, wgzA, gzB, wgzB, q_frac * S,
                            gb.T, gc.T, 1.0 - omega, xf, yf, rc)
    gain = C[:, 1:, 1:] - C[:, :-1, 1:] - C[:, 1:, :-1] + C[:, :-1, :-1]
    if rc > 0.0:
        ax = axis_g(gb.ax, gb.bx, gb.mx, gb.T, gc.ax, gc.bx, gc.mx, gc.T, n, growth)
        ay = axis_g(gb.ay, gb.by, gb.my, gb.T, gc.ay, gc.by, gc.my, gc.T, n, growth)
        dnx, dny, dnz, dw = sphere_rule(*n_dir)
        gain += _small_r_gain(*ax[:5], *ay[:5], ax[5], gzA, wgzA, gzB, wgzB, q_frac * S,
                              gb.T, gc.T, 1.0 - omega, rc, xf, yf, dnx, dny, dnz, dw)
    return gain, Lb, Lc


# --------------------------------------------------------- Monte Carlo check

def _sample_tn(rng, a, b, m, s, N):
    lo, hi = special.ndtr((a - m) / s), special.ndtr((b - m) / s)
    if hi - lo > 1e-12:
        return m + s * special.ndtri(lo + (hi - lo) * rng.random(N))
    # deep tail: sample in the complementary tail
    lo, hi = special.ndtr(-(b - m) / s), special.ndtr(-(a - m) / s)
    return m - s * special.ndtri(lo + (hi - lo) * rng.random(N))


def mc_pair(gb, gc, omega, xe, ye, N=10_000_000, seed=0, chunk=2_000_000):
    """Brute-force Monte Carlo of the same quantities (continuous groups, no
    sample grid). Returns gain, Lb, Lc and the per-cell standard error of the
    gain mass."""
    rng = np.random.default_rng(seed)
    p = 1.0 - omega
    nx, ny = len(xe) - 1, len(ye) - 1
    G = np.zeros((4, nx, ny)); G2 = np.zeros((nx, ny))
    Lb = np.zeros(4); Lc = np.zeros(4)
    done = 0
    while done < N:
        m = min(chunk, N - done)
        sb, sc = math.sqrt(gb.T), math.sqrt(gc.T)
        v = np.stack([_sample_tn(rng, gb.ax, gb.bx, gb.mx, sb, m), _sample_tn(rng, gb.ay, gb.by, gb.my, sb, m),
                      sb * rng.standard_normal(m)], 1)
        w = np.stack([_sample_tn(rng, gc.ax, gc.bx, gc.mx, sc, m), _sample_tn(rng, gc.ay, gc.by, gc.my, sc, m),
                      sc * rng.standard_normal(m)], 1)
        g = np.linalg.norm(w - v, axis=1)
        W = g ** (2 * p)
        V = 0.5 * (v + w)
        nvec = rng.standard_normal((m, 3))
        nvec /= np.linalg.norm(nvec, axis=1)[:, None]
        for sgn in (1.0, -1.0):
            vp = V + sgn * 0.5 * g[:, None] * nvec
            ix = np.searchsorted(xe, vp[:, 0]) - 1
            iy = np.searchsorted(ye, vp[:, 1]) - 1
            ok = (ix >= 0) & (ix < nx) & (iy >= 0) & (iy < ny)
            flat = ix[ok] * ny + iy[ok]
            e = (vp[ok] ** 2).sum(1)
            for k, val in enumerate((W[ok], W[ok] * vp[ok, 0], W[ok] * vp[ok, 1], W[ok] * e)):
                G[k] += np.bincount(flat, val, nx * ny).reshape(nx, ny)
            G2 += np.bincount(flat, W[ok] ** 2, nx * ny).reshape(nx, ny)
        for L, u in ((Lb, v), (Lc, w)):
            L += [W.sum(), (W * u[:, 0]).sum(), (W * u[:, 1]).sum(), (W * (u ** 2).sum(1)).sum()]
        done += m
    G /= N; Lb /= N; Lc /= N
    se = np.sqrt(np.maximum(G2 / N - G[0] ** 2 / 2, 0.0) / N)   # 2 landings per pair (approx)
    return G, Lb, Lc, se


# ------------------------------------------- compressed gain: (Vx, Vy, r) grid
#
# The corner functions see a node only through (Vx, Vy, r). Spreading the node
# weights onto a cubic-Lagrange grid in (Vx, Vy, r) turns the gain into
# sum_grid Wgrid * corner(grid): far fewer corner evaluations than nodes.
# Error = cubic interpolation error of the corner functions in (Vx, Vy, r);
# they are C^1 with square-root second derivatives where a receiver edge is
# tangent to the scattering sphere. Nodes with r < r_min (corners -> step
# functions) are evaluated directly.

@njit(cache=True)
def _lag4(t):
    """Cubic Lagrange weights on nodes -1, 0, 1, 2 at t in [0, 1)."""
    return ((-t * (t - 1.0) * (t - 2.0)) / 6.0, ((t + 1.0) * (t - 1.0) * (t - 2.0)) / 2.0,
            (-(t + 1.0) * t * (t - 2.0)) / 2.0, ((t + 1.0) * t * (t - 1.0)) / 6.0)


@njit(cache=True)
def _corner_add(C, f, fe, Vx, Vy, r, xe, ye, ux, uy):
    """Add one (Vx, Vy, r) point with weight f (and f * E[Vz^2] = fe) to the corner accumulators."""
    nxe, nye = xe.size, ye.size
    for i in range(nxe):
        ux[i] = (xe[i] - Vx) / r
    for j in range(nye):
        uy[j] = (ye[j] - Vy) / r
    e0 = Vx * Vx + Vy * Vy + r * r
    for i in range(nxe):
        for j in range(nye):
            h = _H(ux[i], uy[j])
            if h == 0.0 and (ux[i] == 0.0 or uy[j] == 0.0):
                pass
            hx = _Hx(ux[i], uy[j])
            hy = _Hx(uy[j], ux[i])
            C[0, i, j] += f * h
            C[1, i, j] += f * (Vx * h + r * hx)
            C[2, i, j] += f * (Vy * h + r * hy)
            C[3, i, j] += (f * e0 + fe) * h + f * 2.0 * r * (Vx * hx + Vy * hy)


@njit(parallel=True, cache=True)
def _spread(vxs, wxs, wtx, vys, wys, wty, gzA, wgzA, gzB, wgzB, qthr, Tb, Tc, p,
            x0, hx_, nx, y0, hy_, ny, r0, hr_, nr, rmin, xe, ye):
    """Pass over all nodes: exact losses, grid weights (W and W*E[Vz^2]) for
    r >= rmin, direct corner sums for r < rmin."""
    S = Tb + Tc
    nb = vxs.size
    Gw = np.zeros((nb, nx, ny, nr))
    Ge = np.zeros((nb, nx, ny, nr))
    Cd = np.zeros((nb, 4, xe.size, ye.size))
    Lb = np.zeros((nb, 4))
    Lc = np.zeros((nb, 4))
    for ib in prange(nb):
        ux = np.empty(xe.size)
        uy = np.empty(ye.size)
        vx = vxs[ib]; wx = wxs[ib]; w1 = wtx[ib]
        Vx = 0.5 * (vx + wx); gx = wx - vx
        tx = (Vx - x0) / hx_
        ix = int(math.floor(tx)); fx = tx - ix
        ax_ = _lag4(fx)
        for jb in range(vys.size):
            vy = vys[jb]; wy = wys[jb]
            w2 = w1 * wty[jb]
            if w2 < 1e-300:
                continue
            Vy = 0.5 * (vy + wy); gy = wy - vy
            ty = (Vy - y0) / hy_
            iy = int(math.floor(ty)); fy = ty - iy
            ay_ = _lag4(fy)
            q = gx * gx + gy * gy
            if q >= qthr:
                gz = gzA; wgz = wgzA
            else:
                gz = gzB; wgz = wgzB
            for k in range(gz.size):
                z = gz[k]
                g2 = q + z * z
                if g2 <= 0.0:
                    continue
                W = w2 * wgz[k] * g2 ** p
                r = 0.5 * math.sqrt(g2)
                EVz2 = Tb * Tc / S + ((Tc - Tb) / (2.0 * S)) ** 2 * z * z
                Evz2 = Tb * Tc / S + (Tb / S) ** 2 * z * z
                Ewz2 = Tb * Tc / S + (Tc / S) ** 2 * z * z
                Lb[ib, 0] += W; Lb[ib, 1] += W * vx; Lb[ib, 2] += W * vy
                Lb[ib, 3] += W * (vx * vx + vy * vy + Evz2)
                Lc[ib, 0] += W; Lc[ib, 1] += W * wx; Lc[ib, 2] += W * wy
                Lc[ib, 3] += W * (wx * wx + wy * wy + Ewz2)
                f = 2.0 * W / TWO_PI
                if r < rmin:
                    _corner_add(Cd[ib], f, f * EVz2, Vx, Vy, r, xe, ye, ux, uy)
                    continue
                tr = (r - r0) / hr_
                ir = int(math.floor(tr)); fr = tr - ir
                ar_ = _lag4(fr)
                for a in range(4):
                    for b in range(4):
                        wab = f * ax_[a] * ay_[b]
                        for c in range(4):
                            wc = wab * ar_[c]
                            Gw[ib, ix - 1 + a, iy - 1 + b, ir - 1 + c] += wc
                            Ge[ib, ix - 1 + a, iy - 1 + b, ir - 1 + c] += wc * EVz2
    return Gw.sum(axis=0), Ge.sum(axis=0), Cd.sum(axis=0), Lb.sum(axis=0), Lc.sum(axis=0)


@njit(parallel=True, cache=True)
def _grid_corners(Gw, Ge, x0, hx_, y0, hy_, r0, hr_, xe, ye, wmin):
    nx, ny, nr = Gw.shape
    C = np.zeros((nx, 4, xe.size, ye.size))
    for i in prange(nx):
        ux = np.empty(xe.size)
        uy = np.empty(ye.size)
        for j in range(ny):
            for k in range(nr):
                f = Gw[i, j, k]
                if abs(f) <= wmin and abs(Ge[i, j, k]) <= wmin:
                    continue
                r = r0 + k * hr_
                if r <= 0.0:
                    continue
                _corner_add(C[i], f, Ge[i, j, k], x0 + i * hx_, y0 + j * hy_, r, xe, ye, ux, uy)
    return C.sum(axis=0)


def pair_labels_fast(gb, gc, omega, xe, ye, n=6, n_gz=24, growth=2.5, q_frac=0.25,
                     h=0.08, rmin_frac=0.15, wmin_rel=1e-18):
    """pair_labels with the gain compressed through a (Vx, Vy, r) grid of
    spacing h * sqrt(Tb + Tc) (cubic Lagrange spreading). Losses are exact.
    Returns gain, Lb, Lc as pair_labels, plus a dict of grid sizes."""
    xe = np.clip(np.asarray(xe, float), -1e6, 1e6)
    ye = np.clip(np.asarray(ye, float), -1e6, 1e6)
    S = gb.T + gc.T
    sS = math.sqrt(S)
    vx, wx, wtx = axis_pairs(gb.ax, gb.bx, gb.mx, gb.T, gc.ax, gc.bx, gc.mx, gc.T, n, growth)
    vy, wy, wty = axis_pairs(gb.ay, gb.by, gb.my, gb.T, gc.ay, gc.by, gc.my, gc.T, n, growth)
    gzA, wgzA = gz_rule(S, n_gz)
    gzB, wgzB = gz_rule_graded(S, n, growth)
    hh = h * sS
    Vx, Vy = 0.5 * (vx + wx), 0.5 * (vy + wy)
    rmax = 0.5 * math.sqrt(np.max((wx - vx) ** 2) + np.max((wy - vy) ** 2) + max(gzA.max(), gzB.max()) ** 2)
    rmin = rmin_frac * sS
    x0, y0, r0 = Vx.min() - 2 * hh, Vy.min() - 2 * hh, rmin - 2 * hh
    nxg = int(math.ceil((Vx.max() - x0) / hh)) + 4
    nyg = int(math.ceil((Vy.max() - y0) / hh)) + 4
    nrg = int(math.ceil((rmax - r0) / hh)) + 4
    Gw, Ge, Cd, Lb, Lc = _spread(vx, wx, wtx, vy, wy, wty, gzA, wgzA, gzB, wgzB, q_frac * S,
                                 gb.T, gc.T, 1.0 - omega, x0, hh, nxg, y0, hh, nyg, r0, hh, nrg, rmin, xe, ye)
    wmin = wmin_rel * np.abs(Gw).max()
    C = _grid_corners(Gw, Ge, x0, hh, y0, hh, r0, hh, xe, ye, wmin) + Cd
    gain = C[:, 1:, 1:] - C[:, :-1, 1:] - C[:, 1:, :-1] + C[:, :-1, :-1]
    info = dict(grid=(nxg, nyg, nrg), active=int((np.abs(Gw) > wmin).sum()),
                nodes=int(vx.size * vy.size * n_gz))
    return gain, Lb, Lc, info
