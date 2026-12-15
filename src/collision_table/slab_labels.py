"""Noise-free training labels for a universal slab-group collision surrogate.

Setting
-------
A slab group is the maxent density exp(lam1*vx + lam4*|v|^2) on
vx in [a, b], with vy and vz unbounded. Per unit density this is

    f(v) = N_trunc(vx; m, T on [a, b]) * N(vy; 0, T) * N(vz; 0, T),
    m = -lam1 / (2 lam4),  T = -1 / (2 lam4)  (needs lam4 < 0).

So a group is the four numbers (a, b, m, T). The mean m may lie outside
[a, b]. This is the 1-D shock's partition shape (split_axes=[0]), except that
the shock's vy/vz box is finite; at n_sigma = 4 the difference is in the
Gaussian tails.

Label
-----
For an ordered pair of unit-density groups (b, c), the label is the
cumulative-in-vx net collision rate

    C_phi(x) = E[ g^(2-2w) * ( psi_x(v', w') - psi_x(v, w) ) ],
    psi_x(v, w) = phi(v) 1{vx <= x} + phi(w) 1{wx <= x},

where v ~ f_b, w ~ f_c, the scattering is isotropic (VHS, alpha = 1), and
phi = (1, vx, |v|^2). py and pz vanish by symmetry. A target slab
[x0, x1] receives C(x1) - C(x0), so one label serves every target partition.
C(+inf) = 0 is conservation.

Matching collide(): a cell of groups with densities n_g gets the rate

    sigma_hat * ( sum_{b<c} n_b n_c C^{bc} + 1/2 sum_b n_b^2 C^{bb} ).

collide() itself works on discrete sample nodes, a finite vy/vz box and the
velocity clamp; these labels are the continuous limit.

Method (deterministic, no Monte Carlo)
--------------------------------------
1. Average over the scattering sphere in closed form. Given (v, w), the
   post-collision vx' is UNIFORM on [Vx - g/2, Vx + g/2] (Archimedes), and
   E[|v'|^2 | vx' = u] = |V|^2 + g^2/4 + 2 Vx (u - Vx). This holds at any
   omega, because omega only weights the pair; it does not move the particles.
2. Integrate out the transverse velocities. d = w_perp - v_perp is a 2-D
   Gaussian, so rho = |d|^2 is exponential with mean 2(Tb + Tc). The
   integrand depends on v_perp and w_perp only through rho, and linearly
   through E[|V_perp|^2 | d] (Gaussian conditioning).
3. What remains is a 3-D integral over (vx, wx, rho). It is piecewise smooth
   with known break surfaces: x = Vx - g/2 at vx = x + rho/(4(wx - x)), and so
   on. Every axis is split at its breaks and integrated by Gauss rules: in
   s = sqrt(rho) on finite rho segments, then Gauss-Laguerre on the tail.

Accuracy at the defaults (n=16, n_lag=24), relative to the label's scale:
disjoint boxes ~1e-9 (spectral); overlapping boxes ~1e-7, limited by the
(vx - wx, rho) -> 0 corner of g, where convergence is algebraic (~N^-4.5).
Checked against Bobylev at omega = 1 (to 1e-8, limited by the oracle's
frequency cutoff) and brute-force MC at omega = 0.5-0.81
(check_slab_labels.py, tests/test_slab_labels.py). Cost ~0.1-0.3 s per
pair per ~50 query points on one core.
"""
import math
from dataclasses import dataclass

import numpy as np
from numba import njit
from scipy import special


@dataclass(frozen=True)
class SlabGroup:
    """Unit-density slab group: vx truncated normal (m, T) on [a, b]; vy, vz ~ N(0, T)."""
    a: float
    b: float
    m: float
    T: float

    @classmethod
    def from_lam(cls, lam, a, b):
        """From maxent multipliers lam = [lam0, lam1, lam2, lam3, lam4] (lam2 = lam3 = 0)."""
        if lam[4] >= 0:
            raise ValueError('slab group needs lam4 < 0 (vy/vz are unbounded)')
        return cls(a, b, -lam[1] / (2 * lam[4]), -1.0 / (2 * lam[4]))

    @property
    def s(self):
        return np.sqrt(self.T)

    @property
    def alpha(self):
        return (self.a - self.m) / self.s

    @property
    def beta(self):
        return (self.b - self.m) / self.s

    def log_Z(self):
        """log(Phi(beta) - Phi(alpha)), stable when the box is far in a tail."""
        al, be = self.alpha, self.beta
        if al > 0:
            hi, lo = special.log_ndtr(-al), special.log_ndtr(-be)
        elif be < 0:
            hi, lo = special.log_ndtr(be), special.log_ndtr(al)
        else:
            return float(np.log(special.ndtr(be) - special.ndtr(al)))
        return float(hi + np.log1p(-np.exp(lo - hi)))

    def log_norm(self):
        """log of the vx pdf's normalizer: pdf(v) = exp(-(v-m)^2/(2T) - log_norm)."""
        return 0.5 * np.log(2 * np.pi * self.T) + self.log_Z()

    def pdf(self, v):
        v = np.asarray(v, dtype=float)
        p = np.exp(-(v - self.m) ** 2 / (2 * self.T) - self.log_norm())
        return np.where((v >= self.a) & (v <= self.b), p, 0.0)

    def vx_moments(self):
        """(E[vx], E[vx^2]) of the truncated normal (Stein identity)."""
        pa, pb = self.pdf(self.a), self.pdf(self.b)
        m1 = self.m - self.T * (pb - pa)
        m2 = self.m * m1 + self.T - self.T * (self.b * pb - self.a * pa)
        return float(m1), float(m2)

    def moments(self):
        """Unit-density moment vector [1, ux, 0, 0, E|v|^2] in the code's mu layout."""
        m1, m2 = self.vx_moments()
        return np.array([1.0, m1, 0.0, 0.0, m2 + 2 * self.T])

    def window(self):
        """Where the vx density is within e^-70 of its maximum, intersected
        with [a, b]: the integration range. Outside it the density is < 4e-31
        of the peak, so truncating there changes nothing."""
        d = max(self.a - self.m, self.m - self.b, 0.0)        # mean -> box distance
        r = np.sqrt(d * d + 140.0 * self.T)
        return max(self.a, self.m - r), min(self.b, self.m + r)

    def panel_width(self):
        """Gauss panels no wider than 3 sigma, or 10 decay lengths T/d when the
        mean is outside the box and the density falls off exponentially."""
        d = max(self.a - self.m, self.m - self.b, 0.0)
        pw = 3.0 * self.s
        if d > 0.0:
            pw = min(pw, max(10.0 * self.T / d, 0.3 * self.s))
        return pw

    def params(self):
        lo, hi = self.window()
        return np.array([lo, hi, self.m, self.T, self.log_norm(), self.panel_width()])


# ----------------------------------------------------------------- the kernel

MAX_PANELS = 64


@njit(cache=True)
def _sort_small(buf, n):
    for i in range(1, n):
        v = buf[i]
        j = i - 1
        while j >= 0 and buf[j] > v:
            buf[j + 1] = buf[j]
            j -= 1
        buf[j + 1] = v


@njit(cache=True)
def _vx_line(x, wx, rho, wt, pb, Tb, Tc, kap2, tau, cb2, p, omega_is_1,
             glx, glw, gain, loss, ix, do_gain, density=False):
    """Integrate over vx in group b's window at fixed (wx, rho) and add wt * result.
    pb, pc are SlabGroup.params(): the box entries are the integration WINDOW."""
    ab, bb, mb, _, lnb = pb[0], pb[1], pb[2], pb[3], pb[4]
    brk = np.empty(5)
    brk[0] = ab
    n = 1
    if ab < x < bb:
        brk[n] = x
        n += 1
    if wx != x:
        vs = x + rho / (4.0 * (wx - x))
        if ab < vs < bb:
            brk[n] = vs
            n += 1
    if ab < wx < bb:
        # g = sqrt(D^2 + rho), and so g^(2-2w) and the gain's 1/g, are not
        # smooth at D = 0 when rho is small
        brk[n] = wx
        n += 1
    brk[n] = bb
    n += 1
    _sort_small(brk, n)
    trans = 2.0 * tau
    pw = pb[5]
    for sgi in range(n - 1):
      seg_lo = brk[sgi]
      seg_len = brk[sgi + 1] - seg_lo
      if seg_len <= 0.0:
          continue
      npan = min(int(np.ceil(seg_len / pw)), MAX_PANELS)
      h = 0.5 * seg_len / npan
      for ip in range(npan):
        mid = seg_lo + (2 * ip + 1) * h
        for k in range(glx.size):
            vx = mid + h * glx[k]
            dv = vx - mb
            w = wt * h * glw[k] * np.exp(-dv * dv / (2.0 * Tb) - lnb)
            D = vx - wx
            g2 = D * D + rho
            if not omega_is_1:
                w *= g2 ** p
            if density:
                # d/dx of the cumulative gain: nonzero only for L < x < R
                g = np.sqrt(g2)
                Vx = 0.5 * (vx + wx)
                if abs(x - Vx) < 0.5 * g:
                    V2 = Vx * Vx + kap2 * rho + trans
                    A = V2 + 0.25 * g2 - 2.0 * Vx * Vx
                    gain[0, ix] += w * 2.0 / g
                    gain[1, ix] += w * 2.0 * x / g
                    gain[2, ix] += w * (2.0 / g) * (A + 2.0 * Vx * x)
                continue
            if vx <= x:
                loss[0, ix] += w
                loss[1, ix] += w * vx
                loss[2, ix] += w * (vx * vx + cb2 * rho + trans)
            if do_gain:
                g = np.sqrt(g2)
                Vx = 0.5 * (vx + wx)
                L = Vx - 0.5 * g
                R = Vx + 0.5 * g
                V2 = Vx * Vx + kap2 * rho + trans
                if x >= R:
                    gain[0, ix] += 2.0 * w
                    gain[1, ix] += 2.0 * w * Vx
                    gain[2, ix] += w * (2.0 * V2 + 0.5 * g2)
                elif x > L:
                    xl = x - L
                    sq = x * x - L * L
                    A = V2 + 0.25 * g2 - 2.0 * Vx * Vx
                    gain[0, ix] += w * 2.0 * xl / g
                    gain[1, ix] += w * sq / g
                    gain[2, ix] += w * (2.0 / g) * (A * xl + Vx * sq)


@njit(cache=True)
def _core(pb, pc, omega, xq, glx, glw, lgx, lgw, do_gain, density=False):
    """gain (3, Nx) and loss of the b-particle (3, Nx) for the ordered pair (b, c)."""
    ab, bb, Tb = pb[0], pb[1], pb[3]
    ac, bc, mc, Tc, lnc, pwc = pc[0], pc[1], pc[2], pc[3], pc[4], pc[5]
    S = Tb + Tc
    kap = (Tc - Tb) / (2.0 * S)
    kap2 = kap * kap
    tau = Tb * Tc / S
    cb = Tb / S
    cb2 = cb * cb
    p = 1.0 - omega
    omega_is_1 = omega == 1.0
    Nx = xq.size
    gain = np.zeros((3, Nx))
    loss = np.zeros((3, Nx))
    rb = np.empty(5)
    wb = np.empty(5)
    rho_cut = 80.0 * S            # exp(-40): beyond it a break cannot matter
    rho_tail = 8.0 * S            # Laguerre takes over at >= 4 e-folds
    for ix in range(Nx):
        x = xq[ix]
        # rho breaks: where a wx break (below) crosses a wx box edge
        nr = 0
        for eb in (ab, bb):
            for ec in (ac, bc):
                r = 4.0 * (ec - x) * (eb - x)
                if 0.0 < r < rho_cut:
                    rb[nr] = r
                    nr += 1
        rb[nr] = rho_tail
        nr += 1
        _sort_small(rb, nr)
        # Finite segments are integrated in s = sqrt(rho): the integrand has
        # sqrt(rho)-type terms at rho -> 0 (from g = sqrt(D^2 + rho) after the
        # vx integral), which a Gauss rule in rho converges on only slowly.
        for seg in range(nr + 1):
            lo = 0.0 if seg == 0 else rb[seg - 1]
            last = seg == nr
            nn = lgx.size if last else glx.size
            for kr in range(nn):
                if last:
                    rho = lo + 2.0 * S * lgx[kr]
                    wr = lgw[kr] * np.exp(-lo / (2.0 * S))
                else:
                    s0 = np.sqrt(lo)
                    hs = 0.5 * (np.sqrt(rb[seg]) - s0)
                    if hs <= 0.0:
                        break
                    sv = s0 + hs * (1.0 + glx[kr])
                    rho = sv * sv
                    wr = hs * glw[kr] * 2.0 * sv * np.exp(-rho / (2.0 * S)) / (2.0 * S)
                # wx breaks: wx = x, and where the vx break crosses a vx box edge
                wb[0] = ac
                nw = 1
                if ac < x < bc:
                    wb[nw] = x
                    nw += 1
                for eb in (ab, bb):
                    if eb != x:
                        ws = x + rho / (4.0 * (eb - x))
                        if ac < ws < bc:
                            wb[nw] = ws
                            nw += 1
                wb[nw] = bc
                nw += 1
                _sort_small(wb, nw)
                for sgw in range(nw - 1):
                  wseg = wb[sgw + 1] - wb[sgw]
                  if wseg <= 0.0:
                      continue
                  npw = min(int(np.ceil(wseg / pwc)), MAX_PANELS)
                  hw = 0.5 * wseg / npw
                  for ipw in range(npw):
                    mw = wb[sgw] + (2 * ipw + 1) * hw
                    for kw in range(glx.size):
                        wx = mw + hw * glx[kw]
                        dw = wx - mc
                        wt = wr * hw * glw[kw] * np.exp(-dw * dw / (2.0 * Tc) - lnc)
                        _vx_line(x, wx, rho, wt, pb, Tb, Tc, kap2, tau, cb2, p,
                                 omega_is_1, glx, glw, gain, loss, ix, do_gain, density)
    return gain, loss


_RULES = {}


def _rules(n, n_lag):
    key = (n, n_lag)
    if key not in _RULES:
        glx, glw = np.polynomial.legendre.leggauss(n)
        lgx, lgw = np.polynomial.laguerre.laggauss(n_lag)
        _RULES[key] = (glx, glw, lgx, lgw)
    return _RULES[key]


def pair_labels(gb, gc, omega, xq, n=16, n_lag=24, check_symmetry=False):
    """Cumulative collision rates for the ordered unit-density pair (gb, gc).

    Returns a dict of (3, Nx) arrays over phi = (1, vx, |v|^2):
      gain  - E[g^(2-2w) psi_x(v', w')]
      loss  - E[g^(2-2w) psi_x(v, w)]   (both particles)
      net   - gain - loss   (the label; -> 0 as x -> +inf)
    n is the Gauss-Legendre order per segment (vx, wx, finite rho segments);
    n_lag the Gauss-Laguerre order of the rho tail. With check_symmetry the
    gain is also computed with b and c swapped (it must agree) and returned as
    'gain_swapped'.
    """
    xq = np.ascontiguousarray(xq, dtype=float)
    glx, glw, lgx, lgw = _rules(n, n_lag)
    pb, pc = gb.params(), gc.params()
    gain, loss_b = _core(pb, pc, float(omega), xq, glx, glw, lgx, lgw, True)
    gain_sw, loss_c = _core(pc, pb, float(omega), xq, glx, glw, lgx, lgw, check_symmetry)
    out = {'gain': gain, 'loss': loss_b + loss_c}
    out['net'] = out['gain'] - out['loss']
    if check_symmetry:
        out['gain_swapped'] = gain_sw
    return out


def pair_totals(gb, gc, omega, n=16, n_lag=24):
    """Total loss (= total gain) of each phi: the collision frequency and its
    moment-weighted versions, i.e. the labels' scale. Shape (3,)."""
    big = max(gb.b, gc.b) + 60.0 * np.sqrt(max(gb.T, gc.T)) + 10.0
    return pair_labels(gb, gc, omega, np.array([big]), n, n_lag)['loss'][:, 0]


def pair_gain_density(gb, gc, omega, xq, n=16, n_lag=24):
    """Gain DENSITY in vx' of the unit-density pair (gb, gc), both particles:
    (3, Nx) over phi = (1, vx, |v|^2), the x-derivative of pair_labels' gain.

        d0(x) = E[g^(2-2w) * 2/g * 1{|x - Vx| < g/2}]      (vx' density)
        d1(x) = x d0(x)                                      exactly
        d2(x) = (x^2 + t(x)) d0(x),  t(x) = E[|v'_perp|^2 | vx' = x]

    It uses the same break surfaces as the cumulative label (x = Vx -+ g/2),
    across which the density jumps, so the accuracy is the same."""
    xq = np.ascontiguousarray(xq, dtype=float)
    glx, glw, lgx, lgw = _rules(n, n_lag)
    pb, pc = gb.params(), gc.params()
    # the pair integrand is symmetric in which particle lands at x (the
    # gain counts both), so one ordered pass gives the full density
    d, _ = _core(pb, pc, float(omega), xq, glx, glw, lgx, lgw, True, True)
    return d


# ------------------------------------------------------- loss-only fast path
#
# The loss of group b in pair (b, c) is E[g^(2p) phi(v)], p = 1 - omega: it
# needs only the total cross section, no scattering angle and no target
# partition. With rho = |d|^2 ~ Exp(mean lam), lam = 2(Tb + Tc), and
# z = D^2 / lam, D = vx - wx,
#
#     E_rho[(D^2 + rho)^p]       = lam^p     J0(z),  J0 = e^z Gamma(p+1, z)
#     E_rho[rho (D^2 + rho)^p]   = lam^(p+1) J1(z),  J1 = (p+1-z) J0 + z^(p+1)
#
# so the transverse integral is closed form and a 2-D (vx, wx) Gauss rule is
# left. E[|v_perp|^2 | d] = cb^2 rho + 2 tau (cb = Tb/S), and c's loss uses
# cc = Tc/S, so one pass gives both particles.

@njit(cache=True)
def _egamma(a, z):
    """e^z Gamma(a, z) for a in [1, 3), z >= 0, without overflow."""
    if z < a + 1.0:
        # series for the lower function: e^z gamma(a, z) = z^a sum z^k/(a)_(k+1)
        term = 1.0 / a
        s = term
        ap = a
        for _ in range(200):
            ap += 1.0
            term *= z / ap
            s += term
            if term < 1e-17 * s:
                break
        return np.exp(z) * math.gamma(a) - z ** a * s
    # continued fraction (modified Lentz): Gamma(a, z) = e^-z z^a h
    tiny = 1e-300
    b = z + 1.0 - a
    c = 1.0 / tiny
    d = 1.0 / b
    h = d
    for i in range(1, 300):
        an = -i * (i - a)
        b += 2.0
        d = an * d + b
        if abs(d) < tiny:
            d = tiny
        c = b + an / c
        if abs(c) < tiny:
            c = tiny
        d = 1.0 / d
        dl = d * c
        h *= dl
        if abs(dl - 1.0) < 1e-16:
            break
    return z ** a * h


@njit(cache=True)
def _J01(p, z):
    """(J0, J1)(z) = int_0^inf t^k (z + t)^p e^-t dt, k = 0, 1."""
    if z > 50.0:
        # asymptotic: z^p sum_k (p)_k falling * (1, k+1) / z^k
        ff = 1.0
        s0 = 1.0
        s1 = 1.0
        for k in range(1, 25):
            ff *= (p - k + 1.0) / z
            s0 += ff
            s1 += (k + 1.0) * ff
            if abs(ff) * (k + 1.0) < 1e-17:
                break
        zp = z ** p
        return zp * s0, zp * s1
    J0 = _egamma(p + 1.0, z)
    return J0, (p + 1.0 - z) * J0 + z ** (p + 1.0)


@njit(cache=True)
def _loss_core(pb, pc, omega, glx, glw):
    """Total loss (3,) of each particle of the ordered pair (b, c)."""
    ab, bb, mb, Tb, lnb, pwb = pb[0], pb[1], pb[2], pb[3], pb[4], pb[5]
    ac, bc, mc, Tc, lnc, pwc = pc[0], pc[1], pc[2], pc[3], pc[4], pc[5]
    S = Tb + Tc
    lam = 2.0 * S
    p = 1.0 - omega
    lp = lam ** p
    lp1 = lp * lam
    cb2 = (Tb / S) ** 2
    cc2 = (Tc / S) ** 2
    trans = 2.0 * Tb * Tc / S
    Lb = np.zeros(3)
    Lc = np.zeros(3)
    brk = np.empty(3)
    # wx segments, split where wx crosses b's window edges: there the vx = wx
    # kink enters or leaves the vx range, so the vx-integrated function of wx
    # has a kink
    wb = np.empty(4)
    wb[0] = ac
    nw = 1
    for eb in (ab, bb):
        if ac < eb < bc:
            wb[nw] = eb
            nw += 1
    wb[nw] = bc
    nw += 1
    for sgw in range(nw - 1):
      wseg = wb[sgw + 1] - wb[sgw]
      if wseg <= 0.0:
          continue
      npw = min(int(np.ceil(wseg / pwc)), MAX_PANELS)
      hw = 0.5 * wseg / npw
      for ipw in range(npw):
        mw = wb[sgw] + (2 * ipw + 1) * hw
        for kw in range(glx.size):
            wx = mw + hw * glx[kw]
            dw = wx - mc
            ww = hw * glw[kw] * np.exp(-dw * dw / (2.0 * Tc) - lnc)
            # vx segments, split at vx = wx where g^(2p) is not smooth
            brk[0] = ab
            n = 1
            if ab < wx < bb:
                brk[n] = wx
                n += 1
            brk[n] = bb
            n += 1
            for sg in range(n - 1):
                seg = brk[sg + 1] - brk[sg]
                if seg <= 0.0:
                    continue
                npb = min(int(np.ceil(seg / pwb)), MAX_PANELS)
                h = 0.5 * seg / npb
                for ip in range(npb):
                    mid = brk[sg] + (2 * ip + 1) * h
                    for k in range(glx.size):
                        vx = mid + h * glx[k]
                        dv = vx - mb
                        w = ww * h * glw[k] * np.exp(-dv * dv / (2.0 * Tb) - lnb)
                        D = vx - wx
                        J0, J1 = _J01(p, D * D / lam)
                        k0 = w * lp * J0
                        k1 = w * lp1 * J1
                        Lb[0] += k0
                        Lb[1] += k0 * vx
                        Lb[2] += k0 * (vx * vx + trans) + k1 * cb2
                        Lc[0] += k0
                        Lc[1] += k0 * wx
                        Lc[2] += k0 * (wx * wx + trans) + k1 * cc2
    return Lb, Lc


# ---- 1-D reduction: integrate over D = vx - wx only
#
# At fixed D, f_b(vx) f_c(vx - D) is ONE Gaussian in vx, mean
# mu(D) = (mb Tc + (D + mc) Tb) / S, variance tau = Tb Tc / S, times
# exp(-(D - (mb - mc))^2 / (2S)), on vx in [max(ab, ac + D), min(bb, bc + D)].
# Its 0th-2nd moments are closed form (erf). Everything is kept in logs, so a
# box far in its group's tail does not overflow. J0, J1 come from a cubic
# Hermite table in t = log z on [log ZTAB_LO, log ZTAB_HI] (exact derivatives),
# with the exact _J01 outside it.

LOG_SQRT_2PI = 0.5 * math.log(2.0 * math.pi)
ZTAB_LO, ZTAB_HI, ZTAB_H = 1e-6, 50.0, 0.01


@njit(cache=True)
def _log_ndtr(x):
    """log Phi(x), accurate in both tails."""
    if x > 3.0:
        return math.log1p(-0.5 * math.erfc(x / math.sqrt(2.0)))
    if x > -37.0:
        return math.log(0.5 * math.erfc(-x / math.sqrt(2.0)))
    # asymptotic: Phi(x) = phi(x)/(-x) * sum_k (-1)^k (2k-1)!! / x^(2k)
    x2 = x * x
    s = 1.0
    t = 1.0
    for k in range(1, 8):
        t *= -(2.0 * k - 1.0) / x2
        s += t
    return -0.5 * x2 - LOG_SQRT_2PI - math.log(-x) + math.log(s)


@njit(cache=True)
def _log_diff_ndtr(a, b):
    """log(Phi(b) - Phi(a)) for a < b."""
    if a > 0.0:                      # reflect into the lower tail
        a, b = -b, -a
    if b <= 0.0:
        lb = _log_ndtr(b)
        return lb + math.log1p(-math.exp(_log_ndtr(a) - lb))
    # a <= 0 < b: 1 - Phi(-b) - Phi(a), no cancellation
    return math.log1p(-0.5 * math.erfc(b / math.sqrt(2.0))
                      - 0.5 * math.erfc(-a / math.sqrt(2.0)))


_JTAB = {}


def _j_table(p):
    """Table rows (t, log J0, d/dt, log J1, d/dt) on the uniform t grid."""
    if p not in _JTAB:
        t = np.arange(math.log(ZTAB_LO), math.log(ZTAB_HI) + 2 * ZTAB_H, ZTAB_H)
        z = np.exp(t)
        J = np.array([_J01(p, zz) for zz in z])
        J0, J1 = J[:, 0], J[:, 1]
        zp = z ** p
        d0 = z * (J0 - zp) / J0                       # dJ0/dz = J0 - z^p
        d1 = z * ((p - z) * J0 + z * zp) / J1         # dJ1/dz = (p - z) J0 + z^(p+1)
        _JTAB[p] = np.ascontiguousarray(np.stack([np.log(J0), d0, np.log(J1), d1]))
    return _JTAB[p]


@njit(cache=True)
def _J01_tab(p, z, tab):
    if z < ZTAB_LO or z >= ZTAB_HI:
        return _J01(p, z)
    u = (math.log(z) - math.log(ZTAB_LO)) / ZTAB_H
    i = int(u)
    s = u - i
    s2 = s * s
    s3 = s2 * s
    h00 = 2 * s3 - 3 * s2 + 1
    h10 = s3 - 2 * s2 + s
    h01 = -2 * s3 + 3 * s2
    h11 = s3 - s2
    l0 = h00 * tab[0, i] + h01 * tab[0, i + 1] + ZTAB_H * (h10 * tab[1, i] + h11 * tab[1, i + 1])
    l1 = h00 * tab[2, i] + h01 * tab[2, i + 1] + ZTAB_H * (h10 * tab[3, i] + h11 * tab[3, i + 1])
    return math.exp(l0), math.exp(l1)


@njit(cache=True)
def _loss_panel(D0, D1, glx, glw, ab, bb, ac, bc, mb, mc, Tb, Tc, S, lam, p,
                lp, lp1, cb2, cc2, tau, sig, trans, dm, lconst, tab, Lb, Lc):
    """Gauss-Legendre over one D panel [D0, D1], added into Lb, Lc."""
    h = 0.5 * (D1 - D0)
    mid = 0.5 * (D0 + D1)
    for k in range(glx.size):
        D = mid + h * glx[k]
        lo = max(ab, ac + D)
        hi = min(bb, bc + D)
        # a vx interval of width ~eps contributes ~eps, but its log Z can
        # round to -inf and turn the moments into 0 * inf
        if hi - lo <= 1e-12 * sig:
            continue
        mu = (mb * Tc + (D + mc) * Tb) / S
        al = (lo - mu) / sig
        be = (hi - mu) / sig
        lz = _log_diff_ndtr(al, be)
        ra = math.exp(-0.5 * al * al - LOG_SQRT_2PI - lz)
        rb = math.exp(-0.5 * be * be - LOG_SQRT_2PI - lz)
        c1 = sig * (ra - rb)                       # E[vx] - mu
        v2 = tau * (1.0 + al * ra - be * rb)       # E[(vx - mu)^2]
        dd = D - dm
        wgt = h * glw[k] * math.exp(lconst + lz - dd * dd / (2.0 * S))
        J0, J1 = _J01_tab(p, D * D / lam, tab)
        k0 = wgt * lp * J0
        k1 = wgt * lp1 * J1
        Lb[0] += k0
        Lb[1] += k0 * (mu + c1)
        Lb[2] += k0 * (mu * mu + 2.0 * mu * c1 + v2 + trans) + k1 * cb2
        mw = mu - D                                # wx = vx - D
        Lc[0] += k0
        Lc[1] += k0 * (mw + c1)
        Lc[2] += k0 * (mw * mw + 2.0 * mw * c1 + v2 + trans) + k1 * cc2


@njit(cache=True)
def _loss_core_1d(pb, pc, omega, glx, glw, tab):
    """Same result as _loss_core, by a 1-D Gauss rule in D.

    Panels: sharp features in D (width ~ sqrt of the colder group's T) sit at
    known points -- where a box edge sweeps past the other group's peak
    (D = mb - ac, mb - bc, ab - mc, bb - mc), where the vx limits switch
    (ab - ac, bb - bc), and D = 0 (the |D|^(2p+2) term of J0). Panels start
    fine (hf) at every break and double away from it, up to hc."""
    ab, bb, mb, Tb, lnb, pwb = pb[0], pb[1], pb[2], pb[3], pb[4], pb[5]
    ac, bc, mc, Tc, lnc, pwc = pc[0], pc[1], pc[2], pc[3], pc[4], pc[5]
    S = Tb + Tc
    lam = 2.0 * S
    p = 1.0 - omega
    lp = lam ** p
    lp1 = lp * lam
    cb2 = (Tb / S) ** 2
    cc2 = (Tc / S) ** 2
    tau = Tb * Tc / S
    sig = math.sqrt(tau)
    trans = 2.0 * tau
    dm = mb - mc
    lconst = -lnb - lnc + LOG_SQRT_2PI + math.log(sig)
    hf = min(3.0 * sig, pwb, pwc)
    hc = max(hf, min(3.0 * math.sqrt(S), max(pwb, pwc)))
    Dlo, Dhi = ab - bc, bb - ac
    brk = np.empty(10)
    brk[0] = Dlo
    n = 1
    for d in (0.0, ab - ac, bb - bc, mb - ac, mb - bc, ab - mc, bb - mc):
        if Dlo < d < Dhi:
            brk[n] = d
            n += 1
    brk[n] = Dhi
    n += 1
    _sort_small(brk, n)
    Lb = np.zeros(3)
    Lc = np.zeros(3)
    for sg in range(n - 1):
        xl, xr = brk[sg], brk[sg + 1]
        wl = hf
        wr = hf
        while xr - xl > 0.0:
            if xr - xl <= wl + wr:
                if xr - xl > max(wl, wr):          # keep panels <= the graded width
                    xm = 0.5 * (xl + xr)
                    _loss_panel(xl, xm, glx, glw, ab, bb, ac, bc, mb, mc, Tb, Tc, S, lam, p,
                                lp, lp1, cb2, cc2, tau, sig, trans, dm, lconst, tab, Lb, Lc)
                    _loss_panel(xm, xr, glx, glw, ab, bb, ac, bc, mb, mc, Tb, Tc, S, lam, p,
                                lp, lp1, cb2, cc2, tau, sig, trans, dm, lconst, tab, Lb, Lc)
                else:
                    _loss_panel(xl, xr, glx, glw, ab, bb, ac, bc, mb, mc, Tb, Tc, S, lam, p,
                                lp, lp1, cb2, cc2, tau, sig, trans, dm, lconst, tab, Lb, Lc)
                break
            _loss_panel(xl, xl + wl, glx, glw, ab, bb, ac, bc, mb, mc, Tb, Tc, S, lam, p,
                        lp, lp1, cb2, cc2, tau, sig, trans, dm, lconst, tab, Lb, Lc)
            _loss_panel(xr - wr, xr, glx, glw, ab, bb, ac, bc, mb, mc, Tb, Tc, S, lam, p,
                        lp, lp1, cb2, cc2, tau, sig, trans, dm, lconst, tab, Lb, Lc)
            xl += wl
            xr -= wr
            wl = min(2.0 * wl, hc)
            wr = min(2.0 * wr, hc)
    return Lb, Lc


@njit(cache=True)
def _params_nb(a, b, m, T):
    """SlabGroup.params() in numba: (window lo, hi, m, T, log_norm, panel_width)."""
    s = math.sqrt(T)
    d = max(a - m, m - b, 0.0)
    r = math.sqrt(d * d + 140.0 * T)
    lnorm = LOG_SQRT_2PI + math.log(s) + _log_diff_ndtr((a - m) / s, (b - m) / s)
    pw = 3.0 * s
    if d > 0.0:
        pw = min(pw, max(10.0 * T / d, 0.3 * s))
    out = np.empty(6)
    out[0] = max(a, m - r)
    out[1] = min(b, m + r)
    out[2] = m
    out[3] = T
    out[4] = lnorm
    out[5] = pw
    return out


@njit(cache=True)
def _batch_loss(a, b, m, T, pair_b, pair_c, omega, glx, glw, tab):
    P = np.empty((a.size, 6))
    for g in range(a.size):
        P[g] = _params_nb(a[g], b[g], m[g], T[g])
    Lb = np.empty((pair_b.size, 3))
    Lc = np.empty((pair_b.size, 3))
    for k in range(pair_b.size):
        lb, lc = _loss_core_1d(P[pair_b[k]], P[pair_c[k]], omega, glx, glw, tab)
        Lb[k] = lb
        Lc[k] = lc
    return Lb, Lc


def batch_loss(a, b, m, T, pair_b, pair_c, omega, n=8):
    """pair_loss for many pairs of slab groups given as arrays (a, b, m, T),
    in one numba call: returns (Lb, Lc), each (n_pairs, 3)."""
    a, b, m, T = (np.ascontiguousarray(x, dtype=float) for x in (a, b, m, T))
    pair_b = np.ascontiguousarray(pair_b, dtype=np.int64)
    pair_c = np.ascontiguousarray(pair_c, dtype=np.int64)
    if omega == 1.0:
        mom = np.array([SlabGroup(*g).moments()[[0, 1, 4]] for g in zip(a, b, m, T)])
        return mom[pair_b], mom[pair_c]
    glx, glw = _rules(n, 1)[:2]
    return _batch_loss(a, b, m, T, pair_b, pair_c, float(omega), glx, glw,
                       _j_table(1.0 - float(omega)))


def pair_loss(gb, gc, omega, n=8, method='1d'):
    """Total loss rates (L_b, L_c), each (3,) over phi = (1, vx, |v|^2), of the
    two particles of the unit-density pair (gb, gc): L_b = E[g^(2-2w) phi(v)].

    Unlike pair_labels this needs no scattering model (only the total cross
    section enters) and no target partition. At omega = 1 it is closed form,
    the groups' own moments. Otherwise the transverse integral is closed form
    (incomplete gamma), and method '1d' (default) also does the vx integral
    in closed form at fixed D = vx - wx, leaving a 1-D Gauss rule; '2d' is the
    (vx, wx) Gauss rule, kept as a cross-check (use n=16 for it). For a self
    pair the cell rate takes the usual 1/2."""
    if omega == 1.0:
        mb, mc = gb.moments(), gc.moments()
        return mb[[0, 1, 4]], mc[[0, 1, 4]]
    glx, glw = _rules(n, 1)[:2]
    if method == '2d':
        return _loss_core(gb.params(), gc.params(), float(omega), glx, glw)
    return _loss_core_1d(gb.params(), gc.params(), float(omega), glx, glw,
                         _j_table(1.0 - float(omega)))


# ------------------------------------------- gain density, transverse closed form
#
# A collision puts a particle at vx' = x iff g > 2|x - Vx|, i.e.
# rho > rho0 = 4 (x - vx)(x - wx). So rho0 = 0 when x lies between vx and wx
# (every such collision covers x), and the rho integral of the density kernel
# 2 g^(2p-1) is closed form:
#
#   E_rho[g^(2p-1) 1{rho > rho0}]     = e^(-rho0/lam) lam^(p-1/2) H0(z0)
#   E_rho[rho g^(2p-1) 1{rho > rho0}] = e^(-rho0/lam) lam^(p-1/2) (rho0 H0 + lam H1)
#
# with z0 = (D^2 + rho0)/lam = 4 (x - Vx)^2 / lam (or D^2/lam when rho0 = 0)
# and (H0, H1) = _J01 at exponent p - 1/2. The far tail is the exact factor
# e^(-rho0/lam), so the density keeps its RELATIVE accuracy at any distance.
# Left: a 2-D (vx, wx) Gauss rule, broken at vx = x and wx = x.

@njit(cache=True)
def _dens_panel_axis(lo, hi, x, pw, out, nmax):
    """Panel edges on [lo, hi]: split at x, then geometrically graded toward x
    (the kernel has a |.|^(2p+1)-type corner at vx = wx = x), panels <= pw."""
    n = 0
    out[n] = lo
    n += 1
    segs_lo = np.empty(2)
    segs_hi = np.empty(2)
    ns = 0
    if lo < x < hi:
        segs_lo[0] = lo; segs_hi[0] = x
        segs_lo[1] = x; segs_hi[1] = hi
        ns = 2
    else:
        segs_lo[0] = lo; segs_hi[0] = hi
        ns = 1
    for s in range(ns):
        a = segs_lo[s]
        b = segs_hi[s]
        toward_hi = (b == x) and ns == 2
        toward_lo = (a == x) and ns == 2
        L = b - a
        # graded part near x: widths h0, 2 h0, 4 h0, ... from the x end
        edges = np.empty(nmax)
        m = 0
        if toward_hi or toward_lo:
            h = min(pw, L) / 64.0
            pos = 0.0
            while pos + h < L and m < nmax - 2:
                pos += h
                edges[m] = pos
                m += 1
                h = min(2.0 * h, pw)
        else:
            pos = 0.0
            k = int(np.ceil(L / pw))
            for i in range(1, k):
                edges[m] = i * L / k
                m += 1
        for i in range(m):
            d = edges[i]
            out[n] = (b - d) if toward_hi else (a + d)
            n += 1
        out[n] = b
        n += 1
    # sort (graded-toward-hi edges were appended in decreasing order)
    _sort_small(out, n)
    return n


@njit(cache=True)
def _dens_core(pb, pc, omega, xq, glx, glw, tab):
    ab, bb, mb, Tb, lnb, pwb = pb[0], pb[1], pb[2], pb[3], pb[4], pb[5]
    ac, bc, mc, Tc, lnc, pwc = pc[0], pc[1], pc[2], pc[3], pc[4], pc[5]
    S = Tb + Tc
    lam = 2.0 * S
    p = 1.0 - omega
    q = p - 0.5
    lq = lam ** q
    kap = (Tc - Tb) / (2.0 * S)
    c1 = kap * kap + 0.25
    trans = 2.0 * Tb * Tc / S
    Nx = xq.size
    out = np.zeros((3, Nx))
    eb = np.empty(256)
    ec = np.empty(256)
    for ix in range(Nx):
        x = xq[ix]
        nb = _dens_panel_axis(ab, bb, x, pwb, eb, 128)
        nc = _dens_panel_axis(ac, bc, x, pwc, ec, 128)
        d0 = 0.0
        d2 = 0.0
        for jc in range(nc - 1):
            hw = 0.5 * (ec[jc + 1] - ec[jc])
            if hw <= 0.0:
                continue
            mw = 0.5 * (ec[jc + 1] + ec[jc])
            for kw in range(glx.size):
                wx = mw + hw * glx[kw]
                dw = wx - mc
                ww = hw * glw[kw] * math.exp(-dw * dw / (2.0 * Tc) - lnc)
                for jb in range(nb - 1):
                    h = 0.5 * (eb[jb + 1] - eb[jb])
                    if h <= 0.0:
                        continue
                    mid = 0.5 * (eb[jb + 1] + eb[jb])
                    for k in range(glx.size):
                        vx = mid + h * glx[k]
                        dv = vx - mb
                        w = ww * h * glw[k] * math.exp(-dv * dv / (2.0 * Tb) - lnb)
                        D = vx - wx
                        Vx = 0.5 * (vx + wx)
                        r0 = 4.0 * (x - vx) * (x - wx)
                        if r0 > 0.0:
                            ef = math.exp(-r0 / lam)
                            z0 = 4.0 * (x - Vx) * (x - Vx) / lam
                        else:
                            r0 = 0.0
                            ef = 1.0
                            z0 = D * D / lam
                        if ef == 0.0:
                            continue
                        H0, H1 = _J01_tab(q, z0, tab)
                        base = 2.0 * w * ef * lq
                        d0 += base * H0
                        c0 = trans - Vx * Vx + 2.0 * Vx * x + 0.25 * D * D
                        d2 += base * ((c0 + c1 * r0) * H0 + c1 * lam * H1)
        out[0, ix] = d0
        out[1, ix] = x * d0
        out[2, ix] = d2
    return out


def pair_gain_density_2d(gb, gc, omega, xq, n=16):
    """pair_gain_density with the transverse integral in closed form: a 2-D
    rule, exact relative accuracy in the far tails, much cheaper."""
    xq = np.ascontiguousarray(xq, dtype=float)
    glx, glw = _rules(n, 1)[:2]
    return _dens_core(gb.params(), gc.params(), float(omega), xq, glx, glw,
                      _j_table(1.0 - float(omega) - 0.5))
