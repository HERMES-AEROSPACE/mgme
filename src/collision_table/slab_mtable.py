"""Exact pair losses of a Maxwellian's slab pairs by 2-D table interpolation.

The slab_delta (Delta) model needs, for every cell, the losses of all pairs of
slabs of the cell Maxwellian M = N(u, T) cut at the slab edges. Two slabs of
the SAME Maxwellian have a pair kernel that depends only on D = vx - wx, so in
units xi = (v - u) / sqrt(T) the unit-density loss of slab b against slab c is

    l_b = [ int_{b} int_{c} N(x) N(y) g(x, x - y) dy dx ] / (Z_b Z_c),
    g = (K0, x K0, (x^2 + 1) K0 + K1 / 4),   K0 = 4^p J0(D^2/4), K1 = 4^(p+1) J1(D^2/4)

(p = 1 - omega; the slab_labels._loss_core_1d integrand at T = 1, u = 0). A
box integral is four corner values of a quarter-plane function

    H_pp(x0, y0) = int_{x0}^inf int_{y0}^inf ...,   H_pm(x0, y0) = int_{x0}^inf int_{-inf}^{y0} ...

and the two other orientations follow by reflection (x, y) -> (-x, -y), which
flips the sign of the first moment. Each axis uses its TAIL-SIDE form (right
form R(a) - R(b) for a slab right of 0, left form for a slab left of 0), so a
light tail slab is not a difference of two O(1) numbers. A slab of the other
particle is the same function with the slabs swapped (the kernel is even in D).

Physical units: L0 = T^p l0, L1 = T^p (u l0 + sqrt(T) l1),
L2 = T^p (u^2 l0 + 2 u sqrt(T) l1 + T l2).

Stored: log H0, H1/H0, H2/H0 (all smooth) as interpolating bicubic B-splines
on a uniform grid over [-XLIM, XLIM]^2. Outside it, a corner beyond the far
side of its quarter-plane contributes 0 and one beyond the near side is
clamped (both errors ~ exp(-XLIM^2 / 2)). Built from _loss_core_1d at Gauss
order 16, one table per omega, cached in results/.

Accuracy (h = 0.05, XLIM = 10, omega 0.7): median 8e-10, p99 1.4e-7, max 1.8e-6
of own loss on 2825 slab pairs of random Maxwellian partitions; the max is a
0.06-sigma self pair (corner cancellation). The f pairs' Gauss-6 loss is ~5e-6.

    python -m src.collision_table.slab_mtable build --omega 0.7
    python -m src.collision_table.slab_mtable check --omega 0.7
"""
import argparse
import math
import os
import time

import numpy as np
from numba import njit

from . import slab_gain_nn as G
from .slab_labels import _j_table, _log_diff_ndtr, _loss_core_1d, _params_nb, _rules

XLIM = 10.0
H_DEFAULT = 0.05
E_OPEN = 40.0                                   # the open side of a quarter-plane, in sigma


def _path(omega, h):
    return os.path.join(G.RES, f'slab_mtable_w{omega:g}_h{h:g}.npz')


# ------------------------------------------------------------------ build

def _quarter(x0, y0, sx, sy, omega, glx, glw, tab):
    """Unnormalised quarter-plane integral (3 moments of the x particle)."""
    xa, xb = (x0, E_OPEN) if sx > 0 else (-E_OPEN, x0)
    ya, yb = (y0, E_OPEN) if sy > 0 else (-E_OPEN, y0)
    lb, _ = _loss_core_1d(_params_nb(xa, xb, 0.0, 1.0), _params_nb(ya, yb, 0.0, 1.0), omega, glx, glw, tab)
    return lb * math.exp(_log_diff_ndtr(xa, xb) + _log_diff_ndtr(ya, yb))


def _row(x0, ys, sx, sy, omega):
    glx, glw = _rules(16, 1)[:2]
    tab = _j_table(1.0 - omega)
    return np.array([_quarter(x0, y, sx, sy, omega, glx, glw, tab) for y in ys])


def build(omega, h=H_DEFAULT, n_jobs=48):
    from joblib import Parallel, delayed
    from scipy.interpolate import RectBivariateSpline
    g = np.round(np.arange(-XLIM, XLIM + h / 2, h), 12)
    t0 = time.perf_counter()
    coef = []
    tx = None
    for sx, sy in ((1, 1), (1, -1)):
        F = np.array(Parallel(n_jobs=n_jobs)(delayed(_row)(x, g, sx, sy, omega) for x in g))
        for a in (np.log(F[..., 0]), F[..., 1] / F[..., 0], F[..., 2] / F[..., 0]):
            sp = RectBivariateSpline(g, g, a, kx=3, ky=3, s=0)
            tx_, ty_, c = sp.tck
            assert np.array_equal(tx_, ty_)
            tx = tx_
            coef.append(c.reshape(tx.size - 4, tx.size - 4))
    np.savez(_path(omega, h), t=tx, c=np.array(coef), omega=omega, h=h, xlim=XLIM)
    print(f'mtable omega={omega} h={h}: {g.size}^2 grid, built in {time.perf_counter() - t0:.0f} s -> {_path(omega, h)}')


class MTable:
    """Knots t (uniform interior) and coefficients c (6, n, n): pp0, pp1, pp2, pm0, pm1, pm2."""

    def __init__(self, omega, h=H_DEFAULT):
        path = _path(omega, h)
        if not os.path.exists(path):
            build(omega, h)
        f = np.load(path)
        self.t = np.ascontiguousarray(f['t'])
        self.c = np.ascontiguousarray(f['c'])
        self.p = 1.0 - float(f['omega'])
        self.xlim = float(f['xlim'])


# ------------------------------------------------------------------ evaluate (numba)

@njit(cache=True)
def _basis(t, x, out):
    """Cubic B-spline: span index i (coefficients i-3..i) and the 4 nonzero basis values."""
    n = t.size - 4
    lo, hi = 3, n                                 # t[3] .. t[n] is the base interval
    if x >= t[hi]:
        i = hi - 1
    else:
        i = lo
        j = hi
        while j - i > 1:                          # bisect for t[i] <= x < t[i+1]
            m = (i + j) // 2
            if t[m] <= x:
                i = m
            else:
                j = m
    # Cox-de Boor
    out[0] = 1.0
    left = np.empty(4)
    right = np.empty(4)
    for d in range(1, 4):
        left[d] = x - t[i + 1 - d]
        right[d] = t[i + d] - x
        saved = 0.0
        for r in range(d):
            tmp = out[r] / (right[r + 1] + left[d - r])
            out[r] = saved + right[r + 1] * tmp
            saved = left[d - r] * tmp
        out[d] = saved
    return i


@njit(cache=True)
def _quarter_tab(t, c, xlim, x, y, sx, sy, bx, by, res):
    """Interpolated quarter-plane H (3 moments) of orientation (sx, sy) at the corner (x, y), into res."""
    sgn = 1.0
    if sx < 0:                                    # reflect: (-,-) -> pp, (-,+) -> pm
        x = -x
        y = -y
        sgn = -1.0
        k = 0 if sy < 0 else 3
    else:
        k = 0 if sy > 0 else 3
    if x > xlim or (k == 0 and y > xlim) or (k == 3 and y < -xlim):
        res[0] = 0.0; res[1] = 0.0; res[2] = 0.0
        return
    x = min(max(x, -xlim), xlim)
    y = min(max(y, -xlim), xlim)
    ix = _basis(t, x, bx)
    iy = _basis(t, y, by)
    v0 = 0.0; v1 = 0.0; v2 = 0.0
    for a in range(4):
        for b in range(4):
            w = bx[a] * by[b]
            v0 += w * c[k, ix - 3 + a, iy - 3 + b]
            v1 += w * c[k + 1, ix - 3 + a, iy - 3 + b]
            v2 += w * c[k + 2, ix - 3 + a, iy - 3 + b]
    f0 = math.exp(v0)
    res[0] = f0
    res[1] = sgn * f0 * v1
    res[2] = f0 * v2


@njit(cache=True)
def _box_std(t, c, xlim, ab, bb, ac, bc, out, bx, by, res):
    """Unnormalised box integral [ab, bb] x [ac, bc] (3 moments of the x particle), into out."""
    sx = 1 if ab >= 0.0 else (-1 if bb <= 0.0 else 1)
    sy = 1 if ac >= 0.0 else (-1 if bc <= 0.0 else 1)
    out[0] = 0.0; out[1] = 0.0; out[2] = 0.0
    for qx in range(2):
        if sx > 0:
            x = ab if qx == 0 else bb
        else:
            x = bb if qx == 0 else ab
        for qy in range(2):
            if sy > 0:
                y = ac if qy == 0 else bc
            else:
                y = bc if qy == 0 else ac
            sg = 1.0 if qx == qy else -1.0
            _quarter_tab(t, c, xlim, x, y, sx, sy, bx, by, res)
            out[0] += sg * res[0]; out[1] += sg * res[1]; out[2] += sg * res[2]


@njit(cache=True)
def m_pair_loss(t, c, xlim, p, Pb, Pc, u, T, lb, lc, bx, by, res, box):
    """Physical unit-density pair losses (lb, lc) of two slabs of ONE Maxwellian N(u, T),
    given their _params_nb rows (window lo, hi, m = u, T, log norm, pw). Same convention as
    slab_labels._loss_core_1d: integral over the window, divided by the TRUE slab masses.
    Returns False (outputs unset) when a slab's near edge lies within 1 sigma of the table
    edge or beyond (mass < ~e^-40): the caller then uses the Gauss rule."""
    s = math.sqrt(T)
    ab = (Pb[0] - u) / s; bb = (Pb[1] - u) / s
    ac = (Pc[0] - u) / s; bc = (Pc[1] - u) / s
    if max(ab, -bb, ac, -bc) > xlim - 1.0:
        return False
    # true log masses from the stored log norms: lnorm = log(sqrt(2 pi) s Z)
    lzb = Pb[4] - 0.5 * math.log(2.0 * math.pi) - math.log(s)
    lzc = Pc[4] - 0.5 * math.log(2.0 * math.pi) - math.log(s)
    inv = math.exp(-(lzb + lzc))
    sc = T ** p
    for side in range(2):
        if side == 0:
            _box_std(t, c, xlim, ab, bb, ac, bc, box, bx, by, res)
        else:
            _box_std(t, c, xlim, ac, bc, ab, bb, box, bx, by, res)
        l0 = box[0] * inv; l1 = box[1] * inv; l2 = box[2] * inv
        o = lb if side == 0 else lc
        o[0] = sc * l0
        o[1] = sc * (u * l0 + s * l1)
        o[2] = sc * (u * u * l0 + 2.0 * u * s * l1 + T * l2)
    return True


# ------------------------------------------------------------------ check

def check(omega, h=H_DEFAULT, trials=30, seed=2):
    """Interpolated vs Gauss-16 losses on the slab pairs of random Maxwellian partitions
    (random u, T), pairs of mass product < 1e-14 skipped (the solver prunes them)."""
    mt = MTable(omega, h)
    glx, glw = _rules(16, 1)[:2]
    tab = _j_table(1.0 - omega)
    rng = np.random.default_rng(seed)
    bx, by, res, box = np.empty(4), np.empty(4), np.empty(3), np.empty(3)
    errs, t_tab, t_ref, n = [], 0.0, 0.0, 0
    for _ in range(trials):
        u, T = rng.uniform(-3, 8), np.exp(rng.uniform(np.log(0.3), np.log(30)))
        s = math.sqrt(T)
        nc = int(rng.integers(4, 16))
        cuts = np.sort(u + s * rng.uniform(-7, 7, nc - 1))
        e = np.concatenate([[u - 40 * s], cuts, [u + 40 * s]])
        P = [_params_nb(e[k], e[k + 1], u, T) for k in range(nc)]
        lz = [_log_diff_ndtr((e[k] - u) / s, (e[k + 1] - u) / s) for k in range(nc)]
        for b in range(nc):
            for cc in range(b, nc):
                if lz[b] + lz[cc] < math.log(1e-14):
                    continue
                lb, lc = np.empty(3), np.empty(3)
                t0 = time.perf_counter()
                if not m_pair_loss(mt.t, mt.c, mt.xlim, mt.p, P[b], P[cc], u, T, lb, lc, bx, by, res, box):
                    continue
                t1 = time.perf_counter()
                rb, rc = _loss_core_1d(P[b], P[cc], omega, glx, glw, tab)
                t2 = time.perf_counter()
                t_tab += t1 - t0; t_ref += t2 - t1; n += 1
                for got, ref in ((lb, rb), (lc, rc)):
                    sc = np.array([abs(ref[0]), math.sqrt(abs(ref[0] * ref[2])), abs(ref[2])])
                    errs.append((np.abs(got - ref) / sc).max())
    errs = np.array(errs)
    print(f'mtable check omega={omega} h={h}: {n} pairs; err/own-loss median {np.median(errs):.1e} '
          f'p99 {np.quantile(errs, .99):.1e} max {errs.max():.1e}; '
          f'{t_tab / n * 1e6:.2f} us/pair (incl. call overhead) vs Gauss-16 {t_ref / n * 1e6:.1f} us')
    return errs


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument('cmd', choices=['build', 'check'])
    ap.add_argument('--omega', type=float, default=0.7)
    ap.add_argument('--h', type=float, default=H_DEFAULT)
    a = ap.parse_args(argv)
    if a.cmd == 'build':
        build(a.omega, a.h)
    else:
        check(a.omega, a.h)


if __name__ == '__main__':
    main()
