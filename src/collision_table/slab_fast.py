"""Batched numba collision step for the slab gain network (same math as
slab_shock.slab_rates_chunk + slab_gain_nn.pair_gains, minus the per-pair
Python).

One step, all cells:
  1. _prepare (numba): colliders per cell, the pair list, the exact physical
     losses (slab_labels._loss_core_1d), pair-frame coordinates z, shift X0,
     scale s, the pair-frame groups' windows, network inputs (in_norm with
     geometry features), the in-domain flag and the log-d0 baseline.
  2. one network call on every pair.
  3. _gains (numba): per pair, Chebyshev panels -> Gauss pieces cut at the
     receiver edges, conservation tilt to the exact loss totals, binning into
     receivers, back to the physical frame, accumulated into the cell rates.

Difference from the reference path: the tilt targets (and the baseline) use
the PHYSICAL-frame batch loss mapped into the pair frame, instead of a second
pair_loss on the groups rebuilt from z. Same quantity up to rounding (the
loss is translation- and scale-equivariant); conservation per cell becomes
exact by construction instead of to the two losses' agreement.
"""
import math
import time

import numpy as np
from numba import njit

from . import slab_gain_nn as G
from .slab_labels import _j_table, _log_diff_ndtr, _loss_core_1d, _params_nb, _rules
from .slab_mtable import MTable, m_pair_loss
from .slab_pair_tt import COORDS

LOG_SQRT_2PI = 0.5 * math.log(2 * math.pi)
C_LO = np.array([c[1] for c in COORDS])
C_HI = np.array([c[2] for c in COORDS])
NF = 15                                    # network inputs: 6 coords + omega + 8 geometry


@njit(cache=True)
def _vx_mean(a, b, m, T):
    """SlabGroup(a, b, m, T).vx_moments()[0]."""
    s = math.sqrt(T)
    ln = LOG_SQRT_2PI + math.log(s) + _log_diff_ndtr((a - m) / s, (b - m) / s)
    pa = math.exp(-(a - m) ** 2 / (2 * T) - ln)
    pb = math.exp(-(b - m) ** 2 / (2 * T) - ln)
    return m - T * (pb - pa)


@njit(cache=True)
def _window(a, b, m, T):
    d = max(a - m, m - b, 0.0)
    r = math.sqrt(d * d + 140.0 * T)
    return max(a, m - r), min(b, m + r)


@njit(cache=True)
def _sort4(e):
    for i in range(1, 4):
        v = e[i]
        j = i - 1
        while j >= 0 and e[j] > v:
            e[j + 1] = e[j]
            j -= 1
        e[j + 1] = v


@njit(cache=True)
def _vx2_mean(a, b, m, T):
    """Per-particle <vx^2> of the truncated normal on [a, b]."""
    s = math.sqrt(T)
    ln = LOG_SQRT_2PI + math.log(s) + _log_diff_ndtr((a - m) / s, (b - m) / s)
    pa = math.exp(-(a - m) ** 2 / (2 * T) - ln)
    pb = math.exp(-(b - m) ** 2 / (2 * T) - ln)
    return m * m + T + 2 * m * T * (pa - pb) + T * ((a - m) * pa - (b - m) * pb)


@njit(cache=True)
def _fill(k, gx, gy, w, ga, gbb, gm_, gT_, lb, lc, i, omega, om_lo, om_hi, c_lo, c_hi, margin,
          delta, uc, Tc, cell, gb_, gc_, w_, X0_, s_, Lb_, Lc_, Lt_, kn_, X_, Z_, ood_, base_, e, gm, gT):
    """Row k of the pair arrays for the pair (gx, gy) of the group set (ga, gbb, gm_, gT_), weight w,
    exact pair losses (lb, lc). e, gm, gT: scratch."""
    p = 1.0 - omega
    cell[k] = i; gb_[k] = gx; gc_[k] = gy; w_[k] = w
    Lb_[k] = lb; Lc_[k] = lc
    # ---- coords_from_groups (b = lower in-box mean)
    ib, ic = gx, gy
    mub = _vx_mean(ga[ib], gbb[ib], gm_[ib], gT_[ib])
    muc = _vx_mean(ga[ic], gbb[ic], gm_[ic], gT_[ic])
    if muc < mub:
        ib, ic = ic, ib
        mub, muc = muc, mub
    s = math.sqrt(gT_[ib] + gT_[ic])
    X0 = 0.5 * (mub + muc)
    Z_[k, 0] = (muc - mub) / s
    Z_[k, 1] = math.log(gT_[ib] / gT_[ic])
    for q, gi in enumerate((ib, ic)):
        lo, hi = _window(ga[gi], gbb[gi], gm_[gi], gT_[gi])
        sq = math.sqrt(gT_[gi])
        al = (lo - gm_[gi]) / sq
        be = (hi - gm_[gi]) / sq
        Z_[k, 2 + 2 * q] = math.asinh(al / 1.5)
        Z_[k, 3 + 2 * q] = math.log(max(be - al, 1e-300))
    X0_[k] = X0; s_[k] = s
    # ---- groups_from_coords(z): the pair-frame groups
    D = Z_[k, 0]
    rho = 1.0 / (1.0 + math.exp(-Z_[k, 1]))
    for q in range(2):
        Tq = rho if q == 0 else 1.0 - rho
        target = -0.5 * D if q == 0 else 0.5 * D
        al = 1.5 * math.sinh(Z_[k, 2 + 2 * q])
        wd = math.exp(Z_[k, 3 + 2 * q])
        sq = math.sqrt(Tq)
        a0 = sq * al; b0 = sq * (al + wd)
        sh = target - _vx_mean(a0, b0, 0.0, Tq)
        lo, hi = _window(a0 + sh, b0 + sh, sh, Tq)
        e[2 * q] = lo; e[2 * q + 1] = hi
        gm[q] = sh; gT[q] = Tq
    _sort4(e)
    kn_[k, 0] = e[0] - 10.0
    for q in range(4):
        kn_[k, 1 + q] = e[q]
    kn_[k, 5] = e[3] + 10.0
    # ---- network input (in_norm, features=True) and domain check
    inside = True
    for q in range(6):
        v = Z_[k, q]
        if q == 0:
            v = math.sqrt(max(v, 0.0))
        pad = margin * (c_hi[q] - c_lo[q])
        if v < c_lo[q] - pad or v > c_hi[q] + pad:
            inside = False
        X_[k, q] = 2 * (v - c_lo[q]) / (c_hi[q] - c_lo[q]) - 1
    X_[k, 6] = 2 * (omega - om_lo) / (om_hi - om_lo) - 1
    if omega < om_lo - 1e-9 or omega > om_hi + 1e-9:
        inside = False
    ood_[k] = not inside
    for q in range(4):
        X_[k, 7 + q] = e[q] / 10.0
    X_[k, 11] = gm[0] / 10.0; X_[k, 12] = gm[1] / 10.0
    X_[k, 13] = math.sqrt(gT[0]); X_[k, 14] = math.sqrt(gT[1])
    if delta:                                        # slab_delta.m_context: the cell Maxwellian in the pair frame
        X_[k, 15] = (uc - X0) / s / 3.0
        X_[k, 16] = math.log(Tc / (s * s))
    # ---- pair-frame total loss: physical = s^2p [L0, X0 L0 + s L1, X0^2 L0 + 2 X0 s L1 + s^2 L2]
    sc = s ** (2 * p)
    t0 = (lb[0] + lc[0]) / sc
    t1 = ((lb[1] + lc[1]) / sc - X0 * t0) / s
    t2 = ((lb[2] + lc[2]) / sc - X0 * X0 * t0 - 2 * X0 * s * t1) / (s * s)
    Lt_[k, 0] = t0; Lt_[k, 1] = t1; Lt_[k, 2] = t2
    mu = t1 / t0
    var = max((t2 / t0 - mu * mu) / 3.0, 0.05)
    base_[k] = math.log(t0) - 0.5 * math.log(2 * math.pi * var)


@njit(cache=True)
def _prepare(U, lam, ok, bounds, rho_floor, pair_thr, omega, om_lo, om_hi, c_lo, c_hi,
             glx, glw, tab, margin, delta, use_mt, mt_t, mt_c, mt_xlim):
    """Pair arrays of every cell. Plain: the f pairs of the colliders, weight
    n_b n_c (1/2 on the diagonal). delta (slab_delta, option 1): also the pairs
    of the cell Maxwellian M on the same slab edges (outer slabs open to +-40
    sigma), weight -m_b m_c; such a row adds +m_b m_c L_M - m_b m_c gain_M, so
    the sum over rows is L(M) + sum f terms - sum M terms. A pair index is kept
    for BOTH terms when either weight passes pair_thr of its cell total (the
    slab_delta training rule), so the bracket is exactly zero at f = M.
    use_mt: the M pairs' losses come from the slab_mtable interpolation table
    instead of the Gauss rule (f = M is then zero to the table's ~1e-6)."""
    nc, Gn = U.shape[0], U.shape[1]
    nf = NF + 2 if delta else NF
    npmax = nc * Gn * (Gn + 1) // 2 * (2 if delta else 1)
    cell = np.empty(npmax, np.int64); gb_ = np.empty(npmax, np.int64); gc_ = np.empty(npmax, np.int64)
    w_ = np.empty(npmax); X0_ = np.empty(npmax); s_ = np.empty(npmax)
    Lb_ = np.empty((npmax, 3)); Lc_ = np.empty((npmax, 3))
    Lt_ = np.empty((npmax, 3))                       # pair-frame total loss (tilt target)
    kn_ = np.empty((npmax, 6))                       # knots
    X_ = np.empty((npmax, nf)); Z_ = np.empty((npmax, 6))
    ood_ = np.zeros(npmax, np.bool_); base_ = np.empty(npmax)
    isM_ = np.zeros(npmax, np.bool_)
    # per cell, indexed by the GLOBAL slab: f groups (nn = 0 for non-colliders) and M groups
    am = np.empty(Gn); bm = np.empty(Gn); mm = np.empty(Gn); Tm = np.empty(Gn); nn = np.zeros(Gn)
    P = np.empty((Gn, 6))
    aM = np.empty(Gn); bM = np.empty(Gn); mM = np.empty(Gn); TM = np.empty(Gn); nM = np.zeros(Gn)
    PM = np.empty((Gn, 6))
    e = np.empty(4); gm = np.empty(2); gT = np.empty(2)
    lbM = np.empty(3); lcM = np.empty(3)
    bx = np.empty(4); by = np.empty(4); res = np.empty(3); box = np.empty(3)
    p = 1.0 - omega
    k = 0
    n_coll = 0
    n_noM = 0
    for i in range(nc):
        nk = 0
        N = 0.0; Px = 0.0; E = 0.0
        for g in range(Gn):
            nn[g] = 0.0
            if ok[i, g] and lam[i, g, 4] < -1e-12 and U[i, g, 0] > rho_floor:
                am[g] = bounds[g, 0]; bm[g] = bounds[g, 1]
                Tm[g] = -1.0 / (2.0 * lam[i, g, 4])
                mm[g] = -lam[i, g, 1] / (2.0 * lam[i, g, 4])
                nn[g] = U[i, g, 0]
                P[g] = _params_nb(am[g], bm[g], mm[g], Tm[g])
                nk += 1
                if delta:
                    N += nn[g]
                    Px += nn[g] * _vx_mean(am[g], bm[g], mm[g], Tm[g])
                    E += nn[g] * (_vx2_mean(am[g], bm[g], mm[g], Tm[g]) + 2.0 * Tm[g])
        n_coll += nk
        if nk == 0:
            continue
        wsf = 0.0
        for x in range(Gn):
            for y in range(x, Gn):
                wsf += nn[x] * nn[y] * (0.5 if x == y else 1.0)
        # ---- the cell Maxwellian on the same slab edges (slab_eq_sub.eq_slabs, from the fitted colliders)
        haveM = False
        uc = 0.0; Tc = 1.0
        wsm = 0.0
        if delta:
            uc = Px / N
            Tc = (E / N - uc * uc) / 3.0
            haveM = Tc > 0.0 and math.isfinite(Tc)
            if not haveM:
                n_noM += 1
        if haveM:
            sc_ = math.sqrt(Tc)
            for g in range(Gn):
                a = uc - 40.0 * sc_ if g == 0 else bounds[g, 0]
                b = uc + 40.0 * sc_ if g == Gn - 1 else bounds[g, 1]
                nM[g] = 0.0
                if not (b > a):
                    continue
                aM[g] = a; bM[g] = b; mM[g] = uc; TM[g] = Tc
                nM[g] = N * math.exp(_log_diff_ndtr((a - uc) / sc_, (b - uc) / sc_))
                PM[g] = _params_nb(a, b, uc, Tc)
            for x in range(Gn):
                for y in range(x, Gn):
                    wsm += nM[x] * nM[y] * (0.5 if x == y else 1.0)
        for x in range(Gn):
            for y in range(x, Gn):
                h = 0.5 if x == y else 1.0
                wf = nn[x] * nn[y] * h
                wm = nM[x] * nM[y] * h if haveM else 0.0
                if not (wf > pair_thr * wsf or wm > pair_thr * wsm):
                    continue
                if wf > 0.0:
                    lb, lc = _loss_core_1d(P[x], P[y], omega, glx, glw, tab)
                    _fill(k, x, y, wf, am, bm, mm, Tm, lb, lc, i, omega, om_lo, om_hi, c_lo, c_hi, margin,
                          delta, uc, Tc, cell, gb_, gc_, w_, X0_, s_, Lb_, Lc_, Lt_, kn_, X_, Z_, ood_, base_, e, gm, gT)
                    k += 1
                if wm > 0.0:
                    if use_mt and m_pair_loss(mt_t, mt_c, mt_xlim, p, PM[x], PM[y], uc, Tc, lbM, lcM, bx, by, res, box):
                        lb, lc = lbM.copy(), lcM.copy()
                    else:
                        lb, lc = _loss_core_1d(PM[x], PM[y], omega, glx, glw, tab)
                    _fill(k, x, y, -wm, aM, bM, mM, TM, lb, lc, i, omega, om_lo, om_hi, c_lo, c_hi, margin,
                          delta, uc, Tc, cell, gb_, gc_, w_, X0_, s_, Lb_, Lc_, Lt_, kn_, X_, Z_, ood_, base_, e, gm, gT)
                    isM_[k] = True
                    k += 1
    return (cell[:k], gb_[:k], gc_[:k], w_[:k], X0_[:k], s_[:k], Lb_[:k], Lc_[:k], Lt_[:k], kn_[:k],
            X_[:k], Z_[:k], ood_[:k], base_[:k], isM_[:k], n_coll, n_noM)


@njit(cache=True)
def _prepare_cond(U, lam, ok, bounds, sup, lamS, okS, rho_floor, pair_thr, omega, om_lo, om_hi, c_lo, c_hi,
                  glx, glw, tab, margin, delta, use_mt, mt_t, mt_c, mt_xlim):
    """Pair arrays on a per-cell CONDENSED partition.

    sup[i, g] is the super-group (contiguous run of fine slabs, labels 0..k-1
    in order) of fine group g in cell i; lamS[i, s], okS[i, s] its maxent fit.
    Losses stay exact at the FINE level: every fine collider pair (x, y) is
    computed and charged to the super pair (sup x, sup y), so a fine group's
    deviation from its super-group's shape is still damped by its own loss.
    The network gain runs once per super pair (super-group shapes, weight
    n_s n_t) and is tilted to that pair's summed fine losses, so conservation
    stays exact per cell; _gains bins it into the fine receivers as usual.
    LF[k, g]: per-unit-weight loss of fine group g charged to row k.

    delta (slab_delta nets): the cell Maxwellian M gets the same treatment --
    fine M pairs on the fine slab edges (outer slabs open to +-40 sigma, losses
    from the mtable when use_mt) charged to super pairs, and one M gain row per
    super pair on the super slab edges (outer open), weight -m_s m_t. Fine
    pairs are kept by _prepare's rule (either weight passes pair_thr) and a
    super row exists iff it holds fine loss, so at f = M the f and M rows match
    one for one and the bracket is zero whatever the super-group widths.

    nbad counts super f pairs that held fine loss but whose super-groups do not
    collide (their loss is dropped, which breaks conservation: the caller must
    avoid them)."""
    nc, Gn = U.shape[0], U.shape[1]
    nf = NF + 2 if delta else NF
    npmax = nc * Gn * (Gn + 1) // 2 * (2 if delta else 1)
    cell = np.empty(npmax, np.int64); gb_ = np.empty(npmax, np.int64); gc_ = np.empty(npmax, np.int64)
    w_ = np.empty(npmax); X0_ = np.empty(npmax); s_ = np.empty(npmax)
    Lb_ = np.empty((npmax, 3)); Lc_ = np.empty((npmax, 3))
    Lt_ = np.empty((npmax, 3)); kn_ = np.empty((npmax, 6))
    X_ = np.empty((npmax, nf)); Z_ = np.empty((npmax, 6))
    ood_ = np.zeros(npmax, np.bool_); base_ = np.empty(npmax)
    isM_ = np.zeros(npmax, np.bool_)
    LF = np.zeros((npmax, Gn, 3))
    # fine f and M groups
    am = np.empty(Gn); bm = np.empty(Gn); mm = np.empty(Gn); Tm = np.empty(Gn); nn = np.zeros(Gn)
    P = np.empty((Gn, 6)); PM = np.empty((Gn, 6)); nM = np.zeros(Gn)
    # super f and M groups
    aS = np.empty(Gn); bS = np.empty(Gn); mS = np.empty(Gn); TS = np.empty(Gn); nS = np.zeros(Gn)
    aSM = np.empty(Gn); bSM = np.empty(Gn); mSM = np.empty(Gn); TSM = np.empty(Gn); nSM = np.zeros(Gn)
    collS = np.zeros(Gn, np.bool_)
    Lacc = np.zeros((Gn, Gn, Gn, 3)); has = np.zeros((Gn, Gn), np.bool_)
    LaccM = np.zeros((Gn, Gn, Gn, 3)); hasM = np.zeros((Gn, Gn), np.bool_)
    e = np.empty(4); gm = np.empty(2); gT = np.empty(2)
    zero3 = np.zeros(3); ltot = np.empty(3)
    lbM = np.empty(3); lcM = np.empty(3)
    bx = np.empty(4); by = np.empty(4); res = np.empty(3); box = np.empty(3)
    p = 1.0 - omega
    k = 0
    n_coll = 0
    n_noM = 0
    nbad = 0
    for i in range(nc):
        nk = 0
        N = 0.0; Px = 0.0; E = 0.0
        for g in range(Gn):
            nn[g] = 0.0
            if ok[i, g] and lam[i, g, 4] < -1e-12 and U[i, g, 0] > rho_floor:
                am[g] = bounds[g, 0]; bm[g] = bounds[g, 1]
                Tm[g] = -1.0 / (2.0 * lam[i, g, 4])
                mm[g] = -lam[i, g, 1] / (2.0 * lam[i, g, 4])
                P[g] = _params_nb(am[g], bm[g], mm[g], Tm[g])
                nn[g] = U[i, g, 0]
                nk += 1
                if delta:
                    N += nn[g]
                    Px += nn[g] * _vx_mean(am[g], bm[g], mm[g], Tm[g])
                    E += nn[g] * (_vx2_mean(am[g], bm[g], mm[g], Tm[g]) + 2.0 * Tm[g])
        n_coll += nk
        if nk == 0:
            continue
        ns = sup[i, Gn - 1] + 1
        for s in range(ns):
            nS[s] = 0.0; nSM[s] = 0.0
        for g in range(Gn):
            s = sup[i, g]
            if g == 0 or sup[i, g - 1] != s:
                aS[s] = bounds[g, 0]
            bS[s] = bounds[g, 1]
            nS[s] += nn[g]
        for s in range(ns):
            collS[s] = okS[i, s] and lamS[i, s, 4] < -1e-12 and nS[s] > rho_floor
            if collS[s]:
                TS[s] = -1.0 / (2.0 * lamS[i, s, 4])
                mS[s] = -lamS[i, s, 1] / (2.0 * lamS[i, s, 4])
            for t in range(ns):
                has[s, t] = False; hasM[s, t] = False
                for g in range(Gn):
                    for q in range(3):
                        Lacc[s, t, g, q] = 0.0; LaccM[s, t, g, q] = 0.0
        # ---- the cell Maxwellian on the fine and the super slab edges
        haveM = False
        uc = 0.0; Tc = 1.0
        wsm = 0.0
        if delta:
            uc = Px / N
            Tc = (E / N - uc * uc) / 3.0
            haveM = Tc > 0.0 and math.isfinite(Tc)
            if not haveM:
                n_noM += 1
        if haveM:
            sc_ = math.sqrt(Tc)
            for g in range(Gn):
                a = uc - 40.0 * sc_ if g == 0 else bounds[g, 0]
                b = uc + 40.0 * sc_ if g == Gn - 1 else bounds[g, 1]
                nM[g] = 0.0
                if not (b > a):
                    continue
                nM[g] = N * math.exp(_log_diff_ndtr((a - uc) / sc_, (b - uc) / sc_))
                PM[g] = _params_nb(a, b, uc, Tc)
                nSM[sup[i, g]] += nM[g]
            for s in range(ns):
                aSM[s] = uc - 40.0 * sc_ if s == 0 else aS[s]
                bSM[s] = uc + 40.0 * sc_ if s == ns - 1 else bS[s]
                mSM[s] = uc; TSM[s] = Tc
            for x in range(Gn):
                for y in range(x, Gn):
                    wsm += nM[x] * nM[y] * (0.5 if x == y else 1.0)
        wsf = 0.0
        for x in range(Gn):
            for y in range(x, Gn):
                wsf += nn[x] * nn[y] * (0.5 if x == y else 1.0)
        # ---- exact fine losses, charged to super pairs
        # The keep rule acts on the SUPER pair (either its f or its M weight passes
        # pair_thr), and a kept super pair takes all of its fine pairs down to 1e-16 of
        # its own weight. A per-fine-pair rule could keep a light fine M pair (on its f
        # weight) while dropping the fine M pair that holds the super pair's M mass,
        # leaving the row a loss target inconsistent with its gain shape (no tilt fits).
        # The rule is the same for f and M, so at f = M the rows still match one for one.
        for x in range(Gn):
            for y in range(x, Gn):
                h = 0.5 if x == y else 1.0
                wf = nn[x] * nn[y] * h
                wm = nM[x] * nM[y] * h if haveM else 0.0
                s, t = sup[i, x], sup[i, y]
                hs = 0.5 if s == t else 1.0
                wSf_ = nS[s] * nS[t] * hs
                wSm_ = nSM[s] * nSM[t] * hs if haveM else 0.0
                if not (wSf_ > pair_thr * wsf or wSm_ > pair_thr * wsm):
                    continue
                if not (wf > 1e-16 * wSf_):
                    wf = 0.0
                if not (wm > 1e-16 * wSm_):
                    wm = 0.0
                if wf > 0.0:
                    lb, lc = _loss_core_1d(P[x], P[y], omega, glx, glw, tab)
                    for q in range(3):
                        Lacc[s, t, x, q] += wf * lb[q]
                        Lacc[s, t, y, q] += wf * lc[q]
                    has[s, t] = True
                if wm > 0.0:
                    if use_mt and m_pair_loss(mt_t, mt_c, mt_xlim, p, PM[x], PM[y], uc, Tc, lbM, lcM, bx, by, res, box):
                        lb, lc = lbM.copy(), lcM.copy()
                    else:
                        lb, lc = _loss_core_1d(PM[x], PM[y], omega, glx, glw, tab)
                    for q in range(3):
                        LaccM[s, t, x, q] += wm * lb[q]
                        LaccM[s, t, y, q] += wm * lc[q]
                    hasM[s, t] = True
        # ---- one gain row per super pair and term
        for s in range(ns):
            for t in range(s, ns):
                h = 0.5 if s == t else 1.0
                if has[s, t]:
                    if collS[s] and collS[t]:
                        wS = nS[s] * nS[t] * h
                        for q in range(3):
                            ltot[q] = 0.0
                            for g in range(Gn):
                                ltot[q] += Lacc[s, t, g, q]
                            ltot[q] /= wS
                        _fill(k, s, t, wS, aS, bS, mS, TS, ltot.copy(), zero3, i, omega, om_lo, om_hi, c_lo, c_hi,
                              margin, delta, uc, Tc, cell, gb_, gc_, w_, X0_, s_, Lb_, Lc_, Lt_, kn_, X_, Z_, ood_,
                              base_, e, gm, gT)
                        for g in range(Gn):
                            for q in range(3):
                                LF[k, g, q] = Lacc[s, t, g, q] / wS
                        k += 1
                    else:
                        nbad += 1
                if hasM[s, t]:
                    wSM = nSM[s] * nSM[t] * h
                    for q in range(3):
                        ltot[q] = 0.0
                        for g in range(Gn):
                            ltot[q] += LaccM[s, t, g, q]
                        ltot[q] /= wSM
                    _fill(k, s, t, -wSM, aSM, bSM, mSM, TSM, ltot.copy(), zero3, i, omega, om_lo, om_hi, c_lo, c_hi,
                          margin, delta, uc, Tc, cell, gb_, gc_, w_, X0_, s_, Lb_, Lc_, Lt_, kn_, X_, Z_, ood_,
                          base_, e, gm, gT)
                    for g in range(Gn):
                        for q in range(3):
                            LF[k, g, q] = LaccM[s, t, g, q] / wSM
                    isM_[k] = True
                    k += 1
    return (cell[:k], gb_[:k], gc_[:k], w_[:k], X0_[:k], s_[:k], Lb_[:k], Lc_[:k], Lt_[:k], kn_[:k],
            X_[:k], Z_[:k], ood_[:k], base_[:k], isM_[:k], LF[:k], n_coll, n_noM, nbad)


@njit(cache=True)
def _cheb(c, t):
    return c[0] + t * c[1] + (2 * t * t - 1) * c[2] + t * (4 * t * t - 3) * c[3]


@njit(cache=True)
def _gains(nodes, kn, X0s, ss, Lt, cell, gbs, gcs, ws, Lbs, Lcs, cuts_phys, omega, sigma_hat,
           vinv, glx, glw, lev_r, out, iters, series, guard, tail_cut, bad, LF):
    """Accumulate sigma_hat * w * (gain - loss) of every pair into out (nc, G, 5).
    LF (n, G, 3), if it has rows: fine-resolved losses of condensed rows, used
    in place of (Lbs at gbs, Lcs at gcs)."""
    NPAN = 20
    NQ = glx.size
    R = cuts_phys.size + 1
    p = 1.0 - omega
    nn_ = nodes.shape[1] // 2
    maxp = (NPAN + cuts_phys.size) * NQ
    uu = np.empty(maxp); wq = np.empty(maxp); d0 = np.empty(maxp); tt = np.empty(maxp)
    rr = np.empty(maxp, np.int64)
    pe = np.empty(NPAN + 1)
    c0 = np.empty((NPAN, 4)); c1 = np.empty((NPAN, 4))
    cuts = np.empty(cuts_phys.size)
    pts = np.empty(cuts_phys.size + 2)
    gain = np.empty((R, 3))
    NJ = 14
    M = np.empty(NJ + 3)
    for k in range(nodes.shape[0]):
        X0, s = X0s[k], ss[k]
        pk = -np.inf
        for j in range(nn_):
            if nodes[k, j] > pk:
                pk = nodes[k, j]
        # panel edges from the 6 knots
        pe[0] = kn[k, 0]
        for i in range(5):
            a, b = kn[k, i], kn[k, i + 1]
            h = 0.5 * (b - a)
            pe[4 * i + 1] = a + lev_r * h; pe[4 * i + 2] = a + h
            pe[4 * i + 3] = b - lev_r * h; pe[4 * i + 4] = b
        for j in range(NPAN):
            for q in range(4):
                v0 = 0.0; v1 = 0.0
                for l in range(4):
                    v0 += nodes[k, 4 * j + l] * vinv[q, l]
                    v1 += nodes[k, nn_ + 4 * j + l] * vinv[q, l]
                c0[j, q] = v0; c1[j, q] = v1
        for r in range(cuts.size):
            cuts[r] = (cuts_phys[r] - X0) / s
        # Gauss pieces: sub-panels cut at the receiver edges
        n = 0
        for j in range(NPAN):
            a, b = pe[j], pe[j + 1]
            if not (b > a):
                continue
            if tail_cut > 0.0:
                vm = max(max(nodes[k, 4 * j], nodes[k, 4 * j + 1]), max(nodes[k, 4 * j + 2], nodes[k, 4 * j + 3]))
                if vm < pk - tail_cut:              # whole sub-panel below e^-tail_cut of the peak
                    continue
            npt = 0
            pts[npt] = a; npt += 1
            for r in range(cuts.size):
                if cuts[r] > a and cuts[r] < b:
                    pts[npt] = cuts[r]; npt += 1
            pts[npt] = b; npt += 1
            mid_p = 0.5 * (a + b); half_p = 0.5 * (b - a)
            for q in range(npt - 1):
                lo, hi = pts[q], pts[q + 1]
                mid = 0.5 * (lo + hi)
                ri = 0
                while ri < cuts.size and cuts[ri] < mid:        # searchsorted (left)
                    ri += 1
                h = 0.5 * (hi - lo)
                for g in range(NQ):
                    u = mid + h * glx[g]
                    t = (u - mid_p) / half_p
                    uu[n] = u; wq[n] = h * glw[g]
                    d0[n] = math.exp(_cheb(c0[j], t)); tt[n] = math.exp(_cheb(c1[j], t))
                    rr[n] = ri
                    n += 1
        # conservation tilt d0 * exp(al + be u), then t * ga
        L0, L1, L2 = Lt[k, 0], Lt[k, 1], Lt[k, 2]
        al = 0.0; be = 0.0
        done = False
        # numba raises on a float division by zero (no inf/NaN for the guard
        # below to catch), so every denominator of the tilt is checked: a zero
        # sends the row to the caller's exact-label redo via bad[k]
        if not (L0 > 0.0):
            bad[k] = True
            continue
        if series:
            # e^(be u) = sum_j (be u)^j / j!: power moments once, then a scalar
            # Newton on be (al eliminated exactly: e^al = L0 / S0(be)).
            umax = 0.0
            for j in range(NJ + 3):
                M[j] = 0.0
            for i in range(n):
                pw = d0[i] * wq[i]
                if abs(uu[i]) > umax:
                    umax = abs(uu[i])
                for j in range(NJ + 3):
                    M[j] += pw
                    pw *= uu[i]
            target = L1 / L0
            ok_s = True
            for it in range(30):
                S0 = 0.0; S1 = 0.0; S2 = 0.0
                cj = 1.0
                for j in range(NJ + 1):
                    S0 += cj * M[j]; S1 += cj * M[j + 1]; S2 += cj * M[j + 2]
                    cj *= be / (j + 1)
                if not (S0 * S0 > 0.0):            # S0 ~ 1e-170 on light tail pairs: S0^2 underflows
                    ok_s = False
                    break
                fv = S1 / S0 - target
                dfv = (S2 * S0 - S1 * S1) / (S0 * S0)
                if dfv == 0.0:
                    ok_s = False
                    break
                st1 = fv / dfv
                be -= st1
                if abs(be) * umax > guard:
                    ok_s = False
                    break
                if abs(st1) < 1e-14:
                    break
            if ok_s:
                S0 = 0.0
                cj = 1.0
                for j in range(NJ + 1):
                    S0 += cj * M[j]
                    cj *= be / (j + 1)
            if ok_s and S0 > 0.0:
                al = math.log(L0 / S0)
                iters[k] = it + 1
                done = True
            else:
                al = 0.0; be = 0.0
                iters[k] = -1
        for it in range(30 if not done else 0):
            m0 = 0.0; m1 = 0.0; m2 = 0.0
            for i in range(n):
                ev = d0[i] * math.exp(al + be * uu[i]) * wq[i]
                m0 += ev; m1 += ev * uu[i]; m2 += ev * uu[i] * uu[i]
            F0 = m0 - L0; F1 = m1 - L1
            det = m0 * m2 - m1 * m1
            if det == 0.0:
                al = math.nan                     # flagged bad below
                break
            st0 = (m2 * F0 - m1 * F1) / det
            st1 = (m0 * F1 - m1 * F0) / det
            al -= st0; be -= st1
            if max(abs(st0), abs(st1)) < 1e-14:
                break
            iters[k] = it + 1
        s2 = 0.0; st = 0.0
        for i in range(n):
            d0[i] *= math.exp(al + be * uu[i])
            ev = d0[i] * wq[i]
            s2 += ev * uu[i] * uu[i]; st += ev * tt[i]
        ga = (L2 - s2) / st if st != 0.0 else math.nan
        if not (ga > 0.0 and math.isfinite(ga) and math.isfinite(al) and math.isfinite(be)):
            bad[k] = True                         # redone with exact labels by the caller
            continue
        for r in range(R):
            gain[r, 0] = 0.0; gain[r, 1] = 0.0; gain[r, 2] = 0.0
        for i in range(n):
            ev = d0[i] * wq[i]
            r = rr[i]
            gain[r, 0] += ev; gain[r, 1] += ev * uu[i]; gain[r, 2] += ev * (uu[i] * uu[i] + ga * tt[i])
        sc = s ** (2 * p)
        f = sigma_hat * ws[k]
        c = cell[k]
        for r in range(R):
            m0, m1, m2 = gain[r, 0], gain[r, 1], gain[r, 2]
            out[c, r, 0] += f * sc * m0
            out[c, r, 1] += f * sc * (X0 * m0 + s * m1)
            out[c, r, 4] += f * sc * (X0 * X0 * m0 + 2 * X0 * s * m1 + s * s * m2)
        if LF.shape[0] > 0:
            for g in range(LF.shape[1]):
                out[c, g, 0] -= f * LF[k, g, 0]; out[c, g, 1] -= f * LF[k, g, 1]; out[c, g, 4] -= f * LF[k, g, 2]
            continue
        gb, gc = gbs[k], gcs[k]
        out[c, gb, 0] -= f * Lbs[k, 0]; out[c, gb, 1] -= f * Lbs[k, 1]; out[c, gb, 4] -= f * Lbs[k, 2]
        out[c, gc, 0] -= f * Lcs[k, 0]; out[c, gc, 1] -= f * Lcs[k, 1]; out[c, gc, 4] -= f * Lcs[k, 2]


class FastRates:
    """k1_c for all cells in one call. net: a GainNet, or None for exact labels.
    A slab_delta net (17 inputs) runs the equilibrium-exact Delta form: f pairs
    plus the cell Maxwellian's pairs at negative weight (see _prepare)."""

    def __init__(self, net, omega, sigma_hat, bounds, rho_floor, pair_thr=1e-14, dtype=np.float64,
                 series=False, guard=0.5, tail_cut=0.0, loss_n=8, ood_share=1e-8, mtable=False):
        self.series, self.guard, self.tail_cut = bool(series), float(guard), float(tail_cut)
        self.net, self.omega, self.sigma_hat = net, float(omega), float(sigma_hat)
        self.bounds = np.ascontiguousarray(bounds, float)
        self.cuts = np.ascontiguousarray(self.bounds[:-1, 1])
        self.rho_floor, self.pair_thr = float(rho_floor), float(pair_thr)
        self.glx, self.glw = _rules(int(loss_n), 1)[:2]
        self.tab = _j_table(1.0 - self.omega)
        self.timers = dict(prepare=0.0, net=0.0, gains=0.0, ood=0.0)
        self.stats = dict(pairs=0, ood=0, colliders=0, groups=0, bad=0, bad_exact=0, pairs_M=0, no_M=0, ood_exact=0)
        # a slab_delta net takes the 15 s192 inputs + the 2 M-context inputs
        self.delta = net is not None and net.Ws[0].shape[1] == NF + 2
        self.ood_share = float(ood_share)
        # Delta only: the M pairs' losses from the 2-D Maxwellian table (slab_mtable)
        self.use_mt = bool(mtable) and self.delta
        mt = MTable(self.omega) if self.use_mt else None
        self.mt_t = mt.t if mt else np.zeros(8)
        self.mt_c = mt.c if mt else np.zeros((6, 4, 4))
        self.mt_xlim = mt.xlim if mt else 0.0
        if net is not None and dtype != np.float64:
            _cast(net, dtype)
        box = getattr(net, 'box', None) if net is not None else None
        self.c_lo, self.c_hi = (np.ascontiguousarray(box[0], float), np.ascontiguousarray(box[1], float)) \
            if box is not None else (C_LO, C_HI)

    def __call__(self, U, lam, ok, cond=None):
        """cond: None, or (sup, lamS, okS) from slab_condense.Condenser -- the gain
        then runs on each cell's condensed partition (_prepare_cond)."""
        t0 = time.perf_counter()
        if cond is None:
            (cell, gb, gc, w, X0, s, Lb, Lc, Lt, kn, X, Z, ood, base, isM, n_coll, n_noM) = _prepare(
                U, lam, ok, self.bounds, self.rho_floor, self.pair_thr, self.omega,
                G.OMEGA_RANGE[0], G.OMEGA_RANGE[1], self.c_lo, self.c_hi, self.glx, self.glw, self.tab, 0.02,
                self.delta, self.use_mt, self.mt_t, self.mt_c, self.mt_xlim)
            LF = np.zeros((0, U.shape[1], 3))
        else:
            sup, lamS, okS = cond
            (cell, gb, gc, w, X0, s, Lb, Lc, Lt, kn, X, Z, ood, base, isM, LF, n_coll, n_noM, nbad) = _prepare_cond(
                U, lam, ok, self.bounds, sup, lamS, okS, self.rho_floor, self.pair_thr, self.omega,
                G.OMEGA_RANGE[0], G.OMEGA_RANGE[1], self.c_lo, self.c_hi, self.glx, self.glw, self.tab, 0.02,
                self.delta, self.use_mt, self.mt_t, self.mt_c, self.mt_xlim)
            if nbad:
                raise RuntimeError(f'{nbad} condensed pairs held fine loss without colliding super-groups')
        t1 = time.perf_counter()
        ood_x = ood[:0]
        if self.net is None:
            nodes = G.exact_nodes(Z, np.full(len(Z), self.omega))
            t2 = t3 = time.perf_counter()
        else:
            Y = self.net(X.astype(self.net.Ws[0].dtype, copy=False))
            nodes = np.asarray(Y, np.float64)
            nodes[:, :G.NN_] += base[:, None]
            t2 = time.perf_counter()
            if self.delta and ood.any():
                # Delta: the open outer slabs of M put light M pairs just outside the input box
                # (asinh(alpha) ~ -2.9 vs -2.78) at <~1e-9 of the cell's pair weight; the network
                # extrapolates those (as slab_delta.delta_rates does) and only heavier OOD rows
                # take exact labels. The rule sees only (z, |w|), so f = M stays exactly zero.
                tot = np.bincount(cell, np.abs(w), U.shape[0])
                ood_x = ood & (np.abs(w) > self.ood_share * tot[cell])
            else:
                ood_x = ood
            if ood_x.any():
                nodes[ood_x] = G.exact_nodes(Z[ood_x], np.full(int(ood_x.sum()), self.omega))
            t3 = time.perf_counter()
        out = np.zeros(U.shape)
        self.iters = np.zeros(len(cell), np.int64)
        bad = np.zeros(len(cell), np.bool_)
        _gains(np.ascontiguousarray(nodes), kn, X0, s, Lt, cell, gb, gc, w, Lb, Lc, self.cuts, self.omega,
               self.sigma_hat, G.VINV, G.GLX, G.GLW, G.LEV_R, out, self.iters, self.series, self.guard,
               self.tail_cut, bad, LF)
        if bad.any():
            # gamma <= 0 or a non-finite tilt: neither gain nor loss was added; redo with exact labels
            ib = np.where(bad)[0]
            self.stats['bad'] += ib.size
            nb = np.ascontiguousarray(G.exact_nodes(Z[ib], np.full(ib.size, self.omega)))
            bad2 = np.zeros(ib.size, np.bool_)
            _gains(nb, kn[ib], X0[ib], s[ib], Lt[ib], cell[ib], gb[ib], gc[ib], w[ib], Lb[ib], Lc[ib], self.cuts,
                   self.omega, self.sigma_hat, G.VINV, G.GLX, G.GLW, G.LEV_R, out, np.zeros(ib.size, np.int64),
                   self.series, self.guard, 0.0, bad2, np.ascontiguousarray(LF[ib]) if LF.shape[0] else LF)
            self.stats['bad_exact'] += int(bad2.sum())
        t4 = time.perf_counter()
        tm = self.timers
        tm['prepare'] += t1 - t0; tm['net'] += t2 - t1; tm['ood'] += t3 - t2; tm['gains'] += t4 - t3
        st = self.stats
        st['pairs'] += len(cell); st['ood'] += int(ood.sum()); st['colliders'] += int(n_coll)
        st['pairs_M'] += int(isM.sum()); st['no_M'] += int(n_noM); st['ood_exact'] += int(ood_x.sum())
        st['groups'] += U.shape[0] * U.shape[1]
        return out


def _cast(net, dtype):
    net.Ws = [W.astype(dtype) for W in net.Ws]
    net.bs = [b.astype(dtype) for b in net.bs]
    net.y_mu = net.y_mu.astype(dtype); net.y_sd = net.y_sd.astype(dtype)
    if net.base is not None:
        _cast(net.base, dtype)
