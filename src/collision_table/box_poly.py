"""Per-pair polynomial collision rates on ONE fixed partition, generated from
the box Delta operator (box_delta.BoxDeltaRates) at construction.

For a pair of groups (b, c) with fixed boxes, the net rate at unit densities
depends only on the two groups' shapes. Here it is a polynomial in six bounded
features (mean vx, mean vy, thermal speed of each group) whose values are the
rates of (n, px, py, e) in every group of the partition, times n_b n_c. The
receivers are fixed, so there is no landing density and no gain integral.

    C(f) = sum over pairs of  n_b n_c P_bc(shapes of f) - the same for M,

M the cell's Maxwellian on the same groups: zero at f = M whatever the fit
error. The pair rates do not know the flow, so the fit is trained on random
mixtures of Maxwellians covering the velocities and temperatures the flow can
reach, not on a trajectory. Every training sample conserves (n, px, py, e) and
least squares preserves linear constraints, so the fit conserves them too.

Features outside the training range are clamped to it. The thermal speed is the square root of the
variance per velocity component: the losses are far smoother in it than in the log of the variance.
"""
import time
from concurrent.futures import ThreadPoolExecutor
from itertools import combinations_with_replacement

import numpy as np
from numba import njit
from scipy.special import erf

from . import box_delta as BD
from . import box_fast as BF
from ..physics.maxent_batch import fit_cells_analytic

_C4 = (0, 1, 2, 4)


def _axis_moments(lo, hi, u, T):
    """int v^m N(u, T) dv over [lo, hi], m = 0, 1, 2 (edges may be infinite)."""
    s = np.sqrt(T)
    a, b = (lo - u) / s, (hi - u) / s
    fa, fb = np.where(np.isfinite(a), a, 0.0), np.where(np.isfinite(b), b, 0.0)
    pa = np.where(np.isfinite(a), np.exp(-0.5 * fa * fa), 0.0) / np.sqrt(2.0 * np.pi)
    pb = np.where(np.isfinite(b), np.exp(-0.5 * fb * fb), 0.0) / np.sqrt(2.0 * np.pi)
    m0 = 0.5 * (erf(b / np.sqrt(2.0)) - erf(a / np.sqrt(2.0)))
    m1 = pa - pb
    m2 = m0 + fa * pa - fb * pb
    return m0, u * m0 + s * m1, u * u * m0 + 2.0 * u * s * m1 + T * m2


def cell_state(U):
    """n, u (N, 3), T (variance) of the cells."""
    t = U.sum(axis=1)
    n = t[:, 0]
    u = t[:, 1:4] / n[:, None]
    return n, u, (t[:, 4] / n - (u * u).sum(axis=1)) / 3.0


def maxwellian_moments(n, u, T, bounds):
    """Moments (N, G, 5) of the cells' Maxwellians on the boxes."""
    (x0, x1, x2), (y0, y1, y2), (z0, z1, z2) = (
        _axis_moments(bounds[None, :, 2 * k], bounds[None, :, 2 * k + 1], u[:, k, None], T[:, None]) for k in range(3))
    return n[:, None, None] * np.stack([x0 * y0 * z0, x1 * y0 * z0, x0 * y1 * z0, x0 * y0 * z1,
                                        x2 * y0 * z0 + x0 * y2 * z0 + x0 * y0 * z2], axis=-1)


def monomials(degree):
    """Exponent tuples up to degree in 6 variables, by degree, and the recursion
    monomial k = monomial par[k] * variable var[k]."""
    P = [c for d in range(degree + 1) for c in combinations_with_replacement(range(6), d)]
    ix = {c: i for i, c in enumerate(P)}
    return P, np.array([0] + [ix[c[:-1]] for c in P[1:]]), np.array([0] + [c[-1] for c in P[1:]])


@njit(cache=True, nogil=True)
def _features(U, use, s):
    """s (N, G, 3) = mean vx, mean vy, thermal speed sqrt(variance) of each used group."""
    for c in range(U.shape[0]):
        for g in range(U.shape[1]):
            s[c, g] = 0.0
            if use[c, g]:
                n = U[c, g, 0]
                a, b, w = U[c, g, 1] / n, U[c, g, 2] / n, U[c, g, 3] / n
                th = (U[c, g, 4] / n - a * a - b * b - w * w) / 3.0
                s[c, g, 0] = a; s[c, g, 1] = b; s[c, g, 2] = np.sqrt(max(th, 1e-12))


@njit(cache=True, nogil=True)
def _design(s, i, j, mid, half, par, var, F):
    """Monomials (N, K) of pair (i, j), features scaled to [-1, 1] and clamped there."""
    K = par.size
    v = np.empty(6)
    for c in range(s.shape[0]):
        for q in range(3):
            v[q] = min(1.0, max(-1.0, (s[c, i, q] - mid[q]) / half[q]))
            v[3 + q] = min(1.0, max(-1.0, (s[c, j, q] - mid[3 + q]) / half[3 + q]))
        F[c, 0] = 1.0
        for k in range(1, K):
            F[c, k] = F[c, par[k]] * v[var[k]]


@njit(cache=True, nogil=True)
def _accumulate(sign, n, s, iu, ju, W, mid, half, par, var, out):
    """out (N, 4G) += sign * sum over pairs n_b n_c P_bc."""
    N, K = s.shape[0], par.size
    F = np.empty((N, K))
    for p in range(iu.size):
        i, j = iu[p], ju[p]
        any_ = False
        for c in range(N):
            any_ = any_ or n[c, i] * n[c, j] > 0.0
        if not any_:
            continue
        _design(s, i, j, mid[p], half[p], par, var, F)
        for c in range(N):
            w = sign * n[c, i] * n[c, j]
            for k in range(K):
                F[c, k] *= w
        out += np.dot(F, W[p])


def mixtures(states, N, bounds, rng, wmin=1e-3):
    """N random cells (unit density) of 1-3 Maxwellians: velocities over the box
    spanned by the flow's states plus a thermal margin, T from 0.7 min to 1.5 max.
    states: rows (ux, uy, T), T the drivers' (twice the variance); wmin: smallest relative density of the added ones."""
    st = np.asarray(states, float)
    pad = np.sqrt(st[:, 2].max() / 2.0)
    lo, hi = st[:, :2].min(0) - pad, st[:, :2].max(0) + pad
    lT = np.log([0.5 * 0.7 * st[:, 2].min(), 0.5 * 1.5 * st[:, 2].max()])
    U = np.zeros((N, len(bounds), 5))
    for k in range(3):
        w = np.ones(N) if k == 0 else np.exp(rng.uniform(np.log(wmin), 0.0, N)) * (1.0 if k == 1 else rng.random(N) < 0.5)
        u = np.column_stack([rng.uniform(lo[0], hi[0], N), rng.uniform(lo[1], hi[1], N), np.zeros(N)])
        U += maxwellian_moments(w, u, np.exp(rng.uniform(*lT, N)), bounds)
    return U / U[..., 0].sum(1)[:, None, None]


class BoxPolyRates:
    """Collision rates (N, G, 5), called as BoxDeltaRates(U, lam, ok)."""

    def __init__(self, full, states, degree=3, n_train=6000, n_sigma=4.0, threads=1, seed=0, train_floor=1e-9):
        self.full, self.bounds, self.rho_floor = full, full.bounds, full.rho_floor
        self.degree, self.threads = int(degree), int(threads or 1)
        self.iu, self.ju = np.triu_indices(len(self.bounds))
        P, self.par, self.var = monomials(self.degree)
        self.stats = dict(calls=0, cells=0, low_degree_pairs=0, dropped_pairs=0)
        t0 = time.perf_counter()
        self.pool = ThreadPoolExecutor(self.threads)
        self._train(mixtures(states, int(n_train), self.bounds, np.random.default_rng(seed)), P, n_sigma, float(train_floor))
        self.build_time = time.perf_counter() - t0

    # -------------------------------------------------------- training
    def _pair_labels(self, grp, pc, pb, pg):
        """Net rate (K, 4G) of the pairs at unit densities, from the full operator's plain pair rates."""
        O, Lb, Lc, bad = self._pair_parts(grp, pc, pb, pg)
        r = np.arange(pc.size)
        O[r, pb] -= Lb
        O[r, pg] -= Lc
        return O.reshape(pc.size, -1), bad

    def _pair_parts(self, grp, pc, pb, pg):
        """Gain (K, G, 4) and the two parents' losses (K, 4) of the pairs at unit densities."""
        op, K = self.full, pc.size
        Lb, Lc, EC = np.zeros((K, 4)), np.zeros((K, 4)), np.zeros((K, 2))
        X, CS = np.zeros((K, 13)), np.ones((K, 3))
        PX, PY = np.zeros((K, BF.NPAN + 1)), np.zeros((K, BF.NPAN + 1))
        BF._prepare(pc, pb, pg, grp, op.p, op.glx, op.glw, op.tab, Lb, Lc, EC, X, PX, PY, CS)
        ZH, ZZ = op.net(X)
        (RH, RZ), (Kx, Ky) = op.net.R, op.rmap.shape
        G, bad, corr = np.zeros((K, Kx, Ky, 4)), np.zeros(K, np.bool_), np.zeros((K, 2))
        BD._gains(ZH, ZZ, RH, RZ, op.s2H, op.s2Z, PX, PY, CS, Lb, Lc, EC, np.ones(K, np.bool_), op.xe, op.ye,
                  op.gx, op.gw, op.shift_max, op.dil_max, G, bad, corr)
        h = op.sigma_hat * np.where(pb == pg, 0.5, 1.0)[:, None]
        return G[:, op.ix, op.iy] * h[:, None], Lb * h, Lc * h, bad

    def _train(self, U, P, n_sigma, floor, chunk=60000):
        lam, ok = fit_cells_analytic(U, np.zeros_like(U), self.bounds, floor, n_sigma)
        keep, self.full.rho_floor = self.full.rho_floor, floor
        try:
            grp, col = self.full.groups(lam, ok, U)
        finally:
            self.full.rho_floor = keep
        s = np.empty(U.shape[:2] + (3,))
        _features(U, col, s)
        NP, K, Q = self.iu.size, len(P), 4 * len(self.bounds)
        n_deg = np.cumsum([sum(len(c) == d for c in P) for d in range(self.degree + 1)])   # terms up to each degree
        self.W, self.mid, self.half = np.zeros((NP, K, Q)), np.zeros((NP, 6)), np.ones((NP, 6))

        def fit(p, c, Y):
            i, j = self.iu[p], self.ju[p]
            size = n_deg[n_deg * 4 <= c.size]
            if not size.size:
                return 2
            z = np.concatenate([s[c, i], s[c, j]], axis=1)
            lo, hi = z.min(0), z.max(0)
            self.mid[p], self.half[p] = 0.5 * (lo + hi), np.maximum(0.5 * (hi - lo), 1e-9)
            F = np.empty((c.size, K))
            _design(s[c], i, j, self.mid[p], self.half[p], self.par, self.var, F)
            w = U[c, i, 0] * U[c, j, 0]
            w = np.sqrt(w / w.max())
            k = int(size[-1])
            self.W[p, :k] = np.linalg.lstsq(F[:, :k] * w[:, None], Y * w[:, None], rcond=1e-10)[0]
            return int(k < K)

        a = 0
        while a < NP:                                         # label a block of pairs, fit it, drop the labels
            sel, tot, e = [], 0, a
            while e < NP and (tot == 0 or tot < chunk):
                c = np.nonzero(col[:, self.iu[e]] & col[:, self.ju[e]])[0]
                sel.append(c); tot += c.size; e += 1
            pc = np.concatenate(sel)
            pk = np.repeat(np.arange(a, e), [c.size for c in sel])
            Y, bad = self._pair_labels(grp, pc, self.iu[pk], self.ju[pk])
            jobs = [(p, pc[m], Y[m]) for p in range(a, e) for m in (np.nonzero((pk == p) & ~bad)[0],)]
            res = list(self.pool.map(lambda x: fit(*x), jobs))
            self.stats['low_degree_pairs'] += res.count(1)
            self.stats['dropped_pairs'] += res.count(2)
            a = e

    # -------------------------------------------------------- run time
    def _states(self, U, lam, ok):
        """(moments, groups that collide) of f and of its Maxwellian."""
        col = ok & (lam[:, :, 4] < -1e-12) & (U[:, :, 0] > self.rho_floor)
        n, u, T = cell_state(U)
        good = T > 0.0
        M = maxwellian_moments(n, u, np.where(good, T, 1.0), self.bounds)
        # groups that do not collide in f must not in M either, unless M itself fills them (as BoxDeltaRates)
        colM = (M[:, :, 0] > 1e-14 * n[:, None]) & (col | (M[:, :, 0] > self.rho_floor)) & good[:, None]
        return (U, col & good[:, None]), (M, colM)

    def _block(self, U, lam, ok):
        out = np.zeros((len(U), 4 * U.shape[1]))
        for sign, (V, use) in zip((1.0, -1.0), self._states(U, lam, ok)):
            s = np.empty(U.shape[:2] + (3,))
            _features(V, use, s)
            _accumulate(sign, np.where(use, V[:, :, 0], 0.0), s, self.iu, self.ju, self.W, self.mid, self.half,
                        self.par, self.var, out)
        r = np.zeros(U.shape)
        r[:, :, _C4] = out.reshape(len(U), -1, 4)
        return r

    def __call__(self, U, lam, ok, nu=None):
        """nu: (N, G) array to fill with each group's loss rate per density (BoxPolyLowRankRates only)."""
        U = np.ascontiguousarray(U)
        parts = np.array_split(np.arange(len(U)), min(self.threads, len(U)))
        extra = lambda i: () if nu is None else (nu[i[0]:i[-1] + 1],)
        out = np.concatenate(list(self.pool.map(lambda i: self._block(U[i], lam[i], ok[i], *extra(i)), parts)))
        self.stats['calls'] += 1
        self.stats['cells'] += len(U)
        return out
