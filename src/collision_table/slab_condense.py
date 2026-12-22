"""Per-cell condensed collision partition for the slab shock (M1b).

Transport, the fit and the state keep the shared fine partition. For the
collision GAIN only, each active cell merges runs of contiguous fine slabs
into super-groups, chosen so that projecting the cell's fine moments onto
the super-groups' maxent shapes moves them by less than thr / 2 (the
QuietCells distance: sum over fine groups of |dn|/n, |dpx|/(n sqrt T),
|de|/(n T), max of the three). Among the accepted partitions the one with
the fewest super-group pairs k (k + 1) / 2 wins. Losses stay exact on the
fine groups (slab_fast._prepare_cond), so the state is never projected:
a cell whose fine structure departs from its super-group shapes reads a
larger distance next step and refines by itself, with no hysteresis.

The partition is re-chosen every step. Partitions are all 2^(G-1) cut
subsets, scored at once by a (partitions x intervals) incidence matmul.
"""
import numpy as np
from numba import njit

from ..physics.maxent_batch import _moments, fit_cells_analytic

BIG = 1e30


@njit(cache=True)
def _interval_errors(U, cells, lamI, okI, bounds, iv, rho_floor, lw_max):
    """err (cells, nI, 3): |dn|, |dpx|, |de| summed over the fine groups of each
    interval when they are replaced by the interval's maxent shape (exact-sum
    corrected). BIG where the interval fit failed or would not collide."""
    nI = iv.shape[0]
    err = np.zeros((cells.size, nI, 3))
    m = np.empty(5); H = np.empty((5, 5)); Ix = np.empty(5); Iy = np.empty(5); Iz = np.empty(5)
    P = np.empty((U.shape[1], 5)); S = np.empty(5); PS = np.empty(5)
    for j in range(cells.size):
        i = cells[j]
        for I in range(nI):
            a, b = iv[I, 0], iv[I, 1]
            for q in range(5):
                S[q] = 0.0; PS[q] = 0.0
            for g in range(a, b):
                for q in range(5):
                    S[q] += U[i, g, q]
            if not (okI[j, I] and lamI[j, I, 4] < -1e-12 and S[0] > rho_floor):
                err[j, I, 0] = BIG
                continue
            # width of the super-group's gain window in its own sigma (slab_fast._fill's
            # lw coordinate): wide slabs leave the network's training coverage
            T = -1.0 / (2.0 * lamI[j, I, 4]); mI = lamI[j, I, 1] * T
            lo_, hi_ = bounds[a, 0], bounds[b - 1, 1]
            d = max(lo_ - mI, mI - hi_, 0.0)
            r = np.sqrt(d * d + 140.0 * T)
            if np.log((min(hi_, mI + r) - max(lo_, mI - r)) / np.sqrt(T)) > lw_max:
                err[j, I, 0] = BIG
                continue
            for g in range(a, b):
                _moments(lamI[j, I], bounds[g], m, H, Ix, Iy, Iz, False)
                for q in range(5):
                    P[g, q] = m[q]; PS[q] += m[q]
            for g in range(a, b):
                sh = P[g, 0] / PS[0]
                e0 = abs(U[i, g, 0] - (P[g, 0] + (S[0] - PS[0]) * sh))
                e1 = abs(U[i, g, 1] - (P[g, 1] + (S[1] - PS[1]) * sh))
                e4 = abs(U[i, g, 4] - (P[g, 4] + (S[4] - PS[4]) * sh))
                err[j, I, 0] += e0; err[j, I, 1] += e1; err[j, I, 2] += e4
    return err


@njit(cache=True)
def _choose(err, order, piv, npiv, half_thr, identity):
    """Per cell, the cheapest partition (order: partitions by increasing pair
    cost) whose summed normalized errors stay below half_thr in all three
    components; piv[p, :npiv[p]] are its merged intervals."""
    nc = err.shape[0]
    choice = np.full(nc, identity)
    for j in range(nc):
        for o in range(order.size):
            p = order[o]
            e0 = 0.0; e1 = 0.0; e2 = 0.0
            good = True
            for q in range(npiv[p]):
                I = piv[p, q]
                e0 += err[j, I, 0]; e1 += err[j, I, 1]; e2 += err[j, I, 2]
                if e0 >= half_thr or e1 >= half_thr or e2 >= half_thr:
                    good = False
                    break
            if good:
                choice[j] = p
                break
    return choice


@njit(cache=True)
def _fill_sup(cells, choice, sup_tab, blk_iv, lamI, okI, lam, ok, lamS, okS):
    for j in range(cells.size):
        i = cells[j]
        p = choice[j]
        G = sup_tab.shape[1]
        for g in range(G):
            s = sup_tab[p, g]
            if g > 0 and sup_tab[p, g - 1] == s:
                continue
            I = blk_iv[p, s]
            if I >= 0:
                lamS[i, s] = lamI[j, I]; okS[i, s] = okI[j, I]
            else:
                lamS[i, s] = lam[i, g]; okS[i, s] = ok[i, g]


class Condenser:
    def __init__(self, bounds, thr, rho_floor, n_sigma, lw_max=1.2):
        """lw_max: largest super-group window, log of its width in its own sigma (network coverage)."""
        self.bounds = np.ascontiguousarray(bounds, float)
        G = self.G = len(bounds)
        if G > 16:
            raise ValueError('exhaustive partition search is for G <= 16')
        self.thr, self.rho_floor, self.n_sigma, self.lw_max = float(thr), rho_floor, n_sigma, float(lw_max)
        # merged intervals [a, b) of fine groups, b - a >= 2
        self.iv = np.array([(a, b) for a in range(G) for b in range(a + 2, G + 1)], np.int64)
        b = self.bounds
        self.boxes = np.array([[b[a, 0], b[e - 1, 1], *b[a, 2:]] for a, e in self.iv])
        # partitions: cut masks over the G-1 interior cuts
        parts = []
        for mask in range(1 << (G - 1)):
            e = [0] + [c + 1 for c in range(G - 1) if mask >> c & 1] + [G]
            parts.append([(e[q], e[q + 1]) for q in range(len(e) - 1)])
        self.parts = parts
        ix = {tuple(v): n for n, v in enumerate(self.iv)}
        self.A = np.zeros((len(parts), len(self.iv)))
        for p, blocks in enumerate(parts):
            for blk in blocks:
                if blk[1] - blk[0] >= 2:
                    self.A[p, ix[blk]] = 1.0
        k = np.array([len(p) for p in parts])
        self.cost = k * (k + 1) // 2
        # sup labels and interval index per (partition, super-group)
        self.sup = np.zeros((len(parts), G), np.int64)
        self.blk_iv = -np.ones((len(parts), G), np.int64)    # interval index of merged super-groups
        for p, blocks in enumerate(parts):
            for s, (a, e) in enumerate(blocks):
                self.sup[p, a:e] = s
                if e - a >= 2:
                    self.blk_iv[p, s] = ix[(a, e)]
        self.order = np.argsort(self.cost, kind='stable')
        self.npiv = np.array([sum(e - a >= 2 for a, e in blocks) for blocks in parts], np.int64)
        self.piv = -np.ones((len(parts), max(1, int(self.npiv.max()))), np.int64)
        for p, blocks in enumerate(parts):
            ivs = [ix[(a, e)] for a, e in blocks if e - a >= 2]
            self.piv[p, :len(ivs)] = ivs
        self.lam_cache = None
        self.stats = dict(cells=0, cost=0, full=0, k=0)

    def __call__(self, U, lam, ok, act):
        """(sup, lamS, okS) for FastRates(cond=...). Inactive cells keep the
        identity partition (they do not collide anyway)."""
        N, G = U.shape[0], self.G
        identity = len(self.parts) - 1                    # all cuts kept
        choice = np.full(N, identity)
        cells = np.where(act)[0]
        lamS = np.zeros((N, G, 5)); okS = np.zeros((N, G), np.bool_)
        if self.lam_cache is None:
            self.lam_cache = np.zeros((N, len(self.iv), 5))
        if cells.size:
            cs = np.cumsum(np.concatenate([np.zeros((N, 1, 5)), U], 1), 1)
            UI = cs[:, self.iv[:, 1]] - cs[:, self.iv[:, 0]]            # (N, nI, 5)
            lamI, okI = fit_cells_analytic(np.ascontiguousarray(UI[cells]), np.ascontiguousarray(self.lam_cache[cells]),
                                           self.boxes, self.rho_floor, self.n_sigma)
            self.lam_cache[cells] = np.where(okI[..., None], lamI, 0.0)
            err = _interval_errors(U, cells, lamI, okI, self.bounds, self.iv, self.rho_floor, self.lw_max)  # (nc, nI, 3)
            tot = U[cells].sum(1)
            n = tot[:, 0]; ux = tot[:, 1] / n
            T = np.maximum(2.0 * (tot[:, 4] / n - ux * ux) / 3.0, 1e-12)
            err /= np.stack([n, n * np.sqrt(T), n * T], 1)[:, None, :]
            ch = _choose(err, self.order, self.piv, self.npiv, 0.5 * self.thr, identity)
            choice[cells] = ch
            _fill_sup(cells, ch, self.sup, self.blk_iv, lamI, okI, lam, ok, lamS, okS)
            kc = self.cost[choice[cells]]
            st = self.stats
            st['cells'] += cells.size; st['cost'] += int(kc.sum()); st['full'] += cells.size * int(self.cost[identity])
        self.choice = choice
        return np.ascontiguousarray(self.sup[choice]), lamS, okS
