"""Low-rank form of the per-pair polynomial rates (box_poly): cost ~G^2, not G^3.

With features scaled per GROUP, a pair's polynomial is a sum of products
(monomial of b) x (monomial of c). Stack phi = n_g x monomials of group g over
all groups (length J G; J = 20 at degree 3). The whole operator is then one
quadratic form in phi, and its gain is close to low rank:

    gain = [(phi A) * (phi B)] V^T           A, B (J G, R), V (4G, R)
    loss of group b = phi_b . K_b . (phi Q_b)    a few partner fields Q_b per group

C(f) = the same for f minus for its Maxwellian, so zero at f = M at any rank.
(n, px, py, e) are conserved by adding the small missing gain total to the
groups in proportion to their density.

The gain's error is small against the cell but not against a nearly empty group,
so the gain is kept realizable: C = R[gain_f - (gain_M - loss_M)] - loss_f, with R
the projection onto moments a gain can have (density >= 0, mean velocity and
energy per particle within the range of the pair gains, positive variance). R leaves
loss_M alone: C is still zero at f = M. Groups holding a tiny share of the cell in both
f and M do not use the low-rank rate: they relax to M at M's own collision frequency,
C = nu (M - f), blended in over a band of density shares (see _relax_small).

A, B, V come from alternating least squares on the gain tensor in coordinates
where each group's phi has unit second moment over the training mixtures; V is
then refitted on whole-cell rates of a second set of mixtures, each group's error
weighed against that group's own collision rate.

The gain tensor is never formed: at degree 3 a pair has 84 products of a monomial of b and one of
c, not 20 x 20, so T holds (pair, product, output) in single precision (672 G^3 bytes against
12800 G^3 for the full array). The change to unit second moment is triangular (Cholesky), with the
monomials in order of degree: that keeps the zeros.

rank = 0 skips the low-rank step: the gain is read from T, pair by pair. The setup is 2 to 5 times cheaper
and a call dearer (~G^3), which pays below ~1e5 cells x steps: implicit runs.

Only n_pair of the training mixtures are labelled for each pair, chosen before labelling by
their leverage in that pair's fit (see _select). A uniform choice of the same size doubles the
error of the low-rank gain.
"""
from itertools import combinations_with_replacement

import numpy as np
from numba import njit

from .box_poly import _C4, BoxPolyRates, _features, mixtures
from ..physics.maxent_batch import fit_cells_analytic


@njit(cache=True, nogil=True)
def _phi(n, s, mid, half, par, var, out):
    """out (N, G, J) = n x monomials of each group's features, scaled per group and clamped to [-1, 1]."""
    v = np.empty(3)
    for c in range(n.shape[0]):
        for g in range(n.shape[1]):
            if n[c, g] <= 0.0:
                out[c, g] = 0.0
                continue
            for q in range(3):
                v[q] = min(1.0, max(-1.0, (s[c, g, q] - mid[g, q]) / half[g, q]))
            out[c, g, 0] = n[c, g]
            for k in range(1, par.size):
                out[c, g, k] = out[c, g, par[k]] * v[var[k]]


@njit(cache=True, nogil=True)
def _pair_gain(T, p, iu, ju, pi, pj, out):
    """out (N, 4G) += sum over pairs k and products q of p[iu[k], pi[q]] p[ju[k], pj[q]] T[k, q]; p (N, G, J)."""
    N, K = p.shape[0], pi.size
    F = np.empty((N, K), T.dtype)
    for k in range(iu.size):
        a, b = iu[k], ju[k]
        some = False
        for c in range(N):
            for q in range(K):
                F[c, q] = p[c, a, pi[q]] * p[c, b, pj[q]]
                some = some or F[c, q] != 0.0
        if some:
            out += np.dot(F, T[k])


@njit(cache=True, nogil=True)
def _loss(phi, fields, first, K, out):
    """out (N, G, 4) = loss of each group: phi_b . K[k] . field k, over the fields k of group b."""
    for c in range(phi.shape[0]):
        for g in range(phi.shape[1]):
            for m in range(4):
                out[c, g, m] = 0.0
            for k in range(first[g], first[g + 1]):
                for m in range(4):
                    a = 0.0
                    for j in range(phi.shape[2]):
                        a += K[k, m, j] * phi[c, g, j]
                    out[c, g, m] += a * fields[c, k]


@njit(cache=True, nogil=True)
def _loss_beyond_range(W, use, mid, half, bounds, L):
    """Correct in place the loss L (N, G, 4) of groups whose features lie outside the fit's range.

    The fit is evaluated at the clamped features, so what it removes per particle belongs to that
    clamped state: from a colder group it would take energy the group does not have. The particles
    lost differ from the group's average only by its spread (mean: cov(v, nu) / nu), so the fitted
    differences from the clamped state are applied to the group itself, scaled down with its variance
    and, for the mean, with its distance to a wall it is nearer to than the fit's range."""
    s, c, q = np.empty(3), np.empty(3), np.empty(2)
    for i in range(W.shape[0]):
        for g in range(W.shape[1]):
            if not (use[i, g] and L[i, g, 0] > 0.0):
                continue
            n = W[i, g, 0]
            s[0], s[1], w = W[i, g, 1] / n, W[i, g, 2] / n, W[i, g, 3] / n
            V = W[i, g, 4] / n - s[0] * s[0] - s[1] * s[1] - w * w
            s[2] = np.sqrt(max(V / 3.0, 1e-12))
            inside = True
            for k in range(3):
                c[k] = min(mid[g, k] + half[g, k], max(mid[g, k] - half[g, k], s[k]))
                inside = inside and abs(s[k] - c[k]) <= 1e-12 * (1.0 + abs(c[k]))
            if inside:
                continue
            Vc = 3.0 * c[2] * c[2]
            r = min(1.0, max(V, 0.0) / Vc)
            dV = L[i, g, 3] / L[i, g, 0] - Vc
            e = V
            for k in range(2):
                q[k] = L[i, g, 1 + k] / L[i, g, 0]
                dV -= q[k] * q[k]
                d = min(s[k] - bounds[g, 2 * k], bounds[g, 2 * k + 1] - s[k])
                dc = min(c[k] - bounds[g, 2 * k], bounds[g, 2 * k + 1] - c[k])
                near = min(1.0, max(d, 0.0) / dc) if dc > 0.0 else 0.0
                q[k] = s[k] + (q[k] - c[k]) * r * near
                e += q[k] * q[k]
            L[i, g, 1], L[i, g, 2] = L[i, g, 0] * q[0], L[i, g, 0] * q[1]
            L[i, g, 3] = L[i, g, 0] * (e + w * w + r * dV)


@njit(cache=True, nogil=True)
def _realizable(D, LM, lo, hi, vmin, out):
    """Gain out (N, G, 4) = LM + D made realizable: density >= 0, q = (px, py, e) / n in
    [lo, hi] (G, 3), variance >= vmin (G,)."""
    q = np.empty(3)
    for c in range(D.shape[0]):
        for k in range(D.shape[1]):
            d = LM[c, k, 0] + D[c, k, 0]
            if d <= 0.0:
                out[c, k] = 0.0
                continue
            for m in range(3):
                q[m] = min(hi[k, m], max(lo[k, m], (LM[c, k, m + 1] + D[c, k, m + 1]) / d))
            out[c, k, 0], out[c, k, 1], out[c, k, 2] = d, d * q[0], d * q[1]
            out[c, k, 3] = d * max(q[2], q[0] * q[0] + q[1] * q[1] + vmin[k])


@njit(cache=True, nogil=True)
def _relax_small(U, M, LM, share, C):
    """Blend the rates C (N, G, 4) of small groups into nu (M - U), then conserve.

    With x = max(density in f, in M) / cell density, the weight of C is a smoothstep in log x
    from 0 at share[0] to 1 at share[1]. nu = M's loss rate of the group, or the cell's mean if M
    does not collide there. What the cell's total lacks goes to the groups by weight x density."""
    G = U.shape[1]
    idx = (0, 1, 2, 4)
    w = np.empty(G)
    for c in range(U.shape[0]):
        n = loss = 0.0
        for g in range(G):
            n += U[c, g, 0]
            loss += LM[c, g, 0]
        if not n > 0.0:
            continue
        tot = 0.0
        for g in range(G):
            x = max(U[c, g, 0], M[c, g, 0]) / n
            t = 0.0 if x <= share[0] else min(1.0, np.log(x / share[0]) / np.log(share[1] / share[0]))
            t = t * t * (3.0 - 2.0 * t)
            if t < 1.0:
                nu = LM[c, g, 0] / M[c, g, 0] if LM[c, g, 0] > 0.0 else loss / n
                for m in range(4):
                    C[c, g, m] = t * C[c, g, m] + (1.0 - t) * nu * (M[c, g, idx[m]] - U[c, g, idx[m]])
            w[g] = t * max(U[c, g, 0], 0.0)
            tot += w[g]
        for m in range(4):
            s = 0.0
            for g in range(G):
                s += C[c, g, m]
            for g in range(G):
                C[c, g, m] -= s * w[g] / tot


def _rank(w, tol):
    """Components (squared singular values w, descending) for a relative tail <= tol."""
    tail = np.sqrt(np.maximum(w.sum() - np.cumsum(w), 0.0) / w.sum())
    return min(int((tail > tol).sum()) + 1, w.size)


def _select(X, m, rng):
    """About m rows of the weighted design matrix X (N, K) and their least-squares weights.

    Inclusion probabilities q: 80% leverage, 20% uniform. The weights 1 / sqrt(q) make the
    subset's normal equations unbiased for those of all rows."""
    N = len(X)
    if N <= m:
        return np.arange(N), np.ones(N)
    X = X / np.sqrt((X ** 2).mean(0) + 1e-300)
    w, V = np.linalg.eigh(X.T @ X)
    k = w > 1e-12 * w[-1]
    lev = ((X @ (V[:, k] / np.sqrt(w[k]))) ** 2).sum(1)
    q = np.minimum(1.0, m * (0.8 * lev / lev.sum() + 0.2 / N))
    for _ in range(20):
        q = np.minimum(1.0, q * m / q.sum())
    o = rng.permutation(N)                               # systematic sampling in random order
    edge = np.floor(np.concatenate([[0.0], np.cumsum(q[o])]) + rng.random())
    i = o[np.diff(edge) > 0.0]
    return i, 1.0 / np.sqrt(q[i])


class BoxPolyLowRankRates(BoxPolyRates):
    """Collision rates (N, G, 5), called as BoxDeltaRates(U, lam, ok).

    rank: R of the gain, 0: pair by pair; n_pair: labelled training mixtures per pair
    (None: 400, or 200 at rank 0, where the errors of the pair fits are not amplified by the low-rank step); loss_tol: relative truncation
    of each group's loss; n_iter: most ALS sweeps; relax_share: groups
    below the first density share relax to the Maxwellian, above the second use the low-rank rate."""

    def __init__(self, full, states, rank=512, n_pair=None, loss_tol=1e-3, n_iter=300, n_refit=4000, relax_share=(1e-6, 1e-5), **kw):
        self.relax_share = tuple(float(x) for x in relax_share)
        self.rank, self.loss_tol, self.n_iter = int(rank), float(loss_tol), int(n_iter)
        self.n_pair = int(n_pair) if n_pair is not None else 400 if self.rank else 200
        self._states0, self._n_refit, self._seed = states, int(n_refit), int(kw.get('seed', 0))
        super().__init__(full, states, **kw)
        self.summary = ((f'gain rank {self.rank}, tensor error {self.tensor_error:.4f}, ' if self.rank else 'gain pair by pair, ') +
                        f'{self.first[-1] / len(self.bounds):.1f} loss fields per group')

    # -------------------------------------------------------- training
    def _split(self, a, n):
        return [i for i in np.array_split(np.arange(a), n) if i.size]

    def _phi_of(self, V, use):
        s = np.empty(V.shape[:2] + (3,))
        _features(V, use, s)
        out = np.empty(V.shape[:2] + (self.gpar.size,))
        _phi(np.where(use, V[:, :, 0], 0.0), s, self.gmid, self.ghalf, self.gpar, self.gvar, out)
        return out

    def _train(self, U, P, n_sigma, floor, chunk=60000):
        G, NP = len(self.bounds), self.iu.size
        E = [c for d in range(self.degree + 1) for c in combinations_with_replacement(range(3), d)]
        ix, J = {c: i for i, c in enumerate(E)}, len(E)
        self.gpar = np.array([0] + [ix[c[:-1]] for c in E[1:]])
        self.gvar = np.array([0] + [c[-1] for c in E[1:]])
        pi, pj = np.array([(i, j) for i in range(J) for j in range(J) if len(E[i]) + len(E[j]) <= self.degree]).T

        lam, ok = fit_cells_analytic(U, np.zeros_like(U), self.bounds, floor, n_sigma)
        keep, self.full.rho_floor = self.full.rho_floor, floor
        try:
            grp, col = self.full.groups(lam, ok, U)
        finally:
            self.full.rho_floor = keep
        s = np.empty(U.shape[:2] + (3,))
        _features(U, col, s)
        self.gmid, self.ghalf = np.zeros((G, 3)), np.ones((G, 3))
        for g in np.nonzero(col.any(0))[0]:
            z = s[col[:, g], g]
            self.gmid[g], self.ghalf[g] = 0.5 * (z.min(0) + z.max(0)), np.maximum(0.5 * np.ptp(z, axis=0), 1e-9)
        phi, unit = self._phi_of(U, col), np.empty(U.shape[:2] + (J,))
        _phi(col.astype(float), s, self.gmid, self.ghalf, self.gpar, self.gvar, unit)
        L, Li = np.zeros((G, J, J)), np.zeros((G, J, J))     # E[phi_g phi_g^T] = L L^T, Li = L^-1
        for g in np.nonzero(col.any(0))[0]:
            w, V = np.linalg.eigh(phi[:, g].T @ phi[:, g] / len(U))
            w = np.maximum(w, 1e-8 * w[-1])
            L[g] = np.linalg.cholesky((V * w) @ V.T)         # lower triangular: the products stay within the degree
            Li[g] = np.linalg.inv(L[g])

        T = np.zeros((NP, pi.size, 4 * G), np.float32)       # gain of pair p, product (monomial pi of iu[p]) x (pj of ju[p])
        TL = np.zeros((G, G, J, J, 4))                       # loss of b with partner c, [b, c, monomial b, monomial c]

        # range of the pair gains' mean velocity, energy per particle and variance in each group
        self.glo, self.ghi, self.gvmin = np.full((G, 3), np.inf), np.full((G, 3), -np.inf), np.full(G, np.inf)

        def ranges(Yg, tot):
            Y = Yg.reshape(-1, G, 4)
            for g in range(G):
                y = Y[Y[:, g, 0] > 1e-6 * tot, g]
                if len(y):
                    q = y[:, 1:] / y[:, :1]
                    self.glo[g], self.ghi[g] = np.minimum(self.glo[g], q.min(0)), np.maximum(self.ghi[g], q.max(0))
                    self.gvmin[g] = min(self.gvmin[g], (q[:, 2] - q[:, 0] ** 2 - q[:, 1] ** 2).min())

        def select(p):
            b, d = self.iu[p], self.ju[p]
            c = np.nonzero(col[:, b] & col[:, d])[0]
            X = unit[c, b][:, pi] * unit[c, d][:, pj] * np.sqrt(U[c, b, 0] * U[c, d, 0])[:, None]
            i, r = _select(X, self.n_pair, np.random.default_rng([self._seed, p]))
            return c[i], r

        def fit(p, c, r, Yg, Yb, Yc):
            if c.size < 4 * J:
                return 2
            b, d = self.iu[p], self.ju[p]
            w = U[c, b, 0] * U[c, d, 0]
            w = (np.sqrt(w / w.max()) * r)[:, None]
            F = unit[c, b][:, pi] * unit[c, d][:, pj]
            X = np.linalg.lstsq(F * w, np.hstack([Yg, Yb, Yc]) * w, rcond=1e-6)[0]
            full = np.zeros((J, J, X.shape[1]))
            full[pi, pj] = X
            full = np.einsum('ik,ijr,jl->klr', L[b], full, L[d], optimize=True)
            T[p] = full[pi, pj, :4 * G] if self.rank else X[:, :4 * G]
            lb, lc = full[..., 4 * G:4 * G + 4], full[..., 4 * G + 4:]
            if b == d:
                TL[b, b] = lb + lc
            else:
                TL[b, d], TL[d, b] = lb, lc.transpose(1, 0, 2)
            return 0

        step = max(1, chunk // self.n_pair)
        for a in range(0, NP, step):
            e = min(a + step, NP)
            sel = list(self.pool.map(select, range(a, e)))
            pc, rw = (np.concatenate(x) for x in zip(*sel))
            pk = np.repeat(np.arange(a, e), [c.size for c, _ in sel])
            Yg, Yb, Yc, bad = self._pair_parts(grp, pc, self.iu[pk], self.ju[pk])
            ranges(Yg[~bad], Yg[~bad, :, 0].sum(1))
            Yg = Yg.reshape(pc.size, -1)
            jobs = [(p, m) for p in range(a, e) for m in (np.nonzero((pk == p) & ~bad)[0],)]
            res = list(self.pool.map(lambda x: fit(x[0], pc[x[1]], rw[x[1]], Yg[x[1]], Yb[x[1]], Yc[x[1]]), jobs))
            self.stats['dropped_pairs'] += res.count(2)

        none = ~np.isfinite(self.gvmin)                      # groups no pair reaches: gain 0 at the box centre
        ctr = 0.5 * (self.bounds[:, [0, 2]] + self.bounds[:, [1, 3]])
        self.glo[none, :2] = self.ghi[none, :2] = ctr[none]
        self.glo[none, 2], self.ghi[none, 2], self.gvmin[none] = 0.0, np.inf, 1e-3
        for k in range(2):
            self.glo[:, k] = np.maximum(self.glo[:, k], self.bounds[:, 2 * k])
            self.ghi[:, k] = np.minimum(self.ghi[:, k], self.bounds[:, 2 * k + 1])
        self.gvmin = np.maximum(self.gvmin, 1e-3)

        # loss: K_b (monomial of b, m; monomial of any partner) truncated per group
        Q, K, first = [], [], [0]
        for b in range(G):
            Mb = TL[b].transpose(1, 3, 0, 2).reshape(4 * J, G * J)     # (monomial b, m) x (c, monomial c)
            u, sv, vt = np.linalg.svd(Mb, full_matrices=False)
            r = _rank(sv ** 2, self.loss_tol) if sv[0] > 0.0 else 0
            Q.append(np.einsum('kcj,cji->kci', vt[:r].reshape(r, G, J), Li).reshape(r, G * J))
            K.append(np.einsum('jmk,ji->kmi', (u[:, :r] * sv[:r]).reshape(J, 4, r), Li[b]))
            first.append(first[-1] + r)
        self.Q, self.K, self.first = np.ascontiguousarray(np.vstack(Q).T), np.ascontiguousarray(np.concatenate(K)), np.array(first)

        # gain
        self._index(pi, pj, J)
        if not self.rank:                                    # T acts on phi itself
            self.T = T
            return
        s2 = sum(self.pool.map(lambda c: (self._column(T, c).astype(float) ** 2).sum((0, 1)), range(G)))
        sc = np.tile(np.sqrt(s2.reshape(G, 4).mean(0) / (G * J) ** 2), G)
        T /= sc.astype(np.float32)
        A, B, V = self._als(T)
        V = self._refit(T, A, B, V, sc, Li, n_sigma, floor)
        self.A, self.B = (np.einsum('gji,gjr->gir', Li, X.reshape(G, J, -1)).reshape(G * J, -1) for X in (A, B))
        self.Vt = np.ascontiguousarray((V * sc[:, None]).T)

    def _index(self, pi, pj, J):
        """Lookups for the products (pi, pj) and the pairs of the gain tensor."""
        G, ix = len(self.bounds), {ij: k for k, ij in enumerate(zip(pi, pj))}
        self._pi, self._pj, self._J = pi, pj, J
        self._swap = np.array([ix[j, i] for i, j in zip(pi, pj)])       # product with its two monomials exchanged
        self._of = [np.nonzero(pj == j)[0] for j in range(J)]           # products of monomial j of c, by monomial of b
        self._pair = np.zeros((G, G), int)
        self._pair[self.iu, self.ju] = np.arange(self.iu.size)

    def _column(self, T, c):
        """(G, products, 4G): the symmetric gain tensor at second group c, first group b = 0 .. G - 1."""
        out = np.empty((len(self.bounds),) + T.shape[1:], T.dtype)
        for b in range(len(out)):
            X = T[self._pair[min(b, c), max(b, c)]]
            out[b] = 0.5 * (X + X[self._swap] if b == c else X if b < c else X[self._swap])
        return out

    def _gain(self, T, p):
        """Gain (N, 4G) of the cells p (N, G, J) from T, in T's coordinates (rank 0: p = phi)."""
        out = np.zeros((len(p), T.shape[2]))
        _pair_gain(T, np.ascontiguousarray(p), self.iu, self.ju, self._pi, self._pj, out)
        return out

    def _tucker(self, T, tol=1e-3):
        """P1 (G J, r1), P3 (4G, r3) and the core C (r1, r1, r3) of T, one column of groups at a time."""
        G, J, o = len(self.bounds), self._J, T.shape[2]
        n = G * J
        rows = [(J * np.arange(G)[:, None] + np.arange(k.size)).ravel() for k in self._of]

        def grams(cs):
            S1, S3 = [np.zeros((r.size, r.size), np.float32) for r in rows], np.zeros((o, o))
            for c in cs:
                Tc = self._column(T, c)
                for S, k in zip(S1, self._of):
                    X = Tc[:, k].reshape(-1, o)
                    S += X @ X.T
                    S3 += X.T @ X
            return S1, S3

        S1, S3 = np.zeros((n, n)), np.zeros((o, o))
        for a, b in self.pool.map(grams, self._split(G, min(self.threads, 8))):     # each worker holds its own S1
            S3 += b
            for r, S in zip(rows, a):
                S1[np.ix_(r, r)] += S
        P = []
        for S in (S1, S3):
            w, v = np.linalg.eigh(S)
            P.append(v[:, ::-1][:, :_rank(np.maximum(w[::-1], 0.0), tol)].astype(np.float32))
        P1, P3 = P
        r1, r3 = P1.shape[1], P3.shape[1]

        def project(c):
            Tc = self._column(T, c) @ P3
            return np.stack([P1[r].T @ Tc[:, k].reshape(-1, r3) for r, k in zip(rows, self._of)])

        C, parts = np.zeros((r1, r1, r3), np.float32), self._split(r1, self.threads)
        for cs in self._split(G, max(1, G // 16)):
            Y = np.concatenate(list(self.pool.map(project, cs))).reshape(-1, r1 * r3)
            Pc = P1.reshape(G, J, r1)[cs].reshape(-1, r1)

            def add(i):
                C[i[0]:i[-1] + 1] += (Pc[:, i].T @ Y).reshape(i.size, r1, r3)

            list(self.pool.map(add, parts))
        return P1, P3, C, np.sqrt(np.trace(S3))

    def _als(self, T):
        """A, B, V with T ~ sum_r A_r B_r V_r, on the Tucker core of T.

        The products with the core are single precision (nearly all of the time); the R x R
        systems are solved in double."""
        P1, P3, C, nT = self._tucker(T)
        r1, r3 = P1.shape[1], P3.shape[1]
        s2 = np.array([(x.astype(float) ** 2).sum() for x in C])
        nC2, scale = s2.sum(), np.sqrt(s2)[:, None]
        rng, R = np.random.default_rng(self._seed), self.rank
        A, B = (x / np.linalg.norm(x, axis=0) for x in (rng.standard_normal((2, r1, R)) * scale))
        V = np.zeros((r3, R))
        rows = self._split(r1, 2 * self.threads)

        def solve(M, H, old, mu):
            H = H + mu * H.diagonal().mean() * np.eye(R)
            return np.linalg.solve(H, (M + mu * (H.diagonal().mean() / (1.0 + mu)) * old).T).T

        def for_V(i):
            return C[i].reshape(-1, r3).T @ (A4[i][:, None] * B4[None]).reshape(-1, R)

        def for_side(X):
            X, V4 = X.astype(np.float32), V.astype(np.float32)
            return np.concatenate(list(self.pool.map(
                lambda i: ((C[i].reshape(-1, r3) @ V4).reshape(i.size, r1, R) * X[None]).sum(1), rows)))

        best, hist = None, []
        for it in range(self.n_iter):
            mu = 1e-3 if it < 10 else 1e-5
            A4, B4 = A.astype(np.float32), B.astype(np.float32)
            MV, H = sum(self.pool.map(for_V, rows)).astype(float), (A.T @ A) * (B.T @ B)
            V = solve(MV, H, V, mu)
            err = np.sqrt(max(nC2 - 2.0 * (MV * V).sum() + (H * (V.T @ V)).sum(), 0.0)) / nT
            if not np.isfinite(err):
                break
            if best is None or err < best[0]:
                best = err, A, B, V
            hist.append(err)
            if it > 60 and hist[-1] > 0.99 * hist[-21]:
                break
            A = solve(for_side(B), (B.T @ B) * (V.T @ V), A, mu)
            B = solve(for_side(A), (A.T @ A) * (V.T @ V), B, mu)
            a, b = np.linalg.norm(A, axis=0) + 1e-300, np.linalg.norm(B, axis=0) + 1e-300
            A, B, V = A / a, B / b, V * a * b
        self.tensor_error, A, B, V = best
        return P1 @ A, P1 @ B, P3 @ V

    def _refit(self, T, A, B, V, sc, Li, n_sigma, floor, ridge=1e-6, tail=1e-3):
        """V by least squares on whole-cell rates over new mixtures, pulled to the ALS V. A group's
        error is weighed by 1 / (its loss rate in f and M + tail x the cell's)."""
        U = mixtures(self._states0, self._n_refit, self.bounds, np.random.default_rng(self._seed + 1), wmin=1e-6)
        lam, ok = fit_cells_analytic(U, np.zeros_like(U), self.bounds, floor, n_sigma)
        keep, self.rho_floor = self.rho_floor, floor
        try:
            st = self._states(U, lam, ok)
        finally:
            self.rho_floor = keep
        n, o = len(self.bounds) * self._J, T.shape[2]

        H, Y, S = 0.0, 0.0, 0.0
        for sign, (W, use) in zip((1.0, -1.0), st):
            raw = self._phi_of(W, use)
            q = np.einsum('gkj,ngj->ngk', Li, raw)
            p = q.reshape(len(U), n)
            y = np.concatenate(list(self.pool.map(lambda i: self._gain(T, q[i]), self._split(len(U), max(self.threads, len(U) // 500)))))
            loss = np.empty(raw.shape[:2] + (4,))
            _loss(raw, raw.reshape(len(U), n) @ self.Q, self.first, self.K, loss)
            H, Y, S = H + sign * (p @ A) * (p @ B), Y + sign * y, S + np.abs(loss[:, :, 0])
        D = Y - H @ V.T
        w = 1.0 / (S + tail * S.sum(1)[:, None])

        def solve(g):
            X = H * w[:, g, None]
            h = 1.0 / np.sqrt((X ** 2).mean(0) + 1e-300)
            X *= h
            M = X.T @ X
            r = slice(4 * g, 4 * g + 4)
            return (np.linalg.solve(M + ridge * M.diagonal().mean() * np.eye(len(M)), X.T @ (D[:, r] * w[:, g, None])) * h[:, None]).T

        V = V + np.concatenate(list(self.pool.map(solve, range(o // 4))))
        return V

    # -------------------------------------------------------- run time
    def _block(self, U, lam, ok, nu=None):
        N, G = U.shape[:2]
        gain, loss = [], []
        states = self._states(U, lam, ok)
        for W, use in states:
            phi = self._phi_of(W, use)
            flat, x = phi.reshape(N, -1), np.empty((N, G, 4))
            gain.append((flat @ self.A) * (flat @ self.B) if self.rank else self._gain(self.T, phi))
            _loss(phi, flat @ self.Q, self.first, self.K, x)
            _loss_beyond_range(W, use, self.gmid, self.ghalf, self.bounds, x)
            loss.append(x)
        D = gain[0] - gain[1]
        D, C = (D @ self.Vt if self.rank else D).reshape(N, G, 4), np.empty((N, G, 4))
        _realizable(D, loss[1], self.glo, self.ghi, self.gvmin, C)
        C -= loss[0]
        _relax_small(U, states[1][0], loss[1], self.relax_share, C)
        if nu is not None:                                   # the larger of f's and M's; the cell mean where neither collides
            q = [np.where(L[:, :, 0] > 0.0, L[:, :, 0] / np.maximum(W[:, :, 0], 1e-300), 0.0)
                 for L, (W, _) in zip(loss, states)]
            nu[:] = np.maximum(*q)
            nu[:] = np.where(nu > 0.0, nu, (loss[0][:, :, 0].sum(1) / U[:, :, 0].sum(1))[:, None])
        r = np.zeros(U.shape)
        r[:, :, _C4] = C
        return r
