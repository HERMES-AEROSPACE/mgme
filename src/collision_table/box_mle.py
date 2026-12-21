"""Label-free fit of a box pair's 2-D gain density from Monte Carlo samples.

The gain density of a unit-density box pair (b, c) in the post-collision
plane (x, y) = (vx', vy') is modelled as an exponential family on the
tensor product of two 1-D piecewise-cubic layouts (the slab model's layout,
built from each axis' 4 box edges):

    log d0(x, y) = sum_{m,n} Theta[m, n] Lx_m(x) Ly_n(y) + const,

Lx_m / Ly_n = cardinal cubics on 4 Chebyshev nodes per sub-panel. Samples
enter only through the sufficient statistic

    T[m, n] = sum_i w_i Lx_m(x_i) Ly_n(y_i)   (80 x 80),

so any number of samples can be streamed. Maximum likelihood,
max <Theta, T> / sum w - log Z(Theta), is convex. Z comes from tensor
Gauss quadrature on the same panels. The total mass is not fitted: it is the
exact loss total (Lb + Lc)[0].

Samples: pre-collision velocities from a MIXTURE of heated copies of each
group (temperature x tau, tau in TAUS, same box and mean), importance
weighted by f / q_mix (bounded by 1 / pi_1), times g^(2p); isotropic
scattering; both particles land. Heated proposals put samples in the tails
that the unit-temperature process almost never reaches.
"""
import math
import time

import numpy as np
from scipy import optimize, special

from .box_labels import BoxGroup

Q = 3
TN = np.cos(np.pi * (np.arange(Q + 1) + 0.5) / (Q + 1))[::-1]
LEV_R = 0.25
NPI = 4
TAUS = np.array([1.0, 2.0, 4.0, 8.0])
PIS = np.array([0.4, 0.3, 0.2, 0.1])


# ------------------------------------------------------------ 1-D layouts

def axis_layout(edges4, scale, LT=10.0, npi=NPI):
    """Sub-panel edges from the 4 box edges of one axis (zero-length
    intervals dropped) with tails LT * scale."""
    e = np.unique(np.round(np.sort(edges4), 12))
    kn = np.concatenate([[e[0] - LT * scale], e, [e[-1] + LT * scale]])
    pe = [kn[0]]
    for a, b in zip(kn[:-1], kn[1:]):
        h = 0.5 * (b - a)
        if npi == 4:
            pe += [a + LEV_R * h, a + h, b - LEV_R * h, b]
        else:   # npi sub-panels graded geometrically toward both ends (ratio 2)
            k = npi // 2
            fr = np.cumsum(2.0 ** np.arange(k))
            fr = fr / fr[-1]                      # (0, 1] fractions of the half-width
            pe += list(a + h * fr[:-1]) + [a + h] + list(b - h * fr[:-1][::-1]) + [b]
    return np.array(pe)


def _lagrange(t):
    """(N, Q+1) cardinal Lagrange values on TN at local t in [-1, 1]."""
    L = np.ones((t.size, Q + 1))
    for j in range(Q + 1):
        for k in range(Q + 1):
            if k != j:
                L[:, j] *= (t - TN[k]) / (TN[j] - TN[k])
    return L


def basis(pe, x):
    """Panel index (N,) and local cardinal values (N, Q+1) for points x
    (index -1 outside the layout)."""
    i = np.searchsorted(pe, x, side='right') - 1
    ok = (i >= 0) & (i < pe.size - 1)
    ic = np.clip(i, 0, pe.size - 2)
    a, b = pe[ic], pe[ic + 1]
    t = 2.0 * (x - a) / (b - a) - 1.0
    return np.where(ok, ic, -1), _lagrange(t)


def node_x(pe):
    mid = 0.5 * (pe[1:] + pe[:-1])
    half = 0.5 * (pe[1:] - pe[:-1])
    return (mid[:, None] + half[:, None] * TN[None, :]).ravel()


def quad_matrix(pe, q=8):
    """Gauss points, weights and the dense basis matrix Phi (Nq, Nnodes)."""
    gx, gw = np.polynomial.legendre.leggauss(q)
    npan = pe.size - 1
    X, W, P = [], [], []
    for k in range(npan):
        a, b = pe[k], pe[k + 1]
        X.append(0.5 * (a + b) + 0.5 * (b - a) * gx); W.append(0.5 * (b - a) * gw)
        P.append(np.full(q, k))
    X, W, P = np.concatenate(X), np.concatenate(W), np.concatenate(P)
    Phi = np.zeros((X.size, npan * (Q + 1)))
    wid = pe[P + 1] - pe[P]
    L = _lagrange(np.where(wid > 0, 2.0 * (X - pe[P]) / np.where(wid > 0, wid, 1.0) - 1.0, 0.0))
    for j in range(Q + 1):
        Phi[np.arange(X.size), P * (Q + 1) + j] = L[:, j]
    return X, W, Phi


# --------------------------------------------------------------- sampling

def _tn_logZ(a, b, m, s):
    al, be = (a - m) / s, (b - m) / s
    if al > 0:
        return float(np.log(special.ndtr(-al) - special.ndtr(-be)))
    return float(np.log(special.ndtr(be) - special.ndtr(al)))


def _sample_tn(rng, a, b, m, s, N):
    lo, hi = special.ndtr((a - m) / s), special.ndtr((b - m) / s)
    if hi - lo > 1e-10:
        u = lo + (hi - lo) * rng.random(N)
        return m + s * special.ndtri(np.clip(u, 1e-300, 1 - 1e-16))
    lo, hi = special.ndtr(-(b - m) / s), special.ndtr(-(a - m) / s)
    return m - s * special.ndtri(lo + (hi - lo) * rng.random(N))


def _log_tn(x, a, b, m, s, lZ):
    return -0.5 * ((x - m) / s) ** 2 - math.log(s * math.sqrt(2 * math.pi)) - lZ


def _sample_group(rng, g, N):
    """Velocities (N, 3) from the heated mixture, and log f - log q_mix."""
    s = math.sqrt(g.T)
    comp = rng.choice(len(TAUS), N, p=PIS)
    v = np.empty((N, 3))
    for k, tau in enumerate(TAUS):
        idx = np.where(comp == k)[0]
        st = s * math.sqrt(tau)
        v[idx, 0] = _sample_tn(rng, g.ax, g.bx, g.mx, st, idx.size)
        v[idx, 1] = _sample_tn(rng, g.ay, g.by, g.my, st, idx.size)
        v[idx, 2] = st * rng.standard_normal(idx.size)
    logq = []
    for tau in TAUS:
        st = s * math.sqrt(tau)
        lq = (_log_tn(v[:, 0], g.ax, g.bx, g.mx, st, _tn_logZ(g.ax, g.bx, g.mx, st))
              + _log_tn(v[:, 1], g.ay, g.by, g.my, st, _tn_logZ(g.ay, g.by, g.my, st))
              - 0.5 * (v[:, 2] / st) ** 2 - math.log(st * math.sqrt(2 * math.pi)))
        logq.append(lq)
    logq = special.logsumexp(np.array(logq) + np.log(PIS)[:, None], axis=0)
    lf = (_log_tn(v[:, 0], g.ax, g.bx, g.mx, s, _tn_logZ(g.ax, g.bx, g.mx, s))
          + _log_tn(v[:, 1], g.ay, g.by, g.my, s, _tn_logZ(g.ay, g.by, g.my, s))
          - 0.5 * (v[:, 2] / s) ** 2 - math.log(s * math.sqrt(2 * math.pi)))
    return v, lf - logq


def suff_stats(gb, gc, omega, pex, pey, N, seed, chunk=1_000_000):
    """T (nx, ny) node matrix and sum of weights from N sampled pairs."""
    rng = np.random.default_rng(seed)
    p = 1.0 - omega
    nxn, nyn = (pex.size - 1) * (Q + 1), (pey.size - 1) * (Q + 1)
    T = np.zeros((nxn, nyn))
    wsum = 0.0
    done = 0
    while done < N:
        m = min(chunk, N - done)
        v, lb = _sample_group(rng, gb, m)
        w, lc = _sample_group(rng, gc, m)
        g = np.linalg.norm(w - v, axis=1)
        W = np.exp(lb + lc) * g ** (2 * p)
        V = 0.5 * (v + w)
        nv = rng.standard_normal((m, 3)); nv /= np.linalg.norm(nv, axis=1)[:, None]
        for sg in (1.0, -1.0):
            P = V + sg * 0.5 * g[:, None] * nv
            ix, Lx = basis(pex, P[:, 0])
            iy, Ly = basis(pey, P[:, 1])
            ok = (ix >= 0) & (iy >= 0)
            Wk = W[ok]
            rx = ix[ok] * (Q + 1); ry = iy[ok] * (Q + 1)
            Lxo, Lyo = Lx[ok], Ly[ok]
            for a in range(Q + 1):
                for b in range(Q + 1):
                    T += np.bincount((rx + a) * nyn + (ry + b), Wk * Lxo[:, a] * Lyo[:, b],
                                     nxn * nyn).reshape(nxn, nyn)
            wsum += Wk.sum()
        done += m
    return T, wsum


# -------------------------------------------------------------------- fit

class PairDensity:
    """Fitted exponential-family density for one pair."""

    def __init__(self, pex, pey, Theta, logZ, mass):
        self.pex, self.pey, self.Theta, self.logZ, self.mass = pex, pey, Theta, logZ, mass

    def log_density(self, x, y):
        x, y = np.broadcast_arrays(np.asarray(x, float), np.asarray(y, float))
        shape = x.shape
        x, y = x.ravel(), y.ravel()
        ix, Lx = basis(self.pex, x)
        iy, Ly = basis(self.pey, y)
        out = np.full(x.size, -np.inf)
        ok = (ix >= 0) & (iy >= 0)
        f = np.zeros(ok.sum())
        for a in range(Q + 1):
            for b in range(Q + 1):
                f += self.Theta[ix[ok] * (Q + 1) + a, iy[ok] * (Q + 1) + b] * Lx[ok, a] * Ly[ok, b]
        out[ok] = f - self.logZ + math.log(self.mass)
        return out.reshape(shape)

    def cell_integrals(self, xe, ye, q=12):
        """Mass in each cell of the grid xe x ye (Gauss q x q per cell)."""
        gx, gw = np.polynomial.legendre.leggauss(q)
        xs = (0.5 * (xe[1:] + xe[:-1])[:, None] + 0.5 * np.diff(xe)[:, None] * gx).ravel()
        wx = (0.5 * np.diff(xe)[:, None] * gw).ravel()
        ys = (0.5 * (ye[1:] + ye[:-1])[:, None] + 0.5 * np.diff(ye)[:, None] * gx).ravel()
        wy = (0.5 * np.diff(ye)[:, None] * gw).ravel()
        X, Y = np.meshgrid(xs, ys, indexing='ij')
        v = np.outer(wx, wy) * np.exp(self.log_density(X, Y))
        return v.reshape(xe.size - 1, q, ye.size - 1, q).sum(axis=(1, 3))


def fit(T, wsum, pex, pey, mass, ridge=1e-8, q=8, maxiter=3000, verbose=False):
    """Convex ML fit of Theta from the sufficient statistic T."""
    Xq, Wx, Px = quad_matrix(pex, q)
    Yq, Wy, Py = quad_matrix(pey, q)
    Wxy = np.outer(Wx, Wy)
    That = T / wsum
    # start: Gaussian from the sample moments implied by T (nodes carry the quadratic)
    xn, yn = node_x(pex), node_x(pey)
    mx = (That.sum(1) @ xn) / That.sum(); my = (That.sum(0) @ yn) / That.sum()
    vx = (That.sum(1) @ (xn - mx) ** 2) / That.sum(); vy = (That.sum(0) @ (yn - my) ** 2) / That.sum()
    Theta0 = -0.5 * ((xn[:, None] - mx) ** 2 / max(vx, 1e-3) + (yn[None, :] - my) ** 2 / max(vy, 1e-3))
    shape = Theta0.shape

    def fg(th):
        Th = th.reshape(shape)
        F = Px @ Th @ Py.T
        Fm = F[Wxy > 0].max()          # zero-weight (zero-width panel) points excluded
        E = Wxy * np.exp(F - Fm)
        Z = E.sum()
        logZ = math.log(Z) + Fm
        G = Px.T @ (E / Z) @ Py
        d = Th - Theta0
        val = -(Th * That).sum() + logZ + 0.5 * ridge * (d * d).sum()
        grad = -That + G + ridge * d
        return val, grad.ravel()

    t0 = time.perf_counter()
    res = optimize.minimize(fg, Theta0.ravel(), jac=True, method='L-BFGS-B',
                            options=dict(maxiter=maxiter, maxcor=50, ftol=1e-15, gtol=1e-10))
    Th = res.x.reshape(shape)
    F = Px @ Th @ Py.T
    Fm = F[Wxy > 0].max()
    logZ = math.log((Wxy * np.exp(F - Fm)).sum()) + Fm
    if verbose:
        print(f'  fit: {res.nit} it, {time.perf_counter() - t0:.1f} s, |grad| {np.abs(res.jac).max():.1e}, {res.message}')
    return PairDensity(pex, pey, Th, logZ, mass)


def fit_newton(T, wsum, pex, pey, mass, ridge=1e-8, q=8, iters=60, tol=1e-12, verbose=False):
    """Newton's method on the same convex objective. Newton is invariant to
    parameter scaling, so tail parameters (mass ~e^-20) converge as fast as
    bulk ones; first-order methods stop before they move. Hessian =
    Cov_model[L_m L_n, L_m' L_n'], built with Khatri-Rao products."""
    Xq, Wx, Px = quad_matrix(pex, q)
    Yq, Wy, Py = quad_matrix(pey, q)
    Wxy = np.outer(Wx, Wy)
    nx, ny = Px.shape[1], Py.shape[1]
    That = T / wsum
    xn, yn = node_x(pex), node_x(pey)
    mx = (That.sum(1) @ xn) / That.sum(); my = (That.sum(0) @ yn) / That.sum()
    vx = (That.sum(1) @ (xn - mx) ** 2) / That.sum(); vy = (That.sum(0) @ (yn - my) ** 2) / That.sum()
    Th = -0.5 * ((xn[:, None] - mx) ** 2 / max(vx, 1e-3) + (yn[None, :] - my) ** 2 / max(vy, 1e-3))
    Th0 = Th.copy()
    Kx = (Px[:, :, None] * Px[:, None, :]).reshape(Px.shape[0], nx * nx)
    Ky = (Py[:, :, None] * Py[:, None, :]).reshape(Py.shape[0], ny * ny)

    def obj(Th):
        F = Px @ Th @ Py.T
        Fm = F[Wxy > 0].max()          # zero-weight (zero-width panel) points excluded
        E = Wxy * np.exp(F - Fm)
        Z = E.sum()
        d = Th - Th0
        return -(Th * That).sum() + math.log(Z) + Fm + 0.5 * ridge * (d * d).sum(), E / Z

    t0 = time.perf_counter()
    val, Pm = obj(Th)
    for it in range(iters):
        G = Px.T @ Pm @ Py                              # model moments (nx, ny)
        grad = -That + G + ridge * (Th - Th0)
        H4 = (Kx.T @ Pm @ Ky).reshape(nx, nx, ny, ny)   # E[Lm Lm' Ln Ln']
        H = H4.transpose(0, 2, 1, 3).reshape(nx * ny, nx * ny) - np.outer(G.ravel(), G.ravel())
        H[np.diag_indices_from(H)] += ridge + 1e-300
        try:
            step = -np.linalg.solve(H, grad.ravel())
        except np.linalg.LinAlgError:
            step = -np.linalg.lstsq(H, grad.ravel(), rcond=1e-14)[0]
        dec = -grad.ravel() @ step
        t = 1.0
        while True:
            Tn = Th + t * step.reshape(nx, ny)
            vn, Pn = obj(Tn)
            if vn <= val - 1e-4 * t * dec or t < 1e-6:
                break
            t *= 0.5
        Th, val, Pm = Tn, vn, Pn
        if verbose:
            print(f'    newton {it}: obj {val:.12e}  decrement {dec:.2e}  step {t:.3g}', flush=True)
        if dec < tol:
            break
    F = Px @ Th @ Py.T
    Fm = F[Wxy > 0].max()
    logZ = math.log((Wxy * np.exp(F - Fm)).sum()) + Fm
    if verbose:
        print(f'  newton fit: {it + 1} it, {time.perf_counter() - t0:.1f} s, decrement {dec:.1e}')
    return PairDensity(pex, pey, Th, logZ, mass)


def fit_newton_cg(T, wsum, pex, pey, mass, ridge=1e-8, q=8, iters=80, tol=1e-12, cg_tol=1e-10,
                  cg_max=2000, verbose=False):
    """Newton's method with the step from preconditioned CG: Hessian-vector
    products use the tensor structure (H v = Px^T (P o Px V Py^T) Py - G <G, V>),
    and the Jacobi preconditioner diag H = (Px^2)^T P (Py^2) - G^2 puts tail
    and bulk parameters on the same scale. Scales to layouts far beyond what
    dense Newton can factor."""
    Xq, Wx, Px = quad_matrix(pex, q)
    Yq, Wy, Py = quad_matrix(pey, q)
    Wxy = np.outer(Wx, Wy)
    nx, ny = Px.shape[1], Py.shape[1]
    That = T / wsum
    xn, yn = node_x(pex), node_x(pey)
    mx = (That.sum(1) @ xn) / That.sum(); my = (That.sum(0) @ yn) / That.sum()
    vx = (That.sum(1) @ (xn - mx) ** 2) / That.sum(); vy = (That.sum(0) @ (yn - my) ** 2) / That.sum()
    Th = -0.5 * ((xn[:, None] - mx) ** 2 / max(vx, 1e-3) + (yn[None, :] - my) ** 2 / max(vy, 1e-3))
    Th0 = Th.copy()
    Px2, Py2 = Px ** 2, Py ** 2

    def obj(Th):
        F = Px @ Th @ Py.T
        Fm = F[Wxy > 0].max()          # zero-weight (zero-width panel) points excluded
        E = Wxy * np.exp(F - Fm)
        Z = E.sum()
        d = Th - Th0
        return -(Th * That).sum() + math.log(Z) + Fm + 0.5 * ridge * (d * d).sum(), E / Z

    t0 = time.perf_counter()
    val, Pm = obj(Th)
    ncg = 0
    for it in range(iters):
        G = Px.T @ Pm @ Py
        grad = -That + G + ridge * (Th - Th0)
        Dg = Px2.T @ Pm @ Py2 - G * G + ridge
        Dg = np.maximum(Dg, 1e-300)

        def Hv(V):
            return Px.T @ (Pm * (Px @ V @ Py.T)) @ Py - G * (G * V).sum() + ridge * V

        # preconditioned CG on H s = -grad
        s = np.zeros_like(Th)
        r = -grad.copy()
        z = r / Dg
        p = z.copy()
        rz = (r * z).sum()
        r0 = math.sqrt((r * r / Dg).sum())
        for k in range(cg_max):
            Ap = Hv(p)
            a = rz / (p * Ap).sum()
            s += a * p
            r -= a * Ap
            if math.sqrt((r * r / Dg).sum()) < cg_tol * r0:
                break
            z = r / Dg
            rzn = (r * z).sum()
            p = z + (rzn / rz) * p
            rz = rzn
        ncg += k + 1
        dec = -(grad * s).sum()
        t = 1.0
        while True:
            Tn = Th + t * s
            vn, Pn = obj(Tn)
            if vn <= val - 1e-4 * t * dec or t < 1e-6:
                break
            t *= 0.5
        Th, val, Pm = Tn, vn, Pn
        if verbose:
            print(f'    newton-cg {it}: obj {val:.12e}  decrement {dec:.2e}  step {t:.3g}  cg {k + 1}', flush=True)
        if dec < tol:
            break
    F = Px @ Th @ Py.T
    Fm = F[Wxy > 0].max()
    logZ = math.log((Wxy * np.exp(F - Fm)).sum()) + Fm
    if verbose:
        print(f'  newton-cg fit: {it + 1} it, {ncg} CG, {time.perf_counter() - t0:.1f} s, decrement {dec:.1e}')
    return PairDensity(pex, pey, Th, logZ, mass)
