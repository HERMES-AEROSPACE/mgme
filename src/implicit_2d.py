"""Implicit time step for steady 2-D flows (boltzmann_2d, integrator='implicit').

One linearized backward-Euler step in delta form:

    (1/dt + D_x Ax + D_y Ay + nu) dU - dG = R(U),    U += dU,

with R the explicit scheme's own right-hand side (minmod fluxes, walls, reservoirs,
collisions). R = 0 at the steady state whatever the matrix is, so the approximations below
change the path and not the answer:

  transport  first-order upwind differences D of each group's exact flux Jacobian,
             Ax = <vx phi phi^T> <phi phi^T>^-1, averages over the group's maxent fit;
  loss       nu, each group's own loss rate per density, from the collision model;
  gain       dG = nu dM, the change of a cell Maxwellian's group moments with the cell's
             (n, px, py, e), scaled to conserve them (a BGK model with one nu per group).

Groups have a fixed flow direction, so without dG one sweep over the cells per group solves
the system exactly: the groups moving to the wall first, then those it emits. dG couples the groups
only through s = sum_g nu_g dU_g, 4 numbers per cell, which GMRES finds with one sweep per
iteration and no collision evaluations. The predicted gain is capped (_cap) so that no group's gain
turns unphysical; without the cap thin groups stick at small negative densities.

Not time accurate: dt grows to many collision times. A step conserves only to the GMRES
tolerance and the cap; the steady state is that of the conservative explicit scheme.
Needs the freestream (kinetic) condition on every edge but y-, which may be a wall; or a single row
of cells, periodic or shifted-periodic by one cell in y (StripStep: planar and 45 degree shocks).
There a group can depend on both x neighbours, so each group's system is block tridiagonal, not a sweep.
"""
import math

import numpy as np
from numba import get_num_threads, njit, prange, set_num_threads
from scipy.sparse.linalg import LinearOperator, gmres

from .physics.maxent_batch import LAM4_MAX

XG, WG = np.polynomial.legendre.leggauss(32)
CONSERVED = (0, 1, 2, 4)        # n, px, py, e. The cell's pz is 0 in planar flow; a group's is not, with vz cuts


@njit(cache=True)
def _avg(lo, hi, w, beta, c, h, V):
    """V[k] = <((v - c)/h)^k>, k = 0..5, over exp(-beta (v-w)^2) on [lo, hi], by Gauss points on the part that
    holds the mass (no cancellation, unlike the erf recursion at order 5). h = 0: return the mean and variance."""
    p = min(max(w, lo), hi); d = abs(p - w)
    r = -d + math.sqrt(d * d + 36.0 / beta)
    a, b = max(lo, p - r), min(hi, p + r)
    m, s = 0.5 * (a + b), 0.5 * (b - a)
    V[:] = 0.0; tot = 0.0
    for q in range(len(XG)):
        v = m + s * XG[q]
        f = WG[q] * math.exp(-beta * ((v - w) ** 2 - d * d))
        tot += f
        if h == 0.0:
            V[0] += f * v; V[1] += f * v * v
        else:
            t = (v - c) / h; z = f
            for k in range(6):
                V[k] += z; z *= t
    V /= tot
    if h == 0.0:
        V[1] -= V[0] ** 2


@njit(cache=True)
def _gram(X, Y, Z, M):
    M[0, 0] = X[0]*Y[0]*Z[0]; M[0, 1] = X[1]*Y[0]*Z[0]; M[0, 2] = X[0]*Y[1]*Z[0]; M[0, 3] = X[0]*Y[0]*Z[1]
    M[0, 4] = X[2]*Y[0]*Z[0] + X[0]*Y[2]*Z[0] + X[0]*Y[0]*Z[2]
    M[1, 1] = X[2]*Y[0]*Z[0]; M[1, 2] = X[1]*Y[1]*Z[0]; M[1, 3] = X[1]*Y[0]*Z[1]
    M[1, 4] = X[3]*Y[0]*Z[0] + X[1]*Y[2]*Z[0] + X[1]*Y[0]*Z[2]
    M[2, 2] = X[0]*Y[2]*Z[0]; M[2, 3] = X[0]*Y[1]*Z[1]
    M[2, 4] = X[2]*Y[1]*Z[0] + X[0]*Y[3]*Z[0] + X[0]*Y[1]*Z[2]
    M[3, 3] = X[0]*Y[0]*Z[2]; M[3, 4] = X[2]*Y[0]*Z[1] + X[0]*Y[2]*Z[1] + X[0]*Y[0]*Z[3]
    M[4, 4] = (X[4]*Y[0]*Z[0] + X[0]*Y[4]*Z[0] + X[0]*Y[0]*Z[4]
               + 2*(X[2]*Y[2]*Z[0] + X[2]*Y[0]*Z[2] + X[0]*Y[2]*Z[2]))
    for i in range(5):
        for j in range(i):
            M[i, j] = M[j, i]


@njit(cache=True)
def _solve(M, B):
    """B <- M^-1 B for 5 rows, in place, pivoted elimination. (np.linalg inside prange is far slower here.)"""
    n, m = 5, B.shape[1]
    for k in range(n):
        p = k
        for i in range(k + 1, n):
            if abs(M[i, k]) > abs(M[p, k]): p = i
        if p != k:
            for j in range(n): M[k, j], M[p, j] = M[p, j], M[k, j]
            for j in range(m): B[k, j], B[p, j] = B[p, j], B[k, j]
        for i in range(k + 1, n):
            f = M[i, k] / M[k, k]
            for j in range(k, n): M[i, j] -= f * M[k, j]
            for j in range(m): B[i, j] -= f * B[k, j]
    for k in range(n - 1, -1, -1):
        for j in range(m):
            z = B[k, j]
            for i in range(k + 1, n): z -= M[k, i] * B[i, j]
            B[k, j] = z / M[k, k]


@njit(cache=True)
def _similar(Ti, W, T, out):
    """out = Ti W^T T."""
    for i in range(5):
        for j in range(5):
            z = 0.0
            for a in range(5):
                if Ti[i, a] != 0.0:
                    for b in range(5): z += Ti[i, a] * W[b, a] * T[b, j]
            out[i, j] = z


@njit(cache=True, parallel=True)
def jacobians(U, lam, ok, bounds):
    """Ax, Ay (N, G, 5, 5): d(flux)/dU of each group. Unfitted groups: clamped mean velocity times I, as their flux."""
    N, G = U.shape[:2]
    Ax, Ay = np.zeros((N, G, 5, 5)), np.zeros((N, G, 5, 5))
    for i in prange(N):
        X, Y, Z, P = np.empty(6), np.empty(6), np.empty(6), np.empty(6)
        M, Mx, My, T, Ti = np.empty((5, 5)), np.empty((5, 5)), np.empty((5, 5)), np.eye(5), np.eye(5)
        c, M2 = np.empty(3), np.empty((5, 5))
        for g in range(G):
            bd, l = bounds[g], lam[i, g]
            if not ok[i, g] or l[4] > LAM4_MAX or U[i, g, 0] <= 0.0:
                n = U[i, g, 0]
                ux = min(max(U[i, g, 1] / n, bd[0]), bd[1]) if n > 1e-30 else 0.5 * (bd[0] + bd[1])
                uy = min(max(U[i, g, 2] / n, bd[2]), bd[3]) if n > 1e-30 else 0.5 * (bd[2] + bd[3])
                for m in range(5):
                    Ax[i, g, m, m] = ux; Ay[i, g, m, m] = uy
                continue
            beta = -l[4]; h = 0.0
            for a in range(3):
                _avg(bd[2*a], bd[2*a+1], l[1+a] / (2*beta), beta, 0.0, 0.0, P)
                c[a] = P[0]; h += P[1]
            h = math.sqrt(h / 3)
            _avg(bd[0], bd[1], l[1] / (2*beta), beta, c[0], h, X)
            _avg(bd[2], bd[3], l[2] / (2*beta), beta, c[1], h, Y)
            _avg(bd[4], bd[5], l[3] / (2*beta), beta, c[2], h, Z)
            _gram(X, Y, Z, M)
            P[:] = 0.0
            for k in range(5): P[k] = c[0] * X[k] + h * X[k+1]
            _gram(P, Y, Z, Mx)
            for k in range(5): P[k] = c[1] * Y[k] + h * Y[k+1]
            _gram(X, P, Z, My)
            # psi = T phi, psi = [1, (v - c)/h, |v - c|^2/h^2]
            cc = c[0]**2 + c[1]**2 + c[2]**2
            for a in range(3):
                T[1+a, 0] = -c[a]/h; T[1+a, 1+a] = 1/h; T[4, 1+a] = -2*c[a]/h**2
                Ti[1+a, 0] = c[a]; Ti[1+a, 1+a] = h; Ti[4, 1+a] = 2*c[a]*h
            T[4, 0] = cc/h**2; T[4, 4] = 1/h**2; Ti[4, 0] = cc; Ti[4, 4] = h**2
            M2[:] = M
            _solve(M, Mx); _similar(Ti, Mx, T, Ax[i, g])          # Mx <- (Mx M^-1)^T, both symmetric
            _solve(M2, My); _similar(Ti, My, T, Ay[i, g])
    return Ax, Ay


@njit(cache=True, parallel=True)
def factor(Ax, Ay, nu, dt, dx, dy, px, py):
    """Inverse of every diagonal 5x5 block I/dt + nu + |Ax|/dx + |Ay|/dy."""
    out = np.empty_like(Ax)
    for i in prange(Ax.shape[0]):
        M = np.empty((5, 5))
        for j in range(Ax.shape[1]):
            for g in range(Ax.shape[2]):
                cx, cy = (1 if px[g] else -1) / dx, (1 if py[g] else -1) / dy
                for m in range(5):
                    for n in range(5):
                        M[m, n] = cx * Ax[i, j, g, m, n] + cy * Ay[i, j, g, m, n]
                        out[i, j, g, m, n] = 1.0 if m == n else 0.0
                    M[m, m] += 1.0 / dt + nu[i, j, g]
                _solve(M, out[i, j, g])
    return out


@njit(cache=True, parallel=True)
def sweep(R, Ax, Ay, Mi, dx, dy, px, py, groups, Hw, dU):
    """Solve the first-order upwind implicit system for the listed groups, cell by cell in flow order.
    Hw (Nx, G, 5): change of the wall-face flux at y = 0, the inflow of the groups moving in +y."""
    Nx, Ny = R.shape[:2]
    for q in prange(len(groups)):
        g = groups[q]
        r = np.empty(5)
        sx, sy = (1 if px[g] else -1), (1 if py[g] else -1)
        for a in range(Nx):
            i = a if sx > 0 else Nx - 1 - a
            for b in range(Ny):
                j = b if sy > 0 else Ny - 1 - b
                for m in range(5):
                    z = R[i, j, g, m]
                    if a > 0:
                        for n in range(5): z += (sx / dx) * Ax[i-sx, j, g, m, n] * dU[i-sx, j, g, n]
                    if b > 0:
                        for n in range(5): z += (sy / dy) * Ay[i, j-sy, g, m, n] * dU[i, j-sy, g, n]
                    elif sy > 0: z += Hw[i, g, m] / dy
                    r[m] = z
                for m in range(5):
                    z = 0.0
                    for n in range(5): z += Mi[i, j, g, m, n] * r[n]
                    dU[i, j, g, m] = z


@njit(cache=True, parallel=True)
def _gain(B, s, out):
    """out (Nx, Ny, G, 5) = B s."""
    for i in prange(B.shape[0]):
        for j in range(B.shape[1]):
            for g in range(B.shape[2]):
                for m in range(5):
                    z = 0.0
                    for k in range(4): z += B[i, j, g, m, k] * s[i, j, k]
                    out[i, j, g, m] = z


@njit(cache=True)
def _axis(lo, hi, u, T, m, du, dT):
    """m[k] = int v^k N(u, T) dv on [lo, hi], k = 0..4, and the derivatives of k = 0..2 to u and T."""
    r = math.sqrt(T); a, b = (lo - u) / r, (hi - u) / r; c = r / math.sqrt(2 * math.pi)
    pa, pb = c * math.exp(-0.5 * a * a), c * math.exp(-0.5 * b * b)
    m[0] = 0.5 * (math.erf(b / math.sqrt(2.0)) - math.erf(a / math.sqrt(2.0)))
    for k in range(4):
        m[k+1] = u * m[k] + (T * k * m[k-1] if k else 0.0) + pa - pb
        pa *= lo; pb *= hi
    for k in range(3):
        du[k] = (m[k+1] - u * m[k]) / T
        dT[k] = ((m[k+2] - 2 * u * m[k+1] + u * u * m[k]) / T - m[k]) / (2 * T)


@njit(cache=True, parallel=True)
def maxwell_gain(U, nu, bounds):
    """B (Nx, Ny, G, 5, 4): predicted gain change = B s, with sum_g B = the identity on (n, px, py, e)."""
    Nx, Ny, G = U.shape[:3]
    B = np.zeros((Nx, Ny, G, 5, 4))
    idx = CONSERVED
    for i in prange(Nx):
        m, du, dT = np.empty((3, 5)), np.empty((3, 3)), np.empty((3, 3))
        D, J, C, I = np.empty((5, 4)), np.zeros((4, 4)), np.empty((5, 5)), np.empty((5, 5))
        W = np.empty(4)
        for j in range(Ny):
            for k in range(4):
                W[k] = 0.0
                for g in range(G): W[k] += U[i, j, g, idx[k]]
            n, ux, uy = W[0], W[1] / W[0], W[2] / W[0]
            T = (W[3] / n - ux * ux - uy * uy) / 3
            # d(n, ux, uy, T) / d(n, px, py, e)
            J[0, 0] = 1.0; J[1, 0] = -ux / n; J[1, 1] = 1 / n; J[2, 0] = -uy / n; J[2, 2] = 1 / n
            J[3, 0] = (-W[3] / n + 2 * (ux * ux + uy * uy)) / (3 * n); J[3, 1] = -2 * ux / (3 * n); J[3, 2] = -2 * uy / (3 * n); J[3, 3] = 1 / (3 * n)
            C[:] = 0.0
            for g in range(G):
                for a in range(3): _axis(bounds[g, 2*a], bounds[g, 2*a+1], (ux, uy, 0.0)[a], T, m[a], du[a], dT[a])
                X, Y, Z = m[0], m[1], m[2]
                for c in range(4):                               # moments, then derivatives to ux, uy, T
                    D[:, c] = 0.0
                    for t in range(3 if c == 3 else 1):
                        P = dT[0] if (c == 3 and t == 0) else du[0] if c == 1 else X[:3]
                        Q = dT[1] if (c == 3 and t == 1) else du[1] if c == 2 else Y[:3]
                        R = dT[2] if (c == 3 and t == 2) else Z[:3]
                        D[0, c] += P[0]*Q[0]*R[0]; D[1, c] += P[1]*Q[0]*R[0]; D[2, c] += P[0]*Q[1]*R[0]; D[3, c] += P[0]*Q[0]*R[1]
                        D[4, c] += P[2]*Q[0]*R[0] + P[0]*Q[2]*R[0] + P[0]*Q[0]*R[2]
                for r in range(5):
                    for k in range(4):
                        z = D[r, 0] * J[0, k]
                        for c in range(1, 4): z += n * D[r, c] * J[c, k]
                        B[i, j, g, r, k] = nu[i, j, g] * z
                for r in range(4):
                    for k in range(4): C[r, k] += B[i, j, g, idx[r], k]
            C[4, 4] = 1.0; I[:] = 0.0
            for r in range(5): I[r, r] = 1.0
            _solve(C, I)
            for g in range(G):
                for r in range(5):
                    for k in range(4): D[r, k] = B[i, j, g, r, k]
                    for k in range(4):
                        z = 0.0
                        for c in range(4): z += D[r, c] * I[c, k]
                        B[i, j, g, r, k] = z
    return B


@njit(cache=True, parallel=True)
def _sum_nu(nu, d):
    """s (Nx, Ny, 4) = sum_g nu_g d_g."""
    out = np.zeros(d.shape[:2] + (4,))
    idx = CONSERVED
    for i in prange(d.shape[0]):
        for j in range(d.shape[1]):
            for g in range(d.shape[2]):
                for k in range(4): out[i, j, k] += nu[i, j, g] * d[i, j, g, idx[k]]
    return out


@njit(cache=True, parallel=True)
def _cap(P, U, K, nu, bounds, keep):
    """Shrink each group's predicted gain change P (halving) until its whole gain K + nu U + P is that of a real
    distribution on the group's box: density >= keep x the present gain's, mean velocity in the box, variance >= 0.
    Returns the number of groups changed."""
    cnt = np.zeros(P.shape[0], np.int64)
    for i in prange(P.shape[0]):
        q = np.empty(5)
        for j in range(P.shape[1]):
            for g in range(P.shape[2]):
                b = bounds[g]; t = 1.0; g0 = K[i, j, g, 0] + nu[i, j, g] * U[i, j, g, 0]
                for it in range(12):
                    for m in range(5): q[m] = K[i, j, g, m] + nu[i, j, g] * U[i, j, g, m] + t * P[i, j, g, m]
                    if (q[0] >= keep * max(g0, 0.0) and b[0] * q[0] <= q[1] <= b[1] * q[0] and b[2] * q[0] <= q[2] <= b[3] * q[0]
                            and b[4] * q[0] <= q[3] <= b[5] * q[0] and q[4] * q[0] >= q[1] * q[1] + q[2] * q[2] + q[3] * q[3]): break
                    t = 0.5 * t if it < 10 else 0.0
                if t < 1.0:
                    cnt[i] += 1
                    for m in range(5): P[i, j, g, m] *= t
    return cnt.sum()


@njit(cache=True, parallel=True)
def strip_factor(Ax, Ay, nu, dt, dx, dy, px, py, shift):
    """Block LU of a single row's systems, Ax, Ay (Nx, G, 5, 5): lower and upper blocks and inverse pivots,
    each (G, Nx, 5, 5). Upstream in y is the cell shift columns away, at the ends the edge column (shifted_rows)."""
    Nx, G = Ax.shape[:2]
    Lo, Up, Inv = np.zeros((G, Nx, 5, 5)), np.zeros((G, Nx, 5, 5)), np.zeros((G, Nx, 5, 5))
    for g in prange(G):
        sx, sy = (1 if px[g] else -1), (1 if py[g] else -1)
        D = np.empty((5, 5))
        for i in range(Nx):
            for m in range(5):
                for n in range(5):
                    D[m, n] = sx * Ax[i, g, m, n] / dx + sy * Ay[i, g, m, n] / dy
                D[m, m] += 1.0 / dt + nu[i, g]
            for k, s, A in ((i - sx, sx / dx, Ax), (min(max(i - sy * shift, 0), Nx - 1), sy / dy, Ay)):
                if not 0 <= k < Nx: continue                    # reservoir: no change
                T = D if k == i else Lo[g, i] if k < i else Up[g, i]
                for m in range(5):
                    for n in range(5): T[m, n] -= s * A[k, g, m, n]
            if i > 0:                                           # D -= Lo Inv[i-1] Up[i-1]
                for m in range(5):
                    for a in range(5):
                        z = 0.0
                        for b in range(5): z += Lo[g, i, m, b] * Inv[g, i-1, b, a]
                        for n in range(5): D[m, n] -= z * Up[g, i-1, a, n]
            for m in range(5): Inv[g, i, m, m] = 1.0
            _solve(D, Inv[g, i])
    return Lo, Up, Inv


@njit(cache=True, parallel=True)
def strip_solve(R, Lo, Up, Inv):
    """dU (Nx, G, 5) of the systems factored by strip_factor."""
    Nx, G = R.shape[:2]
    dU = np.empty_like(R)
    for g in prange(G):
        y, r = np.empty((Nx, 5)), np.empty(5)                   # y = Inv (R - Lo y_before)
        for i in range(Nx):
            for m in range(5):
                r[m] = R[i, g, m]
                if i > 0:
                    for n in range(5): r[m] -= Lo[g, i, m, n] * y[i-1, n]
            for m in range(5):
                y[i, m] = 0.0
                for n in range(5): y[i, m] += Inv[g, i, m, n] * r[n]
        for i in range(Nx - 1, -1, -1):
            for m in range(5):
                r[m] = 0.0
                if i < Nx - 1:
                    for n in range(5): r[m] += Up[g, i, m, n] * dU[i+1, g, n]
            for m in range(5):
                z = y[i, m]
                for n in range(5): z -= Inv[g, i, m, n] * r[n]
                dU[i, g, m] = z
    return dU


class ImplicitStep:
    """dU, net outflow and sweep count of one step; see the module docstring.

    wall: the WallY on y-, or None. tol, max_sweeps: of the GMRES solve. keep: smallest
    fraction of a group's present gain that the predicted change may leave."""

    def __init__(self, bounds, dx, dy, pos_x, pos_y, wall=None, tol=0.1, max_sweeps=40, keep=0.1, threads=16):
        self.bounds, self.wall = bounds, wall
        self.geom = (dx, dy, pos_x, pos_y)
        self.tol, self.max_sweeps, self.keep, self.threads = float(tol), int(max_sweeps), float(keep), int(threads)

    def __call__(self, U, lam, ok, R, dt, k=None, nu=None):
        """U, R (Nx, Ny, G, 5); lam, ok: the fit of U, per flat cell; k: the collision rates in R,
        nu (Nx, Ny, G): the loss rates per density (both None without collisions)."""
        before = get_num_threads()
        set_num_threads(min(self.threads, before))
        try:
            return self._step(U, lam, ok, R, dt, k, nu)
        finally:
            set_num_threads(before)

    def _step(self, U, lam, ok, R, dt, k, nu):
        G = U.shape[2]
        Ax, Ay = (A.reshape(U.shape + (5,)) for A in jacobians(U.reshape(-1, G, 5), lam, ok, self.bounds))
        self._factor(Ax, Ay, np.zeros(U.shape[:3]) if nu is None else nu, dt)
        if nu is None:
            dU, sweeps = self.solve(R), 1
        else:
            dU, sweeps = self._solve_coupled(U, R, k, nu)
        return dU, self.outflow(dU), sweeps

    def _factor(self, Ax, Ay, nu, dt):
        self.A = Ax, Ay, factor(Ax, Ay, nu, dt, *self.geom)

    def solve(self, R):
        """The system without dG, exactly."""
        Ax, Ay, inv = self.A
        pos_y = self.geom[3]
        dU, H = np.zeros_like(R), np.zeros((R.shape[0],) + R.shape[2:])
        sweep(R, Ax, Ay, inv, *self.geom, np.flatnonzero(~pos_y), H, dU)
        if self.wall is not None:
            H = np.ascontiguousarray(self.wall._emission(np.einsum('igab,igb->iga', Ay[:, 0], dU[:, 0])))
        sweep(R, Ax, Ay, inv, *self.geom, np.flatnonzero(pos_y), H, dU)
        return dU

    def _solve_coupled(self, U, R, k, nu):
        B = maxwell_gain(U, nu, self.bounds)
        gain, shape, sweeps = np.empty_like(R), R.shape[:2] + (4,), [2]

        def matvec(s):
            sweeps[0] += 1
            _gain(B, s.reshape(shape), gain)
            return s - _sum_nu(nu, self.solve(gain)).ravel()

        b = _sum_nu(nu, self.solve(R)).ravel()
        s, _ = gmres(LinearOperator((b.size, b.size), matvec=matvec, dtype=float), b, rtol=self.tol, atol=0.0,
                     restart=self.max_sweeps, maxiter=1)
        _gain(B, s.reshape(shape), gain)
        _cap(gain, U, k, nu, self.bounds, self.keep)
        return self.solve(R + gain), sweeps[0]

    def outflow(self, dU):
        """(5,) change of the net outflow through the edges that the matrix gives dU."""
        dx, dy, pos_x, pos_y = self.geom
        Ax, Ay, _ = self.A
        f = lambda A, d: np.einsum('igab,igb->iga', A, d)
        east, west = f(Ax[-1], dU[-1])[:, pos_x], f(Ax[0], dU[0])[:, ~pos_x]
        north, south = f(Ay[:, -1], dU[:, -1])[:, pos_y], f(Ay[:, 0], dU[:, 0])
        south = south[:, ~pos_y] if self.wall is None else self.wall.apply(south)
        return (east.sum((0, 1)) - west.sum((0, 1))) * dy + (north.sum((0, 1)) - south.sum((0, 1))) * dx


class StripStep(ImplicitStep):
    """ImplicitStep for one row of cells (Ny = 1), periodic in y up to a shift of 0 or +-1 cells in x.

    Nothing holds a shock on a strip in place: it may slide at a small constant speed. dU would then never
    vanish, and the approximate matrix would distort the shape by an amount ~ speed x dt. The driver therefore
    solves R + speed dU/dx = 0, the steady state in the frame of the shock; speed is updated by drift()."""

    def __init__(self, bounds, dx, dy, pos_x, pos_y, shift=0, **kw):
        if abs(shift) > 1:
            raise ValueError('StripStep needs a shift of at most one cell')
        super().__init__(bounds, dx, dy, pos_x, pos_y, **kw)
        self.shift, self.speed = int(shift), 0.0

    def frame(self, U):
        """Rate of change of U seen in the frame that moves with the profile, less that at rest."""
        return self.speed * np.gradient(U, self.geom[0], axis=0)

    def _factor(self, Ax, Ay, nu, dt):
        self.jac = Ax[:, 0], Ay[:, 0]
        self.A = strip_factor(*self.jac, nu[:, 0], dt, *self.geom, self.shift)

    def solve(self, R):
        return strip_solve(np.ascontiguousarray(R[:, 0]), *self.A)[:, None]

    def drift(self, U, dU):
        """Distance in x the profile moved in this step (least squares on the group densities), and the
        density change (Nx, 1, G) left without it."""
        slope = np.gradient(U[:, 0, :, 0], self.geom[0], axis=0)
        s = -(dU[:, 0, :, 0] * slope).sum() / max((slope * slope).sum(), 1e-300)
        return s, dU[..., 0] + s * slope[:, None]

    def outflow(self, dU):
        dx, dy, pos_x, pos_y = self.geom
        (Ax, Ay), d = self.jac, dU[:, 0]
        f = lambda A, i, g: np.einsum('gab,gb->a', A[i, g], d[i, g])
        out = (f(Ax, -1, pos_x) - f(Ax, 0, ~pos_x)) * dy
        if self.shift:                                          # y-flux: the last column's leaves, the edge column's enters
            every = np.ones(len(pos_y), bool)
            out += self.shift * dx * (f(Ay, -1, every) - f(Ay, 0, every))
        return out
