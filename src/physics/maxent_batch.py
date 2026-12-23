"""Batched, compiled analytic-moment maxent fit for the 1-D and 2-D solvers.

`fit_cells_analytic` solves the continuous-moment maxent dual for EVERY
(cell, group) of a step in one numba call; `fit_cells_threaded` (the 2-D solver) splits the cells over
threads. It is the same algorithm as
`maxent.solve_group_newton_analytic` (same warm-start recalibration, same
Newton + backtracking line search, same relative tol / accept_floor), preceded
by the pre-fit gates (`_fittable`). It returns lam with the CONTINUOUS lam[0]
calibration; `shock_helper.generate_regular_samples` then renormalises lam[0]
onto each group's sample grid, which is the convention lam_cache, collide's
weights and the AMR split partition use.

Why a separate module: the Python solver costs ~0.7 ms per group, almost all
interpreter overhead, for what is a 5x5 Newton with ~4-5 iterations. Here it is
a few microseconds, and one call per step instead of one per group.

Deliberate difference from the old per-group Python path (removed): a cold
start (lam all zero, i.e. step 1, a freshly split child, or a group whose fit
failed last step) used to seed from a CVXPY solve on a 5^3 grid (~5 ms each). Here it seeds from the
untruncated Maxwellian (`_maxwellian_seed`), which solve_group_newton_analytic
already falls back to whenever its warm start is infeasible. The converged lam
is the same to Newton tolerance; tests/test_maxent_batch.py checks both the
warm-start equivalence and the cold-start success rate on real shock states.
"""
import math

import numpy as np
from numba import njit


@njit(cache=True, nogil=True)
def _axis_raw(lo, hi, w, beta, out):
    """out[k] = Integral_lo^hi v^k exp(-beta (v-w)^2) dv, k=0..4.
    Same recursion as maxent._axis_raw_integrals."""
    s = math.sqrt(beta)
    a = lo - w
    b = hi - w
    ea = math.exp(-beta * a * a)
    eb = math.exp(-beta * b * b)
    J0 = 0.5 * math.sqrt(math.pi / beta) * (math.erf(s * b) - math.erf(s * a))
    J1 = (ea - eb) / (2.0 * beta)
    J2 = (1.0 * J0 - (b * eb - a * ea)) / (2.0 * beta)
    J3 = (2.0 * J1 - (b * b * eb - a * a * ea)) / (2.0 * beta)
    J4 = (3.0 * J2 - (b * b * b * eb - a * a * a * ea)) / (2.0 * beta)
    w2 = w * w
    w3 = w2 * w
    out[0] = J0
    out[1] = J1 + w * J0
    out[2] = J2 + 2.0 * w * J1 + w2 * J0
    out[3] = J3 + 3.0 * w * J2 + 3.0 * w2 * J1 + w3 * J0
    out[4] = J4 + 4.0 * w * J3 + 6.0 * w2 * J2 + 4.0 * w3 * J1 + w2 * w2 * J0


@njit(cache=True, nogil=True)
def _moments(lam, bd, m, H, Ix, Iy, Iz, want_H):
    """Continuous moments m (and, if want_H, the dual Hessian H) of
    exp(lam.phi) over box bd. Mirrors maxent.analytic_moments_hessian."""
    beta = -lam[4]
    wx = lam[1] / (2.0 * beta)
    wy = lam[2] / (2.0 * beta)
    wz = lam[3] / (2.0 * beta)
    arg = lam[0] + beta * (wx * wx + wy * wy + wz * wz)
    A = math.exp(arg) if arg < 700.0 else np.inf
    _axis_raw(bd[0], bd[1], wx, beta, Ix)
    _axis_raw(bd[2], bd[3], wy, beta, Iy)
    _axis_raw(bd[4], bd[5], wz, beta, Iz)
    m[0] = A * Ix[0] * Iy[0] * Iz[0]
    m[1] = A * Ix[1] * Iy[0] * Iz[0]
    m[2] = A * Ix[0] * Iy[1] * Iz[0]
    m[3] = A * Ix[0] * Iy[0] * Iz[1]
    m[4] = A * (Ix[2] * Iy[0] * Iz[0] + Ix[0] * Iy[2] * Iz[0] + Ix[0] * Iy[0] * Iz[2])
    if not want_H:
        return
    for k in range(5):
        H[0, k] = m[k]
    H[1, 1] = A * Ix[2] * Iy[0] * Iz[0]
    H[1, 2] = A * Ix[1] * Iy[1] * Iz[0]
    H[1, 3] = A * Ix[1] * Iy[0] * Iz[1]
    H[1, 4] = A * (Ix[3] * Iy[0] * Iz[0] + Ix[1] * Iy[2] * Iz[0] + Ix[1] * Iy[0] * Iz[2])
    H[2, 2] = A * Ix[0] * Iy[2] * Iz[0]
    H[2, 3] = A * Ix[0] * Iy[1] * Iz[1]
    H[2, 4] = A * (Ix[2] * Iy[1] * Iz[0] + Ix[0] * Iy[3] * Iz[0] + Ix[0] * Iy[1] * Iz[2])
    H[3, 3] = A * Ix[0] * Iy[0] * Iz[2]
    H[3, 4] = A * (Ix[2] * Iy[0] * Iz[1] + Ix[0] * Iy[2] * Iz[1] + Ix[0] * Iy[0] * Iz[3])
    H[4, 4] = A * (Ix[4] * Iy[0] * Iz[0] + Ix[0] * Iy[4] * Iz[0] + Ix[0] * Iy[0] * Iz[4]
                   + 2.0 * (Ix[2] * Iy[2] * Iz[0] + Ix[2] * Iy[0] * Iz[2] + Ix[0] * Iy[2] * Iz[2]))
    for j in range(5):
        for k in range(j):
            H[j, k] = H[k, j]


@njit(cache=True, nogil=True)
def _solve5(H, g, x, LU, piv):
    """x = H^-1 g by LU with partial pivoting (in place, no allocation).
    Returns False on an exactly zero pivot, which is when np.linalg.solve
    (LAPACK gesv) raises LinAlgError."""
    for i in range(5):
        for j in range(5):
            LU[i, j] = H[i, j]
        piv[i] = i
    for k in range(5):
        p = k
        big = abs(LU[k, k])
        for i in range(k + 1, 5):
            if abs(LU[i, k]) > big:
                big = abs(LU[i, k])
                p = i
        if big == 0.0:
            return False
        if p != k:
            for j in range(5):
                tmp = LU[k, j]; LU[k, j] = LU[p, j]; LU[p, j] = tmp
            t = piv[k]; piv[k] = piv[p]; piv[p] = t
        for i in range(k + 1, 5):
            LU[i, k] /= LU[k, k]
            f = LU[i, k]
            for j in range(k + 1, 5):
                LU[i, j] -= f * LU[k, j]
    for i in range(5):                       # forward: L y = P g
        s = g[piv[i]]
        for j in range(i):
            s -= LU[i, j] * x[j]
        x[i] = s
    for i in range(4, -1, -1):               # back: U x = y
        s = x[i]
        for j in range(i + 1, 5):
            s -= LU[i, j] * x[j]
        x[i] = s / LU[i, i]
    return True


@njit(cache=True, nogil=True)
def _scaled_res(g, U):
    """max_j |g_j| / scale_j  (maxent.residual_scale); +inf if U unrealizable."""
    n = U[0]
    e = U[4]
    if not (n > 0.0) or not (e > 0.0):
        return np.inf
    for k in range(5):
        if not np.isfinite(U[k]):
            return np.inf
    c = math.sqrt(e / n)
    r = abs(g[0]) / n
    for k in range(1, 4):
        v = abs(g[k]) / (n * c)
        if v > r:
            r = v
    v = abs(g[4]) / e
    if v > r:
        r = v
    return r


@njit(cache=True, nogil=True)
def _seed(U, bd, lam, m, H, Ix, Iy, Iz):
    """maxent._maxwellian_seed: untruncated Maxwellian, lam[0] by continuous norm."""
    n = U[0]
    ux = U[1] / n; uy = U[2] / n; uz = U[3] / n
    T = max(2.0 * (U[4] / n - ux * ux - uy * uy - uz * uz) / 3.0, 1e-6)
    beta = 1.0 / (2.0 * T)
    lam[0] = 0.0
    lam[1] = 2 * beta * ux
    lam[2] = 2 * beta * uy
    lam[3] = 2 * beta * uz
    lam[4] = -beta
    _moments(lam, bd, m, H, Ix, Iy, Iz, False)
    lam[0] += math.log(n) - math.log(m[0])


@njit(cache=True, nogil=True)
def newton_analytic(U, lam_in, bd, lam, max_iter, tol, accept_floor):
    """Compiled solve_group_newton_analytic. Writes the result into `lam`
    (continuous lam[0] calibration); returns success."""
    m = np.empty(5); H = np.empty((5, 5))
    mt = np.empty(5); Ht = np.empty((5, 5))
    g = np.empty(5); d = np.empty(5); lt = np.empty(5)
    Ix = np.empty(5); Iy = np.empty(5); Iz = np.empty(5)
    LU = np.empty((5, 5)); piv = np.empty(5, np.int64)

    finite = True
    for k in range(5):
        lam[k] = lam_in[k]
        if not np.isfinite(lam_in[k]):
            finite = False
    if lam[4] >= 0.0 or not finite:
        _seed(U, bd, lam, m, H, Ix, Iy, Iz)
    else:
        # Recalibrate lam[0] so the continuous 0th moment ~ U[0].
        l0 = lam[0]
        lam[0] = 0.0
        _moments(lam, bd, m, H, Ix, Iy, Iz, False)
        if np.isfinite(m[0]) and m[0] > 0.0 and U[0] > 0.0:
            lam[0] = math.log(U[0]) - math.log(m[0])
        else:
            lam[0] = l0
            _seed(U, bd, lam, m, H, Ix, Iy, Iz)

    _moments(lam, bd, m, H, Ix, Iy, Iz, True)
    gn = 0.0
    for k in range(5):
        g[k] = m[k] - U[k]
        gn += g[k] * g[k]
    gn = math.sqrt(gn)

    for _ in range(max_iter):
        for k in range(5):
            if not np.isfinite(g[k]):
                return False
        if _scaled_res(g, U) < tol:
            return True
        if not _solve5(H, g, d, LU, piv):
            return _scaled_res(g, U) < accept_floor
        step = 1.0
        accepted = False
        for _ls in range(40):
            for k in range(5):
                lt[k] = lam[k] - step * d[k]
            if lt[4] < 0.0:
                _moments(lt, bd, mt, Ht, Ix, Iy, Iz, True)
                ok = True
                for k in range(5):
                    if not np.isfinite(mt[k]):
                        ok = False
                if ok:
                    gtn = 0.0
                    for k in range(5):
                        gtn += (mt[k] - U[k]) ** 2
                    gtn = math.sqrt(gtn)
                    if gtn < gn:
                        for k in range(5):
                            lam[k] = lt[k]
                            m[k] = mt[k]
                            g[k] = mt[k] - U[k]
                            for j in range(5):
                                H[k, j] = Ht[k, j]
                        gn = gtn
                        accepted = True
                        break
            step *= 0.5
        if not accepted:
            return _scaled_res(g, U) < accept_floor
    rel = _scaled_res(g, U)
    return rel < tol or rel < accept_floor


@njit(cache=True, nogil=True)
def _fittable(U, bd, rho_floor, n_sigma):
    """The gates a group must pass before it is fitted:
    density floor, realizability discriminant, mean inside the box, and a
    non-degenerate clipped_sample_window."""
    n = U[0]
    if n <= rho_floor:
        return False
    if U[4] * n - (U[1] ** 2 + U[2] ** 2 + U[3] ** 2) <= 0.0:
        return False
    ux = U[1] / n; uy = U[2] / n; uz = U[3] / n
    if not (bd[0] <= ux <= bd[1] and bd[2] <= uy <= bd[3] and bd[4] <= uz <= bd[5]):
        return False
    T = max(2.0 * (U[4] / n - ux ** 2 - uy ** 2 - uz ** 2) / 3.0, 1e-10)
    vth = math.sqrt(T)
    if min(ux + n_sigma * vth, bd[1]) <= max(ux - n_sigma * vth, bd[0]):
        return False
    if min(uy + n_sigma * vth, bd[3]) <= max(uy - n_sigma * vth, bd[2]):
        return False
    if min(uz + n_sigma * vth, bd[5]) <= max(uz - n_sigma * vth, bd[4]):
        return False
    return True


@njit(cache=True, nogil=True)
def fit_cells_analytic(U, lam_prev, bounds, rho_floor, n_sigma,
                       max_iter=50, tol=1e-10, accept_floor=1e-4):
    """Fit every (cell, group) at once.

    U        (N, G, 5)  moments
    lam_prev (N, G, 5)  warm starts (lam_cache; all-zero row = cold start)
    bounds   (G, 6)     group boxes
    Returns lam (N, G, 5) with continuous lam[0] calibration, and ok (N, G).
    Rows with ok False are zero; generate_regular_samples gives such groups
    no samples.
    """
    N, G = U.shape[0], U.shape[1]
    lam = np.zeros((N, G, 5))
    ok = np.zeros((N, G), np.bool_)
    for i in range(N):
        for gi in range(G):
            if not _fittable(U[i, gi], bounds[gi], rho_floor, n_sigma):
                continue
            if newton_analytic(U[i, gi], lam_prev[i, gi], bounds[gi], lam[i, gi],
                               max_iter, tol, accept_floor):
                ok[i, gi] = True
            else:
                lam[i, gi, :] = 0.0
    return lam, ok


def fit_cells_threaded(U, lam_prev, bounds, rho_floor, n_sigma, pool, blocks):
    """fit_cells_analytic over blocks of cells in a thread pool: same result, bit for bit."""
    ix = [(i[0], i[-1] + 1) for i in np.array_split(np.arange(len(U)), blocks) if i.size]
    out = list(pool.map(lambda i: fit_cells_analytic(U[i[0]:i[1]], lam_prev[i[0]:i[1]], bounds, rho_floor, n_sigma), ix))
    return np.concatenate([o[0] for o in out]), np.concatenate([o[1] for o in out])


@njit(cache=True)
def _group_grid(U, bd, lam, n_sigma, n_fine, gx, gy, gz, ex, ey, ez):
    """Sample nodes and separable weight factors of one group's grid, exactly
    as shock_helper.generate_regular_samples builds them (clipped_sample_window +
    midpoints, lam[0] renormalised to U[0] over the nodes). Fills gx/gy/gz and
    ex/ey/ez so that w[i,j,k] = ex[i]*ey[j]*ez[k]; returns False if the
    weight sum is not finite and positive (the group then has no samples)."""
    n = U[0]
    ux = U[1] / n; uy = U[2] / n; uz = U[3] / n
    T = max(2.0 * (U[4] / n - ux ** 2 - uy ** 2 - uz ** 2) / 3.0, 1e-10)
    vth = math.sqrt(T)
    lo = np.empty(3); hi = np.empty(3)
    u = (ux, uy, uz)
    for d in range(3):
        lo[d] = max(u[d] - n_sigma * vth, bd[2 * d])
        hi[d] = min(u[d] + n_sigma * vth, bd[2 * d + 1])
    for k in range(n_fine):
        gx[k] = lo[0] + (hi[0] - lo[0]) / n_fine * (k + 0.5)
        gy[k] = lo[1] + (hi[1] - lo[1]) / n_fine * (k + 0.5)
        gz[k] = lo[2] + (hi[2] - lo[2]) / n_fine * (k + 0.5)
        ex[k] = math.exp(lam[1] * gx[k] + lam[4] * gx[k] * gx[k])
        ey[k] = math.exp(lam[2] * gy[k] + lam[4] * gy[k] * gy[k])
        ez[k] = math.exp(lam[3] * gz[k] + lam[4] * gz[k] * gz[k])
    ssum = ex.sum() * ey.sum() * ez.sum()
    if not (np.isfinite(ssum) and ssum > 0.0):
        return False
    s = n / ssum                       # exp(lam[0]) on this grid
    for k in range(n_fine):
        ex[k] *= s
    return True


@njit(cache=True)
def _axis_sums(g, e, u, out):
    """out[k] = sum_a e[a] (g[a]-u)^k, k = 0..3."""
    for k in range(4):
        out[k] = 0.0
    for a in range(g.shape[0]):
        c = g[a] - u
        out[0] += e[a]; out[1] += e[a] * c; out[2] += e[a] * c * c; out[3] += e[a] * c * c * c


@njit(cache=True)
def cell_diagnostics(U, lam, ok, bounds, n_sigma, n_fine):
    """Tx, tau (3x3 deviatoric stress) and heat flux q for every cell from
    the maxent sample grids: the same quantities and definitions as the
    shock driver's per-cell Python diagnostics (Tx from the grid's <vx^2> and
    the moments' ux; tau, q from shock_helper.cell_stress_heatflux), without
    materialising the grids. The grid weights are a product of per-axis
    factors, so every moment is a product of 1-D sums: O(n_fine) per group.
    U (N, G, 5), lam/ok from fit_cells_analytic."""
    N, G = U.shape[0], U.shape[1]
    Tx = np.zeros(N); tau = np.zeros((N, 3, 3)); q = np.zeros((N, 3))
    gx = np.empty(n_fine); gy = np.empty(n_fine); gz = np.empty(n_fine)
    ex = np.empty(n_fine); ey = np.empty(n_fine); ez = np.empty(n_fine)
    X = np.empty(4); Y = np.empty(4); Z = np.empty(4)
    have = np.zeros(G, np.bool_)
    for i in range(N):
        # pass 1: grid mass, mean velocity, <vx^2>
        W = 0.0; Sx = 0.0; Sy = 0.0; Sz = 0.0; Sxx = 0.0
        for g in range(G):
            have[g] = ok[i, g] and _group_grid(U[i, g], bounds[g], lam[i, g], n_sigma,
                                               n_fine, gx, gy, gz, ex, ey, ez)
            if not have[g]:
                continue
            _axis_sums(gx, ex, 0.0, X); _axis_sums(gy, ey, 0.0, Y); _axis_sums(gz, ez, 0.0, Z)
            W += X[0] * Y[0] * Z[0]
            Sx += X[1] * Y[0] * Z[0]; Sy += X[0] * Y[1] * Z[0]; Sz += X[0] * Y[0] * Z[1]
            Sxx += X[2] * Y[0] * Z[0]
        rho = 0.0; rhou = 0.0
        for g in range(G):
            rho += U[i, g, 0]; rhou += U[i, g, 1]
        if rho > 0.0:
            Tx[i] = Sxx / rho - (rhou / rho) ** 2
        if W <= 0.0:
            continue
        ux = Sx / W; uy = Sy / W; uz = Sz / W
        # pass 2: central moments about the grid mean
        P = np.zeros((3, 3)); qq = np.zeros(3)
        for g in range(G):
            if not have[g]:
                continue
            _group_grid(U[i, g], bounds[g], lam[i, g], n_sigma, n_fine, gx, gy, gz, ex, ey, ez)
            _axis_sums(gx, ex, ux, X); _axis_sums(gy, ey, uy, Y); _axis_sums(gz, ez, uz, Z)
            P[0, 0] += X[2] * Y[0] * Z[0]; P[1, 1] += X[0] * Y[2] * Z[0]; P[2, 2] += X[0] * Y[0] * Z[2]
            P[0, 1] += X[1] * Y[1] * Z[0]; P[0, 2] += X[1] * Y[0] * Z[1]; P[1, 2] += X[0] * Y[1] * Z[1]
            qq[0] += 0.5 * (X[3] * Y[0] * Z[0] + X[1] * Y[2] * Z[0] + X[1] * Y[0] * Z[2])
            qq[1] += 0.5 * (X[2] * Y[1] * Z[0] + X[0] * Y[3] * Z[0] + X[0] * Y[1] * Z[2])
            qq[2] += 0.5 * (X[2] * Y[0] * Z[1] + X[0] * Y[2] * Z[1] + X[0] * Y[0] * Z[3])
        P[1, 0] = P[0, 1]; P[2, 0] = P[0, 2]; P[2, 1] = P[1, 2]
        p = (P[0, 0] + P[1, 1] + P[2, 2]) / 3.0
        for r in range(3):
            for s in range(3):
                tau[i, r, s] = P[r, s] - (p if r == s else 0.0)
            q[i, r] = qq[r]
    return Tx, tau, q
