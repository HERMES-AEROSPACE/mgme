"""Batched, compiled analytic-moment maxent fit for the 1-D and 2-D solvers.

`fit_cells_analytic` solves the continuous-moment maxent dual for EVERY
(cell, group) of a step in one numba call; `fit_cells_threaded` (the 2-D solver) splits the cells over
threads. It solves the same problem as
`maxent.solve_group_newton_analytic` to the same relative tol / accept_floor,
but with the line search on the convex dual (see `newton_analytic`), preceded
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

MAX_EVALS = 40      # of a group's moments, per fit; fits that converge need under 12
FAR = 3.0           # a peak this many 1/sqrt(beta) outside its box is integrated from the wall
GX, GW = np.polynomial.legendre.leggauss(40)


LAM4_MAX = -1e-9      # the erf moments need lam[4] below this

@njit(cache=True, nogil=True)
def _erf_diff(x0, x1):
    """erf(x1) - erf(x0), from erfc when both lie on one side: a fitted peak far
    outside its box would otherwise lose nearly all digits to cancellation."""
    if x0 > 0.0:
        return math.erfc(x0) - math.erfc(x1)
    if x1 < 0.0:
        return math.erfc(-x1) - math.erfc(-x0)
    return math.erf(x1) - math.erf(x0)


@njit(cache=True, nogil=True)
def _axis_raw(lo, hi, w, beta, out):
    """out[k] = Integral_lo^hi v^k exp(-beta (v-w)^2) dv, k=0..4.
    Same recursion as maxent._axis_raw_integrals."""
    s = math.sqrt(beta)
    a = lo - w
    b = hi - w
    ea = math.exp(-beta * a * a)
    eb = math.exp(-beta * b * b)
    J0 = 0.5 * math.sqrt(math.pi / beta) * _erf_diff(s * a, s * b)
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
def axis_about_peak(lo, hi, w, beta, t):
    """Moments of exp(-beta (v - w)^2) on [lo, hi] about a reference point r near its largest value.

    t[k] = <(v - r)^k>, k = 1..4, normalized. Returns r and log of the integral of
    exp(-beta (v - w)^2 + beta (r - w)^2). Neither overflows or underflows: r is the peak w, or the
    wall next to it when w lies more than FAR widths outside the box. There the density is an
    exponential times a slowly varying Gaussian, integrated by Gauss-Legendre in (distance x slope)."""
    x = math.sqrt(beta) * max(lo - w, w - hi)
    if x <= FAR:
        a, b = lo - w, hi - w
        ea, eb = math.exp(-beta * a * a), math.exp(-beta * b * b)
        i2 = 0.5 / beta
        J0 = 0.5 * math.sqrt(math.pi / beta) * _erf_diff(math.sqrt(beta) * a, math.sqrt(beta) * b)
        J1 = (ea - eb) * i2
        J2 = (J0 - (b * eb - a * ea)) * i2
        t[1] = J1 / J0
        t[2] = J2 / J0
        t[3] = (2.0 * J1 - (b * b * eb - a * a * ea)) * i2 / J0
        t[4] = (3.0 * J2 - (b * b * b * eb - a * a * a * ea)) * i2 / J0
        return w, math.log(J0)
    r, sign = (lo, 1.0) if w < lo else (hi, -1.0)
    g = 2.0 * beta * abs(r - w)                           # slope of the exponent at the wall
    h = 0.5 * min(g * (hi - lo), 45.0)
    c = beta / (g * g)
    s0 = s1 = s2 = s3 = s4 = 0.0
    for q in range(GX.size):
        y = h * (1.0 + GX[q])
        f = h * GW[q] * math.exp(-y - c * y * y)
        s0 += f
        f *= y; s1 += f
        f *= y; s2 += f
        f *= y; s3 += f
        f *= y; s4 += f
    d = sign / g
    t[1] = d * s1 / s0
    t[2] = d * d * s2 / s0
    t[3] = d * d * d * s3 / s0
    t[4] = d * d * d * d * s4 / s0
    return r, math.log(s0 / g)


@njit(cache=True, nogil=True)
def axis_moments(lo, hi, w, beta, out, t):
    """out[k] = <v^k>, k = 0..3, of exp(-beta (v - w)^2) on [lo, hi]. t: (5,) work array."""
    r, _ = axis_about_peak(lo, hi, w, beta, t)
    out[0] = 1.0
    out[1] = r + t[1]
    out[2] = r * r + 2.0 * r * t[1] + t[2]
    out[3] = r * r * r + 3.0 * r * r * t[1] + 3.0 * r * t[2] + t[3]


@njit(cache=True, nogil=True)
def _dual(l, bd, u, V, S, t):
    """Convex dual log Z(l) - l . target, of exp(l[:3] . c + l[3] c^2) with c = v - u: the targets
    are <c> = 0 and <c^2> = V. S[i] = mean, variance v, cov(c, c^2) / v and var(c^2) - cov(c, c^2)^2 / v
    of c on axis i. inf if not finite."""
    beta = -l[3]
    L = beta * V
    for i in range(3):
        w = l[i] / (2.0 * beta)
        r, logz = axis_about_peak(bd[2 * i] - u[i], bd[2 * i + 1] - u[i], w, beta, t)
        L += logz + r * (l[i] - beta * r)
        var = t[2] - t[1] * t[1]
        cov = t[3] - t[1] * t[2]
        if not var > 0.0:
            return np.inf
        S[i, 0] = r + t[1]
        S[i, 1] = var
        S[i, 2] = cov / var + 2.0 * r
        S[i, 3] = t[4] - t[2] * t[2] - cov * cov / var
    return L if np.isfinite(L) else np.inf


@njit(cache=True, nogil=True)
def newton_analytic(U, lam_in, bd, lam, max_iter, tol, accept_floor, decrement, W):
    """Damped Newton on the convex dual log Z(lam[1:]) - lam[1:].U[1:]/n, the
    mass fixed exactly by lam[0]. Writes the result into `lam` (continuous
    lam[0] calibration); returns success. W: (4, 5, 5) work array.

    Works in velocities c relative to the group's mean. The axes are then
    independent but for the shared c^2, so the Hessian is an arrowhead and the
    step has a closed form; and with the box integrals taken about the peak
    (axis_about_peak) nothing overflows for a cold group far from v = 0 or a mean
    next to a wall. Moments strictly realizable on the box with less energy than
    lam4 = 0 gives always have a solution.

    The line search is on the dual itself, not on the residual norm
    (solve_group_newton_analytic): the dual is convex, so a cold start takes
    ~6 moment evaluations instead of 11-17, and a group whose mean sits near
    a box edge no longer stalls for hundreds of them.

    Stops when the relative residual is below tol, or the Newton decrement
    sqrt(g.H^-1.g / n) below `decrement` (0: never), after taking the full
    step already computed there without evaluating it. In the second case
    the error left is of order decrement^2. Unlike the residual, the decrement
    accounts for the conditioning of groups with their mean near a box edge."""
    n = U[0]
    u, l, lt, d, g, t = W[0, 0], W[0, 1], W[0, 2], W[0, 3], W[0, 4], W[1, 0]
    S, St = W[2], W[3]
    V = U[4] / n
    for i in range(3):
        u[i] = U[1 + i] / n
        V -= u[i] * u[i]
        if not (bd[2 * i] < u[i] < bd[2 * i + 1]):
            return False
    if not V > 0.0:
        return False

    L = np.inf
    evals = 1
    if lam_in[4] < 0.0:
        l[3] = lam_in[4]
        for i in range(3):
            l[i] = lam_in[1 + i] + 2.0 * lam_in[4] * u[i]
        if np.isfinite(l[0] + l[1] + l[2] + l[3]):
            L = _dual(l, bd, u, V, S, t)
    if L == np.inf:                              # cold: a Maxwellian; an exponential off a wall much nearer than its width
        l[3] = -0.75 / V
        for i in range(3):
            a, b = u[i] - bd[2 * i], bd[2 * i + 1] - u[i]
            l[i] = 0.0
            if min(a, b) < 0.5 * math.sqrt(V / 3.0):
                l[i] = -1.0 / a if a < b else 1.0 / b
        L = _dual(l, bd, u, V, S, t)
        if L == np.inf:
            return False

    done = False
    for _ in range(max_iter):
        g[4] = -V                                # gradient: <c>, <c^2> - V
        g[0] = 0.0
        s4 = 0.0
        shift = 0.0
        for i in range(3):
            g[1 + i] = S[i, 0]
            g[4] += S[i, 1] + S[i, 0] * S[i, 0]
            shift += 2.0 * u[i] * S[i, 0]
            s4 += S[i, 3]
        d[3] = g[4]
        for i in range(3):
            d[3] -= S[i, 2] * g[1 + i]
        if not s4 > 0.0:
            break
        d[3] /= s4
        dec2 = g[4] * d[3]
        for i in range(3):
            d[i] = g[1 + i] / S[i, 1] - S[i, 2] * d[3]
            dec2 += g[1 + i] * d[i]
        g[4] += shift                            # the residual is measured on the raw moments
        for k in range(1, 5):
            g[k] *= n
        r = _scaled_res(g, U)
        done = r < accept_floor
        if not dec2 >= 0.0:                      # positivity lost to round-off
            break
        inside = l[3] - d[3] < 0.0
        if inside and (r < tol or dec2 < decrement * decrement):
            for k in range(4):
                l[k] -= d[k]
            done = True
            break
        step = 1.0 if inside else 0.9 * l[3] / d[3]
        accepted = False
        while evals < MAX_EVALS:
            for k in range(4):
                lt[k] = l[k] - step * d[k]
            Lt = _dual(lt, bd, u, V, St, t)
            evals += 1
            if Lt <= L - 1e-4 * step * dec2 + 1e-14 * (1.0 + abs(L)):
                for k in range(4):
                    l[k] = lt[k]
                S, St = St, S
                L = Lt
                accepted = True
                break
            step *= 0.5
        if not accepted:
            break
    if not done:
        return False
    L = _dual(l, bd, u, V, S, t)                 # back to raw velocities; L + l3 V = log Z
    if L == np.inf:
        return False
    lam[0] = math.log(n) - (L + l[3] * V)
    lam[4] = l[3]
    for i in range(3):
        lam[1 + i] = l[i] - 2.0 * l[3] * u[i]
        lam[0] += (l[3] * u[i] - l[i]) * u[i]
    return True


@njit(cache=True, nogil=True)
def _fittable(U, bd, rho_floor, n_sigma):
    """The gates a group must pass before it is fitted:
    density floor, realizability discriminant, mean inside the box, and a
    non-degenerate sample window (tested with the narrower sqrt(T): no fit yet)."""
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
                       max_iter=50, tol=1e-10, accept_floor=1e-4, decrement=0.0):
    """Fit every (cell, group) at once.

    U        (N, G, 5)  moments
    lam_prev (N, G, 5)  warm starts (lam_cache; all-zero row = cold start)
    bounds   (G, 6)     group boxes
    decrement           cheaper stopping rule, off by default (newton_analytic)
    Returns lam (N, G, 5) with continuous lam[0] calibration, and ok (N, G).
    Rows with ok False are zero; generate_regular_samples gives such groups
    no samples.
    """
    N, G = U.shape[0], U.shape[1]
    lam = np.zeros((N, G, 5))
    ok = np.zeros((N, G), np.bool_)
    W = np.empty((4, 5, 5))
    for i in range(N):
        for gi in range(G):
            if not _fittable(U[i, gi], bounds[gi], rho_floor, n_sigma):
                continue
            if newton_analytic(U[i, gi], lam_prev[i, gi], bounds[gi], lam[i, gi],
                               max_iter, tol, accept_floor, decrement, W):
                ok[i, gi] = True
            else:
                lam[i, gi, :] = 0.0
    return lam, ok


def fit_cells_threaded(U, lam_prev, bounds, rho_floor, n_sigma, pool, blocks, decrement=0.0):
    """fit_cells_analytic over blocks of cells in a thread pool: same result, bit for bit."""
    ix = [(i[0], i[-1] + 1) for i in np.array_split(np.arange(len(U)), blocks) if i.size]
    out = list(pool.map(lambda i: fit_cells_analytic(U[i[0]:i[1]], lam_prev[i[0]:i[1]], bounds, rho_floor, n_sigma,
                                                  decrement=decrement), ix))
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
    vth = math.sqrt(-1.0 / lam[4]) if lam[4] < 0.0 else math.inf
    lo = np.empty(3); hi = np.empty(3)
    u = (ux, uy, uz)
    for d in range(3):
        lo[d] = max(u[d] - n_sigma * vth, bd[2 * d])
        hi[d] = min(u[d] + n_sigma * vth, bd[2 * d + 1])
    for k in range(n_fine):
        gx[k] = lo[0] + (hi[0] - lo[0]) / n_fine * (k + 0.5)
        gy[k] = lo[1] + (hi[1] - lo[1]) / n_fine * (k + 0.5)
        gz[k] = lo[2] + (hi[2] - lo[2]) / n_fine * (k + 0.5)
        ex[k] = lam[1] * gx[k] + lam[4] * gx[k] * gx[k]
        ey[k] = lam[2] * gy[k] + lam[4] * gy[k] * gy[k]
        ez[k] = lam[3] * gz[k] + lam[4] * gz[k] * gz[k]
    for e in (ex, ey, ez):             # largest exponent factored out, as there
        e[:] = np.exp(e - e.max())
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
