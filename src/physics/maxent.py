"""Maximum-entropy dual solver shared by the 0-D and 1-D drivers."""
import numpy as np


def residual_scale(U):
    """Per-component scale for the moment residual g = sum(phi w) - U.

    WHY THIS EXISTS. Both solvers used to test `||g|| < accept_floor` with an
    ABSOLUTE accept_floor=1e-4. That silently assumes the moment scale is O(1),
    which holds for a normalized 1-D shock cell and is wrong by six orders for
    a 0-D octree corner leaf: a group with mu[0]~5e-6 was accepted with a
    residual of 4.5e-5 -- NINE TIMES its entire mass -- returning success=True
    while installing weights summing to 6% of the group's real mass. The
    fallout showed up as the reconstruction's entropy DECLINING at steady
    state (transported `mu` stayed exact to 1e-15; only the fitted `w` drifted).

    A single `accept_floor * ||U||` would fix the low-mass end but not the
    other one: for a fast group ||U|| is dominated by the energy component
    (U4 ~ n u^2 >> U0), so bounding the NORM barely constrains the density
    residual -- the shock-tail mismatches of 1.1e-2 (n) / 9.3e-2 (px) recorded
    in SAMPLING_AND_FIT.md. Scaling each component by its own natural size
    handles both ends at once.

    c = sqrt(U4/U0) is the RMS speed: strictly positive whenever the group has
    mass and energy, unlike |u| which is legitimately ~0 for a centred group
    and would make the momentum scale collapse.

    Returns None when U is NOT REALIZABLE — non-positive mass or energy. That
    is not a rare edge case: MC noise in collide can transiently push a leaf
    holding ~1e-7 of the mass to U[4] <= 0. Such a group has no valid Maxent
    fit at all (a positive density cannot integrate to non-positive energy), so
    callers must REJECT it rather than fall back to an absolute bound — which
    would reinstate exactly the old behaviour on the worst-conditioned groups.
    """
    n = U[0]
    e = U[4]
    if not (n > 0.0) or not (e > 0.0) or not np.all(np.isfinite(U)):
        return None
    c = np.sqrt(e / n)
    return np.array([n, n*c, n*c, n*c, e])


def _scaled_residual(g, scale):
    """max_j |g_j| / scale_j; +inf when U is unrealizable so nothing accepts."""
    if scale is None:
        return np.inf
    return float(np.max(np.abs(g) / scale))


def solve_group_newton(x_s, y_s, z_s, U, lam, max_iter=50, tol=1e-10,
                       accept_floor=1e-4):
    """
    Solve max-entropy weights directly via Newton iterations on dual.

    Dual problem: find lambda s.t. sum_i phi_i * exp(lam . phi_i) = U.

    `tol` and `accept_floor` are RELATIVE: both are applied to
    max_j |g_j| / residual_scale(U)_j, so a group is held to the same
    accuracy whatever its mass or mean speed. See residual_scale for why an
    absolute bound was a bug rather than a tuning choice.

    The backtracking line search below still uses the plain ||g|| as its merit
    function -- that is only a descent test on a convex dual, and it is fine
    for it to disagree with the acceptance test. When it does, we return
    success=False and the caller keeps its previous fit, which is the safe
    direction; the old code instead accepted silently.

    np.errstate suppresses overflow warnings that fire when a Newton
    step lands at an extreme lam (exp argument > 709). The convergence
    check on the gradient norm naturally rejects those iterations: if
    w becomes inf/nan, g and H propagate it, np.linalg.solve raises,
    and we return success=False — the caller's stale-fit fallback keeps
    the leaf alive without poisoning subsequent steps.
    """
    n = x_s.shape[0]
    scale = residual_scale(U)

    phi = np.empty((5, n))
    phi[0] = np.ones(n)
    phi[1] = x_s
    phi[2] = y_s
    phi[3] = z_s
    phi[4] = x_s**2 + y_s**2 + z_s**2

    # Copy lam so we never mutate the caller's array. Critical: the
    # `lam -= ...` step inside the loop modifies in place, and on a
    # diverged fit (success=False) the caller would otherwise see its
    # original leaf.lam corrupted to garbage even though we returned
    # nothing. That corruption silently breaks the next step's
    # warm-start and any code that reads leaf.lam (e.g. entropy via
    # the Maxent identity S = -lam . mu).
    lam = lam.copy()

    converged = False
    with np.errstate(over='ignore', invalid='ignore'):
        # Initial state.
        w = np.exp(lam @ phi)
        if not np.all(np.isfinite(w)):
            return w, lam, False, np.full(5, np.inf)
        g = phi @ w - U
        g_norm = np.linalg.norm(g)

        for iteration in range(max_iter):
            if _scaled_residual(g, scale) < tol:
                converged = True
                break

            # Hessian: H_ij = sum(phi_i * phi_j * w)
            H = phi @ (w[:, None] * phi.T)

            try:
                delta = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                return w, lam, False, g

            # Backtracking line search on ||g||. Pure Newton (step=1) often
            # overshoots into the overflow region (lam @ phi > 709) when
            # warm-started from a stale cache; halving accepts the Newton
            # direction but tames the magnitude. Sufficient-decrease on the
            # gradient norm is appropriate here because the dual is convex.
            step = 1.0
            accepted = False
            for _ in range(20):
                lam_trial = lam - step * delta
                w_trial = np.exp(lam_trial @ phi)
                if np.all(np.isfinite(w_trial)):
                    g_trial = phi @ w_trial - U
                    if np.all(np.isfinite(g_trial)):
                        gt_norm = np.linalg.norm(g_trial)
                        if gt_norm < g_norm:
                            lam = lam_trial
                            w = w_trial
                            g = g_trial
                            g_norm = gt_norm
                            accepted = True
                            break
                step *= 0.5

            if not accepted:
                # Newton direction can't make progress even at step 2^-20.
                # Either the local Hessian is misleading (saddle / near-
                # singular) or we're at a discrete-sample-induced floor of
                # the gradient norm. Accept the fit if the residual is
                # already small enough for moment closure; bail otherwise.
                if _scaled_residual(g, scale) < accept_floor:
                    return w, lam, True, g
                return w, lam, False, g

    # Loop exited via tol (converged) or via max_iter without convergence.
    # When max_iter is hit, the gradient is sometimes stuck at a
    # discrete-sample-induced floor on noisy cells — still small RELATIVE to
    # the group's own moments and adequate for closure. Accept those instead
    # of forcing the caller to discard a usable fit. (Relative is the whole
    # point: as an absolute test this branch was what let low-mass groups
    # through with residuals many times their own mass.)
    if not converged and _scaled_residual(g, scale) < accept_floor:
        converged = True

    return w, lam, converged, g


# ──────────────────────────────────────────────────────────────────────────
# Analytic-moment maxent fit (gated alternative to the sample-sum fit above).
#
# The sample fit drives the SAMPLE-SUM moments Sum_i phi_i exp(lam.phi_i) -> U
# on an n_fine^3 grid, but calc_flux_analytical transports the CONTINUOUS erf
# moments of the same lam. The gap is the sample-quadrature error of the
# truncated Maxwellian (~1/n_fine), and it leaves the 1-D shock downstream
# density ~0.6% below Rankine-Hugoniot. This variant instead matches the
# CONTINUOUS moments  Integral phi exp(lam.phi) dv = U  over the group box, so
# <vx>_fit = I1x/I0x exactly equals U[1]/U[0] at any resolution and the
# analytic flux conserves mass/momentum/energy to Newton tolerance. It is also
# O(1) per group (no sample sums) -> cheaper than the n_fine^3 fit.
# See memory: project_shock_rh_deficit.

def _axis_raw_integrals(lo, hi, w, beta):
    """Raw 1-D moments  I_k = Integral_lo^hi v^k exp(-beta (v-w)^2) dv,
    k = 0..4. Computed from central moments J_k (integration-by-parts
    recursion) then shifted to v^k. beta>0 required."""
    import math
    s = math.sqrt(beta)
    a = lo - w
    b = hi - w
    ea = math.exp(-beta * a * a)
    eb = math.exp(-beta * b * b)
    # central moments  J_k = Integral t^k exp(-beta t^2) dt  on [a,b]
    J0 = 0.5 * math.sqrt(math.pi / beta) * (math.erf(s * b) - math.erf(s * a))
    J1 = (ea - eb) / (2.0 * beta)
    # recursion  J_k = [(k-1) J_{k-2} - (b^{k-1} eb - a^{k-1} ea)] / (2 beta)
    J2 = (1.0 * J0 - (b * eb - a * ea)) / (2.0 * beta)
    J3 = (2.0 * J1 - (b * b * eb - a * a * ea)) / (2.0 * beta)
    J4 = (3.0 * J2 - (b * b * b * eb - a * a * a * ea)) / (2.0 * beta)
    # raw moments  I_k = sum_j C(k,j) w^{k-j} J_j
    I0 = J0
    I1 = J1 + w * J0
    I2 = J2 + 2.0 * w * J1 + w * w * J0
    I3 = J3 + 3.0 * w * J2 + 3.0 * w * w * J1 + w**3 * J0
    I4 = J4 + 4.0 * w * J3 + 6.0 * w * w * J2 + 4.0 * w**3 * J1 + w**4 * J0
    return I0, I1, I2, I3, I4


def analytic_moments_hessian(lam, bounds):
    """Continuous moment vector m_j = Integral phi_j exp(lam.phi) dv and Hessian
    H_jk = Integral phi_j phi_k exp(lam.phi) dv over the velocity box
    bounds = (xlo,xhi,ylo,yhi,zlo,zhi), with phi = [1,vx,vy,vz,vx^2+vy^2+vz^2].
    f = exp(lam.phi) is a Maxwellian: beta=-lam[4]>0, centers w_j=lam_j/(2 beta),
    amplitude A=exp(lam[0]+beta*sum w^2). H is the (SPD) dual Hessian."""
    import math
    beta = -lam[4]
    wx = lam[1] / (2.0 * beta)
    wy = lam[2] / (2.0 * beta)
    wz = lam[3] / (2.0 * beta)
    _arg = lam[0] + beta * (wx * wx + wy * wy + wz * wz)
    A = math.exp(_arg) if _arg < 700.0 else float('inf')   # guard: math.exp raises where np.exp returns inf

    Ix0, Ix1, Ix2, Ix3, Ix4 = _axis_raw_integrals(bounds[0], bounds[1], wx, beta)
    Iy0, Iy1, Iy2, Iy3, Iy4 = _axis_raw_integrals(bounds[2], bounds[3], wy, beta)
    Iz0, Iz1, Iz2, Iz3, Iz4 = _axis_raw_integrals(bounds[4], bounds[5], wz, beta)

    m = np.array([
        A * Ix0 * Iy0 * Iz0,                                              # n
        A * Ix1 * Iy0 * Iz0,                                              # n ux
        A * Ix0 * Iy1 * Iz0,                                              # n uy
        A * Ix0 * Iy0 * Iz1,                                              # n uz
        A * (Ix2 * Iy0 * Iz0 + Ix0 * Iy2 * Iz0 + Ix0 * Iy0 * Iz2),       # n <v^2>
    ])

    H = np.zeros((5, 5))
    H[0, 0] = m[0]; H[0, 1] = m[1]; H[0, 2] = m[2]; H[0, 3] = m[3]; H[0, 4] = m[4]
    H[1, 1] = A * Ix2 * Iy0 * Iz0                                         # vx^2
    H[1, 2] = A * Ix1 * Iy1 * Iz0                                         # vx vy
    H[1, 3] = A * Ix1 * Iy0 * Iz1                                         # vx vz
    H[1, 4] = A * (Ix3 * Iy0 * Iz0 + Ix1 * Iy2 * Iz0 + Ix1 * Iy0 * Iz2)  # vx v^2
    H[2, 2] = A * Ix0 * Iy2 * Iz0                                         # vy^2
    H[2, 3] = A * Ix0 * Iy1 * Iz1                                         # vy vz
    H[2, 4] = A * (Ix2 * Iy1 * Iz0 + Ix0 * Iy3 * Iz0 + Ix0 * Iy1 * Iz2)  # vy v^2
    H[3, 3] = A * Ix0 * Iy0 * Iz2                                         # vz^2
    H[3, 4] = A * (Ix2 * Iy0 * Iz1 + Ix0 * Iy2 * Iz1 + Ix0 * Iy0 * Iz3)  # vz v^2
    H[4, 4] = A * (Ix4 * Iy0 * Iz0 + Ix0 * Iy4 * Iz0 + Ix0 * Iy0 * Iz4
                   + 2.0 * (Ix2 * Iy2 * Iz0 + Ix2 * Iy0 * Iz2 + Ix0 * Iy2 * Iz2))
    for j in range(5):
        for k in range(j):
            H[j, k] = H[k, j]
    return m, H


def _maxwellian_seed(U, bounds):
    """Cold-start lam from the (untruncated) Maxwellian matching U's mean and
    temperature: beta=1/(2T), lam_i=2 beta u_i, lam[4]=-beta, lam[0] by norm.
    Used when the warm-start lam is infeasible (lam[4]>=0)."""
    import math
    n = U[0]
    ux, uy, uz = U[1] / n, U[2] / n, U[3] / n
    T = max(2.0 * (U[4] / n - ux * ux - uy * uy - uz * uz) / 3.0, 1e-6)
    beta = 1.0 / (2.0 * T)
    lam = np.array([0.0, 2 * beta * ux, 2 * beta * uy, 2 * beta * uz, -beta])
    # set lam[0] so the continuous 0th moment equals n
    m, _ = analytic_moments_hessian(lam, bounds)
    lam[0] += math.log(n) - math.log(m[0])
    return lam


def solve_group_newton_analytic(U, lam, bounds, max_iter=50, tol=1e-10,
                                accept_floor=1e-4):
    """Maxent dual Newton matching the CONTINUOUS erf moments to U over the
    group box `bounds`. Returns (lam, success, residual). No sample-grid
    dependence: the converged lam reproduces Integral phi exp(lam.phi) dv = U,
    so calc_flux_analytical is exactly consistent and transport conserves.

    `tol` and `accept_floor` are RELATIVE here too (see residual_scale). The
    shock's live fit (maxent_batch.fit_cells_analytic) is a compiled copy of
    this solver and the reference it is tested against, so an absolute bound
    here would have left 1-D untouched by the fix. Its exposure is the opposite end from 0-D's: for a fast group ||U||
    is energy-dominated, so an absolute norm bound is loose on the DENSITY
    component specifically."""
    import math
    lam = lam.copy()
    scale = residual_scale(U)
    if lam[4] >= 0.0 or not np.all(np.isfinite(lam)):
        lam = _maxwellian_seed(U, bounds)
    else:
        # Recalibrate lam[0] so the continuous 0th moment ~ U[0]. A stale
        # warm start can carry an uncalibrated lam[0] that makes
        # A = exp(lam[0]+...) overflow; reset it to a sane scale (or reseed).
        probe = lam.copy(); probe[0] = 0.0
        m_unit, _ = analytic_moments_hessian(probe, bounds)
        if np.isfinite(m_unit[0]) and m_unit[0] > 0.0 and U[0] > 0.0:
            lam[0] = math.log(U[0]) - math.log(m_unit[0])
        else:
            lam = _maxwellian_seed(U, bounds)
    with np.errstate(over='ignore', invalid='ignore'):
        try:
            m, H = analytic_moments_hessian(lam, bounds)
        except (ValueError, FloatingPointError, OverflowError):
            return lam, False, np.full(5, np.inf)
        g = m - U
        g_norm = np.linalg.norm(g)
        for _ in range(max_iter):
            if not np.all(np.isfinite(g)):
                return lam, False, g
            if _scaled_residual(g, scale) < tol:
                return lam, True, g
            try:
                delta = np.linalg.solve(H, g)
            except np.linalg.LinAlgError:
                return lam, (_scaled_residual(g, scale)
                             < accept_floor), g
            step = 1.0
            accepted = False
            for _ in range(40):
                lam_t = lam - step * delta
                if lam_t[4] < 0.0:                      # feasibility: beta>0
                    try:
                        m_t, H_t = analytic_moments_hessian(lam_t, bounds)
                    except (ValueError, FloatingPointError, OverflowError):
                        m_t = None
                    if m_t is not None and np.all(np.isfinite(m_t)):
                        gt_norm = np.linalg.norm(m_t - U)
                        if gt_norm < g_norm:
                            lam, m, H, g, g_norm = lam_t, m_t, H_t, m_t - U, gt_norm
                            accepted = True
                            break
                step *= 0.5
            if not accepted:
                return lam, (_scaled_residual(g, scale)
                             < accept_floor), g
        rel = _scaled_residual(g, scale)
        return lam, (rel < tol or rel < accept_floor), g
