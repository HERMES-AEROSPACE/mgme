"""1-D shock helpers: analytic IC moments, analytic maxent flux, KT
transport, per-cell sample grids and stress/heat-flux diagnostics."""
from numba import jit
import numpy as np
import math
from scipy import special

from .physics.grid import clipped_sample_window, sample_nodes


def _maxwellian_moments_box(n, u, T, xlo, xhi, ylo, yhi, zlo, zhi):
    """Analytic five-moment integral of a Maxwellian f(v) =
    n*(b/π)^1.5 * exp(-b*((vx-u)^2 + vy^2 + vz^2)) with b=1/T, over the
    velocity box [xlo,xhi]×[ylo,yhi]×[zlo,zhi]. Returns
    mu = [n, n*ux, n*uy, n*uz, n*<|v|^2>] for the truncated distribution
    via erf-based integrals. Reproduces calc_moment for a Maxwellian f
    *without* discretization error — needed because trapezoidal sums on
    integer-sliced velocity grids leak ~1 grid-cell of mass per partition
    boundary, which compounds badly as the AMR refines."""
    b = 1.0 / T
    A = n * (b / np.pi)**1.5

    sb = np.sqrt(b)
    spi4b = np.sqrt(np.pi / (4 * b))
    inv2b = 1.0 / (2 * b)

    def I_shifted(lo, hi, w):
        # ∫ (v-w)^k exp(-b*(v-w)^2) dv from lo to hi, for k=0,1,2
        sLo = sb * (lo - w); sHi = sb * (hi - w)
        I0 = spi4b * (special.erf(sHi) - special.erf(sLo))
        e_lo = np.exp(-sLo**2); e_hi = np.exp(-sHi**2)
        I1 = (e_lo - e_hi) * inv2b
        I2 = inv2b * (I0 + (lo - w) * e_lo - (hi - w) * e_hi)
        return I0, I1, I2

    Ix0, Ix1s, Ix2s = I_shifted(xlo, xhi, u)
    Iy0, Iy1s, Iy2s = I_shifted(ylo, yhi, 0.0)
    Iz0, Iz1s, Iz2s = I_shifted(zlo, zhi, 0.0)

    # Convert (v-w)^k integrals into v^k integrals
    Ix1 = Ix1s + u * Ix0
    Ix2 = Ix2s + 2 * u * Ix1s + u * u * Ix0
    Iy1, Iy2 = Iy1s, Iy2s   # peak at 0
    Iz1, Iz2 = Iz1s, Iz2s

    mu = np.zeros(5)
    mu[0] = A * Ix0 * Iy0 * Iz0
    mu[1] = A * Ix1 * Iy0 * Iz0
    mu[2] = A * Ix0 * Iy1 * Iz0
    mu[3] = A * Ix0 * Iy0 * Iz1
    mu[4] = A * (Ix2 * Iy0 * Iz0 + Ix0 * Iy2 * Iz0 + Ix0 * Iy0 * Iz2)
    return mu


def ic_analytic(n_val, u_val, T_val, numXj, leaf_bounds):
    """Analytic IC integration: per-cell Maxwellian moments over each
    leaf's velocity box. Drop-in replacement for ic() that is conservative
    across arbitrary leaf partitions. leaf_bounds is (num_groups, 6)
    [xlo, xhi, ylo, yhi, zlo, zhi] in continuous velocity units."""
    num_groups = leaf_bounds.shape[0]
    U0 = np.zeros((numXj, num_groups, 5))
    for c in range(numXj):
        for g in range(num_groups):
            U0[c, g] = _maxwellian_moments_box(
                n_val[c], u_val[c], T_val[c],
                leaf_bounds[g, 0], leaf_bounds[g, 1],
                leaf_bounds[g, 2], leaf_bounds[g, 3],
                leaf_bounds[g, 4], leaf_bounds[g, 5])
    return U0


@jit(nopython=True)
def _fallback_flux(U, xlo, xhi, transverse, out):
    """Advective x-flux u_c U of a group with mass but no usable fit, where
    u_c = its mean vx clamped into its box [xlo, xhi]. Exact mass flux
    whenever the mean is inside the box. The clamp matters: such groups are
    often tiny with noise-dominated moments (measured, Ma7: n ~ 1e-12 with
    ux ~ 7.5e3 in a box spanning -4.6..-2.3), and an unclamped Euler flux
    overflowed; it also gives the flux the box's sign, which upwinding
    assumes."""
    n = U[0]
    if not n > 1e-30:          # also skips denormals
        return
    uc = min(max(U[1] / n, xlo), xhi)
    out[0] = uc * n
    out[1] = uc * U[1]
    if transverse:
        out[2] = uc * U[2]
    out[4] = uc * U[4]


@jit(nopython=True)
def calc_flux_analytical(lam_cache, bounds_list, num_groups, U_i, transverse=False,
                         fallback=False):
    """Per-group x-flux of [n, px, py, pz, e] from each group's maxent fit.

    transverse=False (the shock) leaves the py/pz fluxes at zero: by planar
    symmetry they vanish, so carrying them only transports noise. Couette
    needs py, so transverse=True computes the py flux; pz stays zero (no
    z-shear in a 1-D wall problem).

    fallback=False gives a group with no usable fit (lam[4] >= 0, i.e. the
    fit failed; density below 1e-5; mean outside its box) ZERO flux. That is
    harmless under the KT flux, whose a_plus (U_R - U_L) term still diffuses
    the group, but under flux='upwind' such a group receives mass from its
    upwind neighbour and never passes it on: measured, a Ma7 12g tail group
    whose mean sat just below its box grew 0.13 -> 0.32 in one cell. With
    fallback=True it gets _fallback_flux (advection at its box-clamped mean).
    """
    flux = np.zeros((num_groups, 5))

    for g in range(num_groups):
        lam = lam_cache[g]
        if lam[4] >= 0.0 or U_i[g, 0] < 1e-5:
            if fallback:
                _fallback_flux(U_i[g], bounds_list[g, 0], bounds_list[g, 1], transverse, flux[g])
            continue

        beta = -lam[4]
        wx   = -lam[1] / (2.0 * lam[4])
        wy   = -lam[2] / (2.0 * lam[4])
        wz   = -lam[3] / (2.0 * lam[4])

        xlo = bounds_list[g, 0];  xhi = bounds_list[g, 1]
        ylo = bounds_list[g, 2];  yhi = bounds_list[g, 3]
        zlo = bounds_list[g, 4];  zhi = bounds_list[g, 5]

        # --- x ---
        ax = xlo - wx;  bx = xhi - wx
        eax = np.exp(-beta * ax**2)
        ebx = np.exp(-beta * bx**2)
        erf_x = math.erf(np.sqrt(beta) * bx) - math.erf(np.sqrt(beta) * ax)
        exp_x = eax - ebx

        I0x = 0.5 * np.sqrt(np.pi / beta) * erf_x
        I1x = wx * I0x + 1.0 / (2.0 * beta) * exp_x
        I2x = (wx**2 * I0x
               + (wx / beta) * exp_x
               + 1.0 / (2.0 * beta) * (ax * eax - bx * ebx)
               + 0.5 * np.sqrt(np.pi / beta) * 1.0 / (2.0 * beta) * erf_x)
        I3x = (wx**3 * I0x
               + (3.0*wx**2/(2.0*beta) + 1.0/(2.0*beta**2)) * exp_x
               + 3.0*wx * 0.5*np.sqrt(np.pi / beta) * 1.0 / (2.0 * beta) * erf_x
               + 1.0 / (2.0 * beta) * ((ax**2 + 3.0*wx*ax) * eax - (bx**2 + 3.0*wx*bx) * ebx))

        # --- y ---
        ay = ylo - wy;  by = yhi - wy
        eay = np.exp(-beta * ay**2)
        eby = np.exp(-beta * by**2)
        erf_y = math.erf(np.sqrt(beta) * by) - math.erf(np.sqrt(beta) * ay)
        exp_y = eay - eby

        I0y = 0.5 * np.sqrt(np.pi / beta) * erf_y
        I1y = wy * I0y + 1.0 / (2.0 * beta) * exp_y
        I2y = (wy**2 * I0y
               + (wy / beta) * exp_y
               + 1.0 / (2.0 * beta) * (ay * eay - by * eby)
               + 0.5 * np.sqrt(np.pi / beta) * 1.0 / (2.0 * beta) * erf_y)

        # --- z ---
        az = zlo - wz;  bz = zhi - wz
        eaz = np.exp(-beta * az**2)
        ebz = np.exp(-beta * bz**2)
        erf_z = math.erf(np.sqrt(beta) * bz) - math.erf(np.sqrt(beta) * az)
        exp_z = eaz - ebz

        I0z = 0.5 * np.sqrt(np.pi / beta) * erf_z
        I1z = wz * I0z + 1.0 / (2.0 * beta) * exp_z
        I2z = (wz**2 * I0z
               + (wz / beta) * exp_z
               + 1.0 / (2.0 * beta) * (az * eaz - bz * ebz)
               + 0.5 * np.sqrt(np.pi / beta) * 1.0 / (2.0 * beta) * erf_z)

        # Skip if mean velocity is outside group bounds (erf_x/y/z ≈ 0 → I0 = 0)
        if I0x <= 0.0 or I0y <= 0.0 or I0z <= 0.0:
            if fallback:
                _fallback_flux(U_i[g], bounds_list[g, 0], bounds_list[g, 1], transverse, flux[g])
            continue

        # A from known density
        A = U_i[g, 0] / (I0x * I0y * I0z)

        flux[g, 0] = A * I1x * I0y * I0z
        flux[g, 1] = A * I2x * I0y * I0z
        if transverse:
            flux[g, 2] = A * I1x * I1y * I0z
        flux[g, 3] = 0.0#A * I1x * I0y * I1z
        flux[g, 4] = A * (I3x * I0y * I0z + I1x * I2y * I0z + I1x * I0y * I2z)

    return flux

# Flux limiter function.
def minmod3(a, b, c):  
    all_positive = (a > 0) & (b > 0) & (c > 0)
    all_negative = (a < 0) & (b < 0) & (c < 0)
    
    result = np.where(all_positive, np.minimum(np.minimum(a, b), c),
            np.where(all_negative, np.maximum(np.maximum(a, b), c), 0))

    return result

def limited_slope(qm, q0, qp, dx, theta, limiter='minmod'):
    """Limited cell slope from one-sided differences (q0-qm)/dx and (qp-q0)/dx.

    'minmod': generalized theta-minmod, minmod(theta*d-, (d- + d+)/2, theta*d+)
              (theta=1 plain minmod, theta=2 the MC limiter).
    'vanleer': harmonic mean 2 d- d+ / (d- + d+) when d- d+ > 0, else 0
              (theta ignored). Smooth in the slope ratio, between minmod
              and MC in dissipation. Like every TVD limiter it still zeroes
              the slope at a local extremum.
    """
    dm = (q0 - qm) / dx
    dp = (qp - q0) / dx
    if limiter == 'minmod':
        return minmod3(theta * dm, 0.5 * (dm + dp), theta * dp)
    if limiter == 'vanleer':
        prod = dm * dp
        den = dm + dp
        return np.where(prod > 0, 2.0 * prod / np.where(prod > 0, den, 1.0), 0.0)
    raise ValueError(f"limiter must be 'minmod' or 'vanleer', not {limiter!r}")


def interface_H(uL, uR, fL, fR, a_plus):
    """KT/Rusanov flux at ONE interface from its reconstructed face states.

    uL, uR : reconstructed conserved states on the left/right side of the
             interface (any broadcastable shape ending in the 5 moments).
    fL, fR : the corresponding fluxes.
    a_plus : local KT dissipation speed (scalar or broadcastable).

    H = (fL + fR)/2 - (a_plus/2)(uR - uL). The flux is SINGLE-VALUED at the
    interface, so scattering -H/dx to the left cell and +H/dx to the right
    cell telescopes exactly (Σ_cells k·dx = H_inlet - H_outlet). The
    spatially-adaptive partition work (M2) will call this with
    overlay-remapped face states at a mismatched-partition seam.
    """
    return 0.5 * (fL + fR) - 0.5 * a_plus * (uR - uL)


def KT_central2(U_list, F_list, numXj, n_groups, dt, dx, group_bounds, theta,
                H_left=None, H_right=None, flux='kt', limiter='minmod'):
    """Second-order Kurganov-Tadmor central scheme; returns dU/dt.

    Interface loop: each interface flux is computed ONCE (interface_H) and
    scattered -/+ H/dx to its two neighbour cells, so the flux is
    single-valued and the update telescopes exactly
    (sum_cells k*dx = H_inlet - H_outlet).
      - interior interfaces (left-cell L in [1, numXj-3]): theta-minmod slopes,
      - inlet (L=0) and outlet (L=numXj-2): 1st-order (constant) reconstruction,
      - ghost/BC cells 0 and numXj-1 keep k=0 (the BC overwrites them).
    group_bounds: (n_groups, 6) [xlo, xhi, ylo, yhi, zlo, zhi] per group.
    theta: minmod limiter parameter (SIMULATION_PARAMS['theta']).
    limiter: 'minmod' (default, uses theta) or 'vanleer'; see limited_slope.

    Dissipation speed a_plus is ONE domain-global value, max |vx| over all
    group boxes, for every group: the per-group dissipation terms then sum to
    a clean Rusanov term (a/2)(U_tot,R - U_tot,L) on the total flux, which is
    independent of the partition. (A per-group box-max a_plus and a uniform
    multiplier were tried as A/B knobs; neither moved thickness, so both were
    removed.)

    H_left / H_right: optional (n_groups, 5) fluxes that REPLACE the inlet /
    outlet interface flux (a wall, see wall_bc.WallBC.flux). Closed domains
    need this: the Rusanov flux through a ghost state leaks mass unless the
    ghost reproduces the wall's emitted flux exactly. The ghosts still feed
    the cell-1 / cell-(N-2) slopes. None keeps the ghost-state flux.

    flux: 'kt' (default, the Rusanov form above) or 'upwind'. Upwind takes
    each group's reconstructed flux from its upwind side: fL for a group in
    vx >= 0, fR for one in vx <= 0 (first order fL/fR = F[L]/F[L+1] at the
    two boundary interfaces). It needs every group sign-definite in vx
    (raises otherwise). Why it is the right flux for such a group: its maxent
    flux Jacobian is A B^-1 with A = int vx phi phi^T f, B = int phi phi^T f,
    whose eigenvalues are Rayleigh quotients, i.e. weighted averages of vx
    over the box, so all of the group's characteristic speeds share the
    box's sign. Its dissipation is (1/2)|v_g| (U_R - U_L), the group's own
    transport speed, instead of the global a_plus. Measured on 4-group
    Couette (Kn 0.1): the dissipation share of the shear drops ~7x. Same
    stability limit (dx / max|vx|), and the update still telescopes.
    """
    if flux not in ('kt', 'upwind'):
        raise ValueError(f"flux must be 'kt' or 'upwind', not {flux!r}")
    if flux == 'upwind':
        pos = group_bounds[:, 0] >= 0.0
        neg = group_bounds[:, 1] <= 0.0
        if not np.all(pos | neg):
            raise ValueError("flux='upwind' needs every group sign-definite in vx "
                             "(a cut at vx = 0)")
    k = np.zeros((numXj, n_groups, 5))

    a_plus = float(np.max(np.abs(group_bounds[:, 0:2])))

    # Interior interfaces indexed by their left-cell L (interface L+1/2).
    L = np.arange(1, numXj - 2)          # 1 .. numXj-3

    for i in range(0, n_groups):
        Ui = U_list[:, i]
        Fi = F_list[:, i]

        # --- interior interfaces (2nd-order minmod reconstruction) ----------
        if flux == 'upwind':
            # Only the upwind-side flux reconstruction is needed (no U at all).
            if pos[i]:
                H_int = Fi[L]   + dx/2 * limited_slope(Fi[L-1], Fi[L],   Fi[L+1], dx, theta, limiter)
            else:
                H_int = Fi[L+1] - dx/2 * limited_slope(Fi[L],   Fi[L+1], Fi[L+2], dx, theta, limiter)
        else:
            uL = Ui[L]   + dx/2 * limited_slope(Ui[L-1], Ui[L],   Ui[L+1], dx, theta, limiter)
            uR = Ui[L+1] - dx/2 * limited_slope(Ui[L],   Ui[L+1], Ui[L+2], dx, theta, limiter)
            fL = Fi[L]   + dx/2 * limited_slope(Fi[L-1], Fi[L],   Fi[L+1], dx, theta, limiter)
            fR = Fi[L+1] - dx/2 * limited_slope(Fi[L],   Fi[L+1], Fi[L+2], dx, theta, limiter)
            H_int = interface_H(uL, uR, fL, fR, a_plus)

        k[L,   i] -= H_int / dx          # flux leaves each left cell
        k[L+1, i] += H_int / dx          # flux enters each right cell

        # --- inlet interface L=0 (1st order) --------------------------------
        if H_left is None:
            H_in = ((Fi[0] if pos[i] else Fi[1]) if flux == 'upwind'
                    else interface_H(Ui[0], Ui[1], Fi[0], Fi[1], a_plus))
        else:
            H_in = H_left[i]
        k[0, i] -= H_in / dx             # zeroed below (ghost cell)
        k[1, i] += H_in / dx

        # --- outlet interface L=numXj-2 (1st order) -------------------------
        if H_right is None:
            H_out = ((Fi[-2] if pos[i] else Fi[-1]) if flux == 'upwind'
                     else interface_H(Ui[-2], Ui[-1], Fi[-2], Fi[-1], a_plus))
        else:
            H_out = H_right[i]
        k[-2, i] -= H_out / dx
        k[-1, i] += H_out / dx           # zeroed below (ghost cell)

    # Ghost/BC cells carry no transport update (BC sets them each step).
    k[0]  = 0.0
    k[-1] = 0.0
    return k

def generate_regular_samples(U_i, num_groups, bounds_list, lam_fit, fit_ok, n_sigma, n_fine):
    """One cell's per-group sample grids for collide(), from the maxent fit.

    lam_fit / fit_ok: this cell's rows of maxent_batch.fit_cells_analytic,
    which applies the pre-fit gates (density floor, realizability, mean inside
    the box) and solves the analytic (erf-moment) dual for every cell in one
    compiled call. Here each fitted group gets an n_fine^3 grid of midpoint
    nodes over u +/- n_sigma*sqrt(T), clipped to its box
    (physics.grid.clipped_sample_window / sample_nodes), and lam[0] is
    renormalised so the grid weights sum to the group's mass.

    lam_out therefore carries the GRID lam[0] convention: anything that
    rebuilds w = exp(lam . phi) from it (shock_amr.partition_leaf_moments_per_cell)
    must use this identical grid. Groups that are not fitted keep zero
    weights, zero lam and no valid samples.

    Returns (weights, num_valid_samples, lam_out, x, y, z, offsets): flat
    arrays, group g in [offsets[g], offsets[g+1]).
    """
    num_valid_samples = np.zeros(num_groups, dtype=np.int64)
    lam_out = np.zeros((num_groups, 5))
    weights = np.zeros(n_fine**3 * num_groups)
    offsets = np.arange(num_groups + 1) * n_fine**3
    x_sample = np.zeros(n_fine**3 * num_groups)
    y_sample = np.zeros(n_fine**3 * num_groups)
    z_sample = np.zeros(n_fine**3 * num_groups)
    for i in range(num_groups):
        if not fit_ok[i]:
            continue
        window = clipped_sample_window(U_i[i], bounds_list[i], n_sigma)
        if window is None:          # fit_cells_analytic applies the same gate
            continue
        lam = lam_fit[i].copy()
        x_slice, y_slice, z_slice = sample_nodes(window, n_fine)
        with np.errstate(over='ignore', invalid='ignore'):
            w_shape = np.exp(lam[1]*x_slice + lam[2]*y_slice + lam[3]*z_slice +
                             lam[4]*(x_slice**2 + y_slice**2 + z_slice**2))
            ssum = np.sum(w_shape)
        if not (np.isfinite(ssum) and ssum > 0.0):
            continue
        lam[0] = np.log(U_i[i, 0]) - np.log(ssum)
        s, e = int(offsets[i]), int(offsets[i+1])
        solution = np.exp(lam[0]) * w_shape
        weights[s:e] = solution
        num_valid_samples[i] = np.sum(solution > 1e-12)
        lam_out[i] = lam
        x_sample[s:e] = x_slice
        y_sample[s:e] = y_slice
        z_sample[s:e] = z_slice
    return (weights, num_valid_samples, lam_out, x_sample, y_sample, z_sample, offsets)

def cell_stress_heatflux(num_groups, weights, offsets, x_s, y_s, z_s):
    # Per-cell stress tensor and heat flux from the flat sample arrays
    # produced by generate_regular_samples for a single physical cell.
    n = weights.sum()
    if n <= 0.0:
        return np.zeros((3, 3)), np.zeros(3), 0.0
    ux = (weights * x_s).sum() / n
    uy = (weights * y_s).sum() / n
    uz = (weights * z_s).sum() / n

    P = np.zeros((3, 3))
    q = np.zeros(3)
    for g in range(num_groups):
        s, e = int(offsets[g]), int(offsets[g+1])
        if e <= s:
            continue
        w = weights[s:e]
        cx = x_s[s:e] - ux
        cy = y_s[s:e] - uy
        cz = z_s[s:e] - uz
        c2 = cx*cx + cy*cy + cz*cz

        P[0,0] += (w * cx*cx).sum(); P[1,1] += (w * cy*cy).sum(); P[2,2] += (w * cz*cz).sum()
        P[0,1] += (w * cx*cy).sum(); P[0,2] += (w * cx*cz).sum(); P[1,2] += (w * cy*cz).sum()
        q[0]   += 0.5 * (w * cx * c2).sum()
        q[1]   += 0.5 * (w * cy * c2).sum()
        q[2]   += 0.5 * (w * cz * c2).sum()
    P[1,0], P[2,0], P[2,1] = P[0,1], P[0,2], P[1,2]

    p   = np.trace(P) / 3.0
    tau = P - p * np.eye(3)
    return tau, q, p
