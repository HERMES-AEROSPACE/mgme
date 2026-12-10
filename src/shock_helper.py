from numba import jit, types, njit
from numba.typed import Dict
import numpy as np
from scipy import optimize, special, interpolate
from matplotlib import pyplot as plt
import math
import cvxpy as cp
import sys
from scipy.special import erf
from scipy.stats import norm, qmc
import time

from .physics.moments import moments, moment_eq, calc_moment
from .physics.grid import (calculate_velocity_grid, clipped_sample_window,
                           sample_nodes)
from .physics.maxent import solve_group_newton, solve_group_newton_analytic
from .physics.collide import collide
from .config_1d import THRESHOLDS


def initialize_maxwellian(m_hat, n_hat, T_hat, v_hat, cx, cy, cz):
    A = n_hat * (m_hat / (np.pi * T_hat))**1.5
    beta = m_hat / T_hat
    dist = A * np.exp(-beta * ((cx - v_hat)**2 + cy**2 + cz**2))

    return dist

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


def ic(cx, cy, cz, cx_vec, cy_vec, cz_vec, n_val, u_val, T_val, numCx, numCy, numCz, numXj, num_groups, group_bounds):
    f = np.zeros((numXj, numCx, numCy, numCz))
    U0 = np.zeros((numXj, num_groups, 5))

    for point in range(0, numXj):
        m_hat = 1.0
        f[point] = initialize_maxwellian(m_hat, n_val[point], T_val[point], u_val[point], cx, cy, cz)

        for i in range(0, num_groups):
            lb_cx = group_bounds[i, 0, 0]
            ub_cx = group_bounds[i, 0, 1]
            lb_cy = group_bounds[i, 1, 0]
            ub_cy = group_bounds[i, 1, 1]
            lb_cz = group_bounds[i, 2, 0]
            ub_cz = group_bounds[i, 2, 1]

            U0[point, i] = calc_moment(f[point, lb_cx:ub_cx, lb_cy:ub_cy, lb_cz:ub_cz], \
                cx[lb_cx:ub_cx, lb_cy:ub_cy, lb_cz:ub_cz], cy[lb_cx:ub_cx, lb_cy:ub_cy, lb_cz:ub_cz], cz[lb_cx:ub_cx, lb_cy:ub_cy, lb_cz:ub_cz], \
                cx_vec[lb_cx:ub_cx], cy_vec[lb_cy:ub_cy], cz_vec[lb_cz:ub_cz])

    return (U0, f)

def calc_integral(bk, wxk, wyk, wzk, bounds_list, numXj, numGroups):
    I0x, I0y, I0z = np.zeros((numXj, numGroups)), np.zeros((numXj, numGroups)), np.zeros((numXj, numGroups))
    I1x, I1y, I1z = np.zeros((numXj, numGroups)), np.zeros((numXj, numGroups)), np.zeros((numXj, numGroups))
    I2x, I2y, I2z = np.zeros((numXj, numGroups)), np.zeros((numXj, numGroups)), np.zeros((numXj, numGroups))
    I3x, I3y, I3z = np.zeros((numXj, numGroups)), np.zeros((numXj, numGroups)), np.zeros((numXj, numGroups))

    for point in range(0, numXj):
        for i in range(0, numGroups):
            if bk[point, i] != 0.0:
                b = bk[point, i]
                wx = wxk[point, i]
                wy = wyk[point, i]
                wz = wzk[point, i]

                ci_cx = bounds_list[i, 0]
                cf_cx = bounds_list[i, 1]
                ci_cy = bounds_list[i, 2]
                cf_cy = bounds_list[i, 3]
                ci_cz = bounds_list[i, 4]
                cf_cz = bounds_list[i, 5]

                I0x[point, i] = np.sqrt(np.pi / (4 * b)) * (special.erf(np.sqrt(b) * (cf_cx - wx)) - special.erf(np.sqrt(b) * (ci_cx - wx)))
                I0y[point, i] = np.sqrt(np.pi / (4 * b)) * (special.erf(np.sqrt(b) * (cf_cy - wy)) - special.erf(np.sqrt(b) * (ci_cy - wy)))
                I0z[point, i] = np.sqrt(np.pi / (4 * b)) * (special.erf(np.sqrt(b) * (cf_cz - wz)) - special.erf(np.sqrt(b) * (ci_cz - wz)))

                I1x[point, i] = (np.exp(-b * (ci_cx - wx)**2) - np.exp(-b * (cf_cx - wx)**2)) / (2 * b)
                I1y[point, i] = (np.exp(-b * (ci_cy - wy)**2) - np.exp(-b * (cf_cy - wy)**2)) / (2 * b)
                I1z[point, i] = (np.exp(-b * (ci_cz - wz)**2) - np.exp(-b * (cf_cz - wz)**2)) / (2 * b)

                I2x[point, i] = -np.sqrt(np.pi) / (2 * np.sqrt(b)) * \
                    ((np.exp(-b * (cf_cx - wx)**2) * (cf_cx - wx))/np.sqrt(np.pi * b) - (np.exp(-b * (ci_cx - wx)**2) * (ci_cx - wx))/np.sqrt(np.pi * b)) + \
                        np.sqrt(np.pi)/(4 * np.sqrt(b**3)) * (special.erf(np.sqrt(b) * (cf_cx - wx)) - special.erf(np.sqrt(b) * (ci_cx - wx)))
                I2y[point, i] = -np.sqrt(np.pi) / (2 * np.sqrt(b)) * \
                    ((np.exp(-b * (cf_cy - wy)**2) * (cf_cy - wy))/np.sqrt(np.pi * b) - (np.exp(-b * (ci_cy - wy)**2) * (ci_cy - wy))/np.sqrt(np.pi * b)) + \
                        np.sqrt(np.pi)/(4 * np.sqrt(b**3)) * (special.erf(np.sqrt(b) * (cf_cy - wy)) - special.erf(np.sqrt(b) * (ci_cy - wy)))
                I2z[point, i] = -np.sqrt(np.pi) / (2 * np.sqrt(b)) * \
                    ((np.exp(-b * (cf_cz - wz)**2) * (cf_cz - wz))/np.sqrt(np.pi * b) - (np.exp(-b * (ci_cz - wz)**2) * (ci_cz - wz))/np.sqrt(np.pi * b)) + \
                        np.sqrt(np.pi)/(4 * np.sqrt(b**3)) * (special.erf(np.sqrt(b) * (cf_cz - wz)) - special.erf(np.sqrt(b) * (ci_cz - wz)))

                I3x[point, i] = 1/b * I1x[point, i] + 1 / (2 * b) * ((ci_cx - wx)**2 * np.exp(-b * (ci_cx - wx)**2) - (cf_cx - wx)**2 * np.exp(-b * (cf_cx - wx)**2))
                I3y[point, i] = 1/b * I1y[point, i] + 1 / (2 * b) * ((ci_cy - wy)**2 * np.exp(-b * (ci_cy - wy)**2) - (cf_cy - wy)**2 * np.exp(-b * (cf_cy - wy)**2))
                I3z[point, i] = 1/b * I1z[point, i] + 1 / (2 * b) * ((ci_cz - wz)**2 * np.exp(-b * (ci_cz - wz)**2) - (cf_cz - wz)**2 * np.exp(-b * (cf_cz - wz)**2))
            else:
                I0x[point, i] = 0.0
                I0y[point, i] = 0.0
                I0z[point, i] = 0.0
                I1x[point, i] = 0.0
                I1y[point, i] = 0.0
                I1z[point, i] = 0.0
                I2x[point, i] = 0.0
                I2y[point, i] = 0.0
                I2z[point, i] = 0.0
                I3x[point, i] = 0.0
                I3y[point, i] = 0.0
                I3z[point, i] = 0.0
        
    return [I0x, I0y, I0z, I1x, I1y, I1z, I2x, I2y, I2z, I3x, I3y, I3z]

def calc_flux_param(Ak, bk, wxk, wyk, wzk, I0x, I0y, I0z, I1x, I1y, I1z, I2x, I2y, I2z, I3x, I3y, I3z, numXj, numGroups):
    F = np.zeros((numXj, numGroups, 5))

    for point in range(0, numXj):
        for i in range(0, numGroups):
            if bk[point, i] != 0.0:
                A = Ak[point, i]
                b = bk[point, i]
                wx = wxk[point, i]
                wy = wyk[point, i]
                wz = wzk[point, i]

                F1 = A * (I1x[point, i] + wx * I0x[point, i]) * I0y[point, i] * I0z[point, i]
                F2x = A * (I2x[point, i] + wx**2 * I0x[point, i] + 2 * wx * I1x[point, i]) * I0y[point, i] * I0z[point, i]
                # F2y = A * (I1x[point, i] + wx * I0x[point, is]) * (I1y[point, i] + wy * I0y[point, i]) * I0z[point, i]
                F3 = A * ((I3x[point, i] + I0x[point, i] * wx**3 + 3 * I1x[point, i] * wx**2 + 3 * I2x[point, i] * wx) * I0y[point, i] * I0z[point, i] \
                     + (I2y[point, i] + 2 * wy * I1y[point, i] + wy**2 * I0y[point, i]) * (I1x[point, i] + wx * I0x[point, i]) * I0z[point, i] + \
                        (I2z[point, i] + 2 * wz * I1z[point, i] + wz**2 * I0z[point, i]) * (I1x[point, i] + wx * I0x[point, i]) * I0y[point, i])

                F[point, i] = np.array([F1, F2x, 0.0, 0.0, F3])
            else:
                F[point, i] = np.array([0.0, 0.0, 0.0, 0.0, 0.0])

    return F

@jit(nopython=True)
def calc_flux_int(num_groups, weights, offsets, x_sample, y_sample, z_sample):
    # Calculate the flux from samples generated. Requires samples to be placed at locations covering the whole domain for best results.
    F = np.zeros((num_groups, 5))

    for i in range(0, num_groups): 
        start_idx = int(offsets[i])
        end_idx = int(offsets[i+1])

        x_group = x_sample[start_idx:end_idx]
        y_group = y_sample[start_idx:end_idx]
        z_group = z_sample[start_idx:end_idx]

        F[i, 0] = np.sum(x_group * weights[start_idx:end_idx])
        F[i, 1] = np.sum(x_group**2 * weights[start_idx:end_idx])
        F[i, 2] = np.sum(x_group * y_group * weights[start_idx:end_idx])
        F[i, 3] = np.sum(x_group * z_group * weights[start_idx:end_idx])
        ccTc = x_group**3 + y_group**2 * x_group + z_group**2 * x_group
        F[i, 4] = np.sum(ccTc * weights[start_idx:end_idx])
        
    return F

@jit(nopython=True)
def calc_flux_analytical(lam_cache, bounds_list, num_groups, U_i):
    flux = np.zeros((num_groups, 5))

    for g in range(num_groups):
        lam = lam_cache[g]
        if lam[4] >= 0.0 or U_i[g, 0] < 1e-5:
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
            continue

        # A from known density
        A = U_i[g, 0] / (I0x * I0y * I0z)

        flux[g, 0] = A * I1x * I0y * I0z
        flux[g, 1] = A * I2x * I0y * I0z
        flux[g, 2] = 0.0#A * I1x * I1y * I0z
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

def minmod2(a, b):
    all_positive = (a > 0) & (b > 0)
    all_negative = (a < 0) & (b < 0)
    
    result = np.where(all_positive, np.minimum(a, b),
            np.where(all_negative, np.maximum(a, b), 0))

    return result

def LF_central1(U_list, F_list, numXj, n_groups, lam):
    k = np.zeros((numXj, n_groups, 5))

    p = np.arange(1, numXj - 1, 1)
    for i in range(0, n_groups):
        # Lax-Freidrichs flux.
        k[1:numXj - 1, i] = 0.5 * (U_list[p + 1, i] + U_list[p - 1, i]) - 0.5 * lam * (F_list[p + 1, i] - F_list[p - 1, i]) - U_list[p, i]

    return k

def LF_central1_conservative(U_list, F_list, numXj, n_groups, lam):
    k = np.zeros((numXj, n_groups, 5))

    p = np.arange(1, numXj - 1, 1)
    for i in range(0, n_groups):
        f_left = 0.5 * (F_list[p - 1, i] + F_list[p, i]) + 1 / (2 * lam) * (U_list[p - 1, i] - U_list[p, i])
        f_right = 0.5 * (F_list[p, i] + F_list[p + 1, i]) + 1 / (2 * lam) * (U_list[p, i] - U_list[p + 1, i])
        k[1:numXj - 1, i] = lam * (f_left - f_right)

    return k

def KT_central2(U_list, F_list, numXj, n_groups, dt, dx, group_bounds, theta,
                uniform_a_plus, a_plus_scale):
    # Returns dU/dt and not U^{n+1}. Requires a little different treatment than LF_central1 method.
    # group_bounds: (n_groups, 6) array [xlo, xhi, ylo, yhi, zlo, zhi] per group.
    # theta: minmod limiter parameter (see SIMULATION_PARAMS['theta']).
    # KT dissipation speed (a_plus): controlled by uniform_a_plus / a_plus_scale.
    #   uniform_a_plus=True (default): a single global value (max |vx| over all
    #     groups) for every group. The per-group dissipations then telescope in
    #     the SUMMED (total) flux -> (a/2)(U_total,R - U_total,L), a clean Rusanov
    #     term consistent with the exact RH balance.
    #   uniform_a_plus=False: per-group box-max wave speed. In principle this
    #     breaks the summed-flux telescoping (partition-dependent bias). MEASURED
    #     2026-07-15 (Ma2 12g dx=0.2, post tau_xx quadrature fix): the feared bias
    #     did NOT appear -- thickness ~unchanged (0.2694->0.2678 native), downstream
    #     n_bulk on RH (-0.03%), no drift. The old "per-group drifts" claim was the
    #     tau_xx artifact, not a_plus. It also does NOT thin the shock: the smearing
    #     dissipation is dominated by the FAST groups (large box-max), which
    #     per-group keeps large; it only cuts the (minor) slow-group dissipation.
    #     So a_plus SHAPE is not the thickness lever. A/B knob (env MGME_APLUS_MODE).
    #   a_plus_scale: uniform multiplier (<1 reduces ALL groups incl. the dominant
    #     fast ones while KEEPING the telescoping -> the real thinning lever).
    k = np.zeros((numXj, n_groups, 5))

    p = np.arange(2, numXj - 2, 1)

    a_glob = float(np.max(np.abs(group_bounds[:, 0:2])))

    for i in range(0, n_groups):
        if uniform_a_plus:
            a_plus = a_plus_scale * a_glob
        else:
            a_plus = a_plus_scale * max(abs(group_bounds[i, 0]), abs(group_bounds[i, 1]))
        a_minus = a_plus

        uR_plus = U_list[p + 1, i] - dx/2 * minmod3(theta * (U_list[p + 1, i] - U_list[p, i])/dx, (U_list[p + 2, i] - U_list[p, i])/(2*dx), theta * (U_list[p + 2, i] - U_list[p + 1, i])/dx)
        uL_plus = U_list[p, i] + dx/2 * minmod3(theta * (U_list[p, i] - U_list[p - 1, i])/dx, (U_list[p + 1, i] - U_list[p - 1, i])/(2*dx), theta * (U_list[p + 1, i] - U_list[p, i])/dx)
        uR_minus = U_list[p, i] - dx/2 * minmod3(theta * (U_list[p, i] - U_list[p - 1, i])/dx, (U_list[p + 1, i] - U_list[p - 1, i])/(2*dx), theta * (U_list[p + 1, i] - U_list[p, i])/dx)
        uL_minus = U_list[p - 1, i] + dx/2 * minmod3(theta * (U_list[p - 1, i] - U_list[p - 2, i])/dx, (U_list[p, i] - U_list[p - 2, i])/(2*dx), theta * (U_list[p, i] - U_list[p - 1, i])/dx)

        # Need to evaluate the flux at the recontructed values of U...
        fR_plus = F_list[p + 1, i] - dx/2 * minmod3(theta * (F_list[p + 1, i] - F_list[p, i])/dx, (F_list[p + 2, i] - F_list[p, i])/(2*dx), theta * (F_list[p + 2, i] - F_list[p + 1, i])/dx)
        fL_plus = F_list[p, i] + dx/2 * minmod3(theta * (F_list[p, i] - F_list[p - 1, i])/dx, (F_list[p + 1, i] - F_list[p - 1, i])/(2*dx), theta * (F_list[p + 1, i] - F_list[p, i])/dx)
        fR_minus = F_list[p, i] - dx/2 * minmod3(theta * (F_list[p, i] - F_list[p - 1, i])/dx, (F_list[p + 1, i] - F_list[p - 1, i])/(2*dx), theta * (F_list[p + 1, i] - F_list[p, i])/dx)
        fL_minus = F_list[p - 1, i] + dx/2 * minmod3(theta * (F_list[p - 1, i] - F_list[p - 2, i])/dx, (F_list[p, i] - F_list[p - 2, i])/(2*dx), theta * (F_list[p, i] - F_list[p - 1, i])/dx)

        H_plus = (fR_plus + fL_plus)/2 - (a_plus/2) * (uR_plus - uL_plus)
        H_minus = (fR_minus + fL_minus)/2 - (a_minus/2) * (uR_minus - uL_minus)

        k[2:numXj-2, i] = -1/dx * (H_plus - H_minus)

        # --- Conservative boundary-adjacent cells (1 and numXj-2) ----------
        # The old updates here were a first-order CENTERED difference that did
        # NOT reuse the interior H-fluxes, so the flux leaving cell 1 (resp.
        # entering cell numXj-2) disagreed with the neighbouring interior
        # cell's flux at the SHARED interface -> the domain mass/energy budget
        # never closed (inflow flux != outflow flux -> steady mass/energy
        # accumulation -> the shock drifts upstream). Fix: write both cells in
        # conservative form k = -(H_right - H_left)/dx, where the interior-
        # facing interface reuses the EXACT same minmod-reconstructed H-flux
        # the interior loop computes there (so it telescopes), and only the
        # true boundary interface (inlet 1/2, outlet N-1/2) drops to first-
        # order (constant) reconstruction -- the ghost has no neighbour for a
        # slope. With this, sum_cells k*dx = H_inlet - H_outlet exactly.

        # cell 1: interior interface 3/2 (between cells 1 and 2) reuses cell
        # 2's H_minus reconstruction; inlet interface 1/2 is first-order.
        uL_32 = U_list[1, i] + dx/2 * minmod3(theta * (U_list[1, i] - U_list[0, i])/dx, (U_list[2, i] - U_list[0, i])/(2*dx), theta * (U_list[2, i] - U_list[1, i])/dx)
        uR_32 = U_list[2, i] - dx/2 * minmod3(theta * (U_list[2, i] - U_list[1, i])/dx, (U_list[3, i] - U_list[1, i])/(2*dx), theta * (U_list[3, i] - U_list[2, i])/dx)
        fL_32 = F_list[1, i] + dx/2 * minmod3(theta * (F_list[1, i] - F_list[0, i])/dx, (F_list[2, i] - F_list[0, i])/(2*dx), theta * (F_list[2, i] - F_list[1, i])/dx)
        fR_32 = F_list[2, i] - dx/2 * minmod3(theta * (F_list[2, i] - F_list[1, i])/dx, (F_list[3, i] - F_list[1, i])/(2*dx), theta * (F_list[3, i] - F_list[2, i])/dx)
        H_32 = (fR_32 + fL_32)/2 - (a_plus/2) * (uR_32 - uL_32)
        H_12 = (F_list[1, i] + F_list[0, i])/2 - (a_plus/2) * (U_list[1, i] - U_list[0, i])   # inlet, 1st order
        k[1, i] = -(H_32 - H_12)/dx

        # cell numXj-2: interior interface N-3/2 (between cells N-3 and N-2)
        # reuses cell N-3's H_plus reconstruction; outlet interface N-1/2 is
        # first-order.
        uL_n = U_list[-3, i] + dx/2 * minmod3(theta * (U_list[-3, i] - U_list[-4, i])/dx, (U_list[-2, i] - U_list[-4, i])/(2*dx), theta * (U_list[-2, i] - U_list[-3, i])/dx)
        uR_n = U_list[-2, i] - dx/2 * minmod3(theta * (U_list[-2, i] - U_list[-3, i])/dx, (U_list[-1, i] - U_list[-3, i])/(2*dx), theta * (U_list[-1, i] - U_list[-2, i])/dx)
        fL_n = F_list[-3, i] + dx/2 * minmod3(theta * (F_list[-3, i] - F_list[-4, i])/dx, (F_list[-2, i] - F_list[-4, i])/(2*dx), theta * (F_list[-2, i] - F_list[-3, i])/dx)
        fR_n = F_list[-2, i] - dx/2 * minmod3(theta * (F_list[-2, i] - F_list[-3, i])/dx, (F_list[-1, i] - F_list[-3, i])/(2*dx), theta * (F_list[-1, i] - F_list[-2, i])/dx)
        H_n_int = (fR_n + fL_n)/2 - (a_plus/2) * (uR_n - uL_n)                                  # interface N-3/2
        H_n_out = (F_list[-1, i] + F_list[-2, i])/2 - (a_plus/2) * (U_list[-1, i] - U_list[-2, i])  # outlet, 1st order
        k[-2, i] = -(H_n_out - H_n_int)/dx

    return k


def interface_H(uL, uR, fL, fR, a_plus):
    """KT/Rusanov flux at ONE interface from its reconstructed face states.

    uL, uR : reconstructed conserved states on the left/right side of the
             interface (any broadcastable shape ending in the 5 moments).
    fL, fR : the corresponding fluxes.
    a_plus : local KT dissipation speed (scalar or broadcastable).

    H = (fL + fR)/2 - (a_plus/2)(uR - uL). The flux is SINGLE-VALUED at the
    interface, so scattering -H/dx to the left cell and +H/dx to the right
    cell telescopes exactly (Σ_cells k·dx = H_inlet - H_outlet). This is the
    reusable primitive M2 will call with overlay-remapped face states at a
    mismatched-partition seam.
    """
    return 0.5 * (fL + fR) - 0.5 * a_plus * (uR - uL)


def KT_central2_v2(U_list, F_list, numXj, n_groups, dt, dx, group_bounds, theta,
                   uniform_a_plus, a_plus_scale):
    """Interface-loop form of KT_central2 -- behavior-identical to ~1e-13.

    Computes each interface flux ONCE and scatters -/+ H/dx to its two
    neighbour cells (single-valued => exact telescoping), instead of the
    per-cell H_plus/H_minus differencing in KT_central2. Same numerics:
      - interior interfaces (left-cell L in [1, numXj-3]): theta-minmod slopes,
      - inlet (L=0) and outlet (L=numXj-2): 1st-order (constant) reconstruction,
      - ghost/BC cells 0 and numXj-1 keep k=0 (the BC overwrites them).
    Dissipation a_plus follows uniform_a_plus / a_plus_scale exactly as in
    KT_central2. This is the M0 scaffold: it isolates the single-interface
    flux (interface_H) so M2 can swap in overlay-remapped face states at a
    mismatched-partition seam without touching the matched-partition path.
    """
    k = np.zeros((numXj, n_groups, 5))

    a_glob = float(np.max(np.abs(group_bounds[:, 0:2])))

    # Interior interfaces indexed by their left-cell L (interface L+1/2).
    L = np.arange(1, numXj - 2)          # 1 .. numXj-3

    for i in range(0, n_groups):
        if uniform_a_plus:
            a_plus = a_plus_scale * a_glob
        else:
            a_plus = a_plus_scale * max(abs(group_bounds[i, 0]), abs(group_bounds[i, 1]))

        Ui = U_list[:, i]
        Fi = F_list[:, i]

        # --- interior interfaces (2nd-order minmod reconstruction) ----------
        uL = Ui[L]   + dx/2 * minmod3(theta*(Ui[L]-Ui[L-1])/dx,   (Ui[L+1]-Ui[L-1])/(2*dx), theta*(Ui[L+1]-Ui[L])/dx)
        uR = Ui[L+1] - dx/2 * minmod3(theta*(Ui[L+1]-Ui[L])/dx,   (Ui[L+2]-Ui[L])/(2*dx),   theta*(Ui[L+2]-Ui[L+1])/dx)
        fL = Fi[L]   + dx/2 * minmod3(theta*(Fi[L]-Fi[L-1])/dx,   (Fi[L+1]-Fi[L-1])/(2*dx), theta*(Fi[L+1]-Fi[L])/dx)
        fR = Fi[L+1] - dx/2 * minmod3(theta*(Fi[L+1]-Fi[L])/dx,   (Fi[L+2]-Fi[L])/(2*dx),   theta*(Fi[L+2]-Fi[L+1])/dx)
        H_int = interface_H(uL, uR, fL, fR, a_plus)

        k[L,   i] -= H_int / dx          # flux leaves each left cell
        k[L+1, i] += H_int / dx          # flux enters each right cell

        # --- inlet interface L=0 (1st order) --------------------------------
        H_in = interface_H(Ui[0], Ui[1], Fi[0], Fi[1], a_plus)
        k[0, i] -= H_in / dx             # zeroed below (ghost cell)
        k[1, i] += H_in / dx

        # --- outlet interface L=numXj-2 (1st order) -------------------------
        H_out = interface_H(Ui[-2], Ui[-1], Fi[-2], Fi[-1], a_plus)
        k[-2, i] -= H_out / dx
        k[-1, i] += H_out / dx           # zeroed below (ghost cell)

    # Ghost/BC cells carry no transport update (BC sets them each step).
    k[0]  = 0.0
    k[-1] = 0.0
    return k

def solve_group_cvxpy(x_sample, y_sample, z_sample, U_i, flux_limit=10.0):
    # Fallback to CVXPY for ill-conditioned cases
    try:
        x = cp.Variable(shape=int(x_sample.size), nonneg=True)
        obj = cp.Maximize(cp.sum(cp.entr(x)))

        constraints = [
            cp.sum(x) == U_i[0],
            cp.sum(cp.multiply(x_sample, x)) == U_i[1],
            cp.sum(cp.multiply(y_sample, x)) == U_i[2],
            cp.sum(cp.multiply(z_sample, x)) == U_i[3],
            cp.sum(cp.multiply(x_sample**2 + y_sample**2 + z_sample**2, x)) == U_i[4]
        ]
        
        prob = cp.Problem(obj, constraints)
        prob.solve(solver=cp.CLARABEL, verbose=False)

        dual_vals = np.zeros(5)
        for i in range(5):
            dual_vals[i] = constraints[i].dual_value

        if x.value is not None and not np.any(np.isnan(x.value)):
            predicted_flux = np.sum(x_sample * x.value)
            
            if np.abs(predicted_flux) < flux_limit:
                return True, x.value, dual_vals
            else:
                return False, None, np.zeros(5)
        else:
            return False, None, np.zeros(5)
    except Exception as e:
        return False, None, np.zeros(5)

def generate_regular_samples(p, U_i, num_groups, bounds_list, lam_cache_i, n_sigma=4.0, n_fine=31,
                             analytic_fit=False, lam_fit=None, fit_ok=None):
    """Per-group maxent fit + sample grid for one cell.

    lam_fit / fit_ok: this cell's rows of maxent_batch.fit_cells_analytic,
    which has already applied the gates below and run the analytic Newton for
    every cell in one compiled call. When given (analytic_fit only), this
    function just builds each fitted group's sample grid and renormalises
    lam[0] onto it.
    """
    if lam_fit is not None:
        return _samples_from_fit(U_i, num_groups, bounds_list, lam_fit, fit_ok,
                                 n_sigma, n_fine)
    num_valid_samples = np.zeros(num_groups, dtype=np.int64)
    n_x = 5
    n_y = 5
    n_z = 5
    total = n_x * n_y * n_z
    lam_out = np.zeros((num_groups, 5))

    weights = np.zeros(n_fine**3 * num_groups)
    offsets = np.arange(num_groups + 1) * n_fine**3
    x_sample = np.zeros(n_fine**3 * num_groups)
    y_sample = np.zeros(n_fine**3 * num_groups)
    z_sample = np.zeros(n_fine**3 * num_groups)

    rho_floor = THRESHOLDS['cell_rho_floor']

    for i in range(num_groups):
        start_idx = int(offsets[i])
        end_idx = int(offsets[i+1])

        # Skip if density too small
        if U_i[i, 0] <= rho_floor:
            num_valid_samples[i] = 0
            weights[start_idx:end_idx] = 0.0
            continue

        # Realizability gate. The truncated-Maxent dual exists only when the
        # discriminant mu[4]*mu[0] - sum(mu[1..3]^2) > 0 (equivalently T > 0
        # before the 1e-10 clamp). Collision-sampling noise on small-mass
        # groups can drive these moments onto or past the boundary; no
        # solver — Newton, damped Newton, CVXPY — converges there. Skip
        # silently and let the next collision/transport step refresh mu.
        n_i = U_i[i, 0]
        disc = U_i[i, 4] * n_i - (U_i[i, 1]**2 + U_i[i, 2]**2 + U_i[i, 3]**2)
        if disc <= 0.0:
            num_valid_samples[i] = 0
            weights[start_idx:end_idx] = 0.0
            continue

        ux  = U_i[i, 1] / n_i
        uy  = U_i[i, 2] / n_i
        uz  = U_i[i, 3] / n_i

        # Geometric infeasibility: a truncated Maxwellian over the box
        # cannot have its mean outside the box. Diagnostics show edge groups
        # occasionally land here from collision noise (e.g., ux=-6.95 on
        # box [-15,-7]). Skip; reactivation will pick the group back up.
        if not (bounds_list[i, 0] <= ux <= bounds_list[i, 1] and
                bounds_list[i, 2] <= uy <= bounds_list[i, 3] and
                bounds_list[i, 4] <= uz <= bounds_list[i, 5]):
            num_valid_samples[i] = 0
            weights[start_idx:end_idx] = 0.0
            continue

        success = False

        # Shared window definition (physics/grid). partition_leaf_moments_per_cell
        # builds the identical window from the same helper — lam[0] below is
        # normalized to the node sum over THIS grid, so the two must not diverge.
        window = clipped_sample_window(U_i[i], bounds_list[i], n_sigma)
        if window is None:
            num_valid_samples[i] = 0
            weights[start_idx:end_idx] = 0.0
            continue
        xlo, xhi, ylo, yhi, zlo, zhi = window

        if np.all(lam_cache_i[i] == 0):
            # ──────────── CVXPY ──────────────
            gx = np.linspace(xlo, xhi, n_x)
            gy = np.linspace(ylo, yhi, n_y)
            gz = np.linspace(zlo, zhi, n_z)

            GX, GY, GZ = np.meshgrid(gx, gy, gz, indexing='ij')
            x_sub = GX.ravel()
            y_sub = GY.ravel()
            z_sub = GZ.ravel()


            success, solution, dual_vals = solve_group_cvxpy(x_sub, y_sub, z_sub, U_i[i])
            dual_vals = -dual_vals
            lam = dual_vals.copy()
            lam_source = 'cvxpy_seed'
        else:
            lam = lam_cache_i[i]
            lam_source = 'warm_start'

        lam_at_newton_in = lam.copy()

        # ──────────── Newton (project onto grid) ──────────────
        # Midpoint nodes (see physics.grid.midpoints for why not linspace):
        # endpoint nodes leave a spurious tau_xx (~1.5% at 7 groups) that shifts
        # the downstream state off Rankine-Hugoniot. Pairs with n_sigma>=4:
        # n_sigma=3 clips the perpendicular tails and biases var_x the other
        # way (~+0.35%); the two errors partially cancelled, so both must be
        # fixed together.
        x_slice, y_slice, z_slice = sample_nodes(window, n_fine)

        # Warm-start projection onto the fine 31^3 grid. A stale lam[4]
        # routinely overshoots exp's argument limit (>709), produces inf
        # w_init, makes lam[0] = -inf, and solve_group_newton then bails
        # via its initial-finite-check (returns success=False). The
        # caller's failure branch handles that path; we just suppress the
        # numpy RuntimeWarning so it doesn't drown the run log.
        with np.errstate(over='ignore', invalid='ignore'):
            if analytic_fit:
                # Continuous-moment fit over the GROUP box (no sample-grid
                # quadrature error). The shape lam[1:] is exactly consistent
                # with calc_flux_analytical -> transport conserves; lam[0] is
                # then renormalized to the sample-sum convention so collide()'s
                # weights (and S=-lam.mu) are unchanged. See maxent.py.
                lam, success, rel_err = solve_group_newton_analytic(
                    U_i[i], lam, bounds_list[i])
                w_shape = np.exp(lam[1]*x_slice + lam[2]*y_slice + lam[3]*z_slice +
                                 lam[4]*(x_slice**2 + y_slice**2 + z_slice**2))
                ssum = np.sum(w_shape)
                if success and np.isfinite(ssum) and ssum > 0.0:
                    lam[0] = np.log(U_i[i, 0]) - np.log(ssum)
                    solution = np.exp(lam[0]) * w_shape
                else:
                    success = False
                    solution = np.zeros_like(w_shape)
            else:
                w_init = np.exp(lam[1]*x_slice + lam[2]*y_slice + lam[3]*z_slice +
                        lam[4]*(x_slice**2 + y_slice**2 + z_slice**2))
                lam[0] = np.log(U_i[i, 0]) - np.log(np.sum(w_init))
                solution, lam, success, rel_err = solve_group_newton(x_slice, y_slice, z_slice, U_i[i], lam)

        if success:
            weights[start_idx:end_idx] = solution
            num_valid_samples[i] = np.sum(solution > 1e-12)
            lam_out[i] = lam

            x_sample[start_idx:end_idx] = x_slice
            y_sample[start_idx:end_idx] = y_slice
            z_sample[start_idx:end_idx] = z_slice

        if not success:
            num_valid_samples[i] = 0
            weights[start_idx:end_idx] = 0.0
            lam_out[i] = np.zeros(5)

    return (weights, num_valid_samples, lam_out, x_sample, y_sample, z_sample, offsets)

def _samples_from_fit(U_i, num_groups, bounds_list, lam_fit, fit_ok, n_sigma, n_fine):
    """Sample-grid half of generate_regular_samples' analytic_fit branch, for
    lams already solved by fit_cells_analytic (same outputs, same lam[0]
    renormalisation onto the grid)."""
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
