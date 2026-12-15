"""Quiet-cell projection for the slab shock (M1 of the per-cell partition plan).

Transport keeps the shared group partition everywhere. A QUIET cell is
projected each step onto the one-group maxent of its summed moments: fit
exp(lam . phi) on the union box, then overwrite every group with that
density's analytic box moments. A one-group cell has an exactly zero
collision term (its gain equals its loss), so quiet cells skip collisions.
Physically: collisions keep a quiet cell Maxwellian instantly, which is the
assumption a true one-group cell makes.

Trigger (hysteresis):
  dist(U)  = distance between a cell's group moments and their projection
             (sum over groups of |dn|/n, |dpx|/(n sqrt T), |de|/(n T), max of the three)
  active cell -> quiet  when dist < thr / 2
  quiet cell  -> active when dist * tau_c / dt > thr
A quiet cell was projected last step, so its dist is one step of streaming
source; tau_c / dt scales that to the steady deviation the cell would reach
with resolved collisions (U - U_M ~ tau_c * source). That catches non-local
non-equilibrium such as the upstream heat-flux precursor, which a gradient
Knudsen number misses.
"""
import math

import numpy as np
from numba import njit

from ..physics.maxent_batch import _fittable, _moments, fit_cells_analytic


@njit(cache=True)
def _project(U, lam1, ok1, bounds):
    """Projected group moments P (N, G, 5) and distances dist (N,) (inf where
    the one-group fit failed). P sums exactly to each cell's total."""
    N, G = U.shape[0], U.shape[1]
    P = U.copy()
    dist = np.full(N, np.inf)
    m = np.empty(5); H = np.empty((5, 5)); Ix = np.empty(5); Iy = np.empty(5); Iz = np.empty(5)
    tot = np.empty(5); ptot = np.empty(5)
    for i in range(N):
        if not ok1[i]:
            continue
        for k in range(5):
            tot[k] = 0.0; ptot[k] = 0.0
        for g in range(G):
            _moments(lam1[i], bounds[g], m, H, Ix, Iy, Iz, False)
            for k in range(5):
                P[i, g, k] = m[k]
                ptot[k] += m[k]
                tot[k] += U[i, g, k]
        # fit tolerance residual, shared by mass so the sum is exact
        for g in range(G):
            sh = P[i, g, 0] / ptot[0]
            for k in range(5):
                P[i, g, k] += (tot[k] - ptot[k]) * sh
        n = tot[0]
        ux = tot[1] / n
        T = max(2.0 * (tot[4] / n - ux * ux) / 3.0, 1e-12)
        dn = 0.0; dp = 0.0; de = 0.0
        for g in range(G):
            dn += abs(U[i, g, 0] - P[i, g, 0])
            dp += abs(U[i, g, 1] - P[i, g, 1])
            de += abs(U[i, g, 4] - P[i, g, 4])
        dist[i] = max(dn / n, dp / (n * math.sqrt(T)), de / (n * T))
    return P, dist


@njit(cache=True)
def _quiet_lams(U, cells, lam1, bounds, rho_floor, n_sigma):
    """Per-group maxent multipliers of projected cells without a fit: a
    projected group is exp(lam1 . phi) on its own box, so its multipliers ARE
    lam1 (same continuous lam[0] calibration). ok follows the fit's own gates."""
    G = bounds.shape[0]
    lam = np.zeros((cells.size, G, 5))
    ok = np.zeros((cells.size, G), np.bool_)
    for j in range(cells.size):
        i = cells[j]
        for g in range(G):
            if _fittable(U[i, g], bounds[g], rho_floor, n_sigma):
                lam[j, g] = lam1[i, 0]
                ok[j, g] = True
    return lam, ok


class QuietCells:
    def __init__(self, bounds, thr, dt, omega, rho_floor, n_sigma, buffer=0):
        self.bounds = np.ascontiguousarray(bounds, float)
        b = self.bounds
        self.union = np.array([[b[0, 0], b[-1, 1], b[0, 2], b[0, 3], b[0, 4], b[0, 5]]])
        self.thr, self.dt, self.omega = float(thr), float(dt), float(omega)
        self.rho_floor, self.n_sigma, self.buffer = rho_floor, n_sigma, int(buffer)
        self.active = None
        self.lam1 = None
        self.active_steps = 0
        self.steps = 0

    def tau_c(self, n, T):
        """VHS collision time in the driver's units (d = d_ref, T_d = 1):
        tc = 1 / (2 n sqrt(2/pi) T^(1 - omega))."""
        return 1.0 / (2.0 * n * math.sqrt(2.0 / math.pi) * np.maximum(T, 1e-12) ** (1.0 - self.omega))

    def fit(self, U, lam_prev, act):
        """7-group fit of the active cells only; quiet cells take lam1."""
        N, G = U.shape[0], U.shape[1]
        lam = np.zeros((N, G, 5))
        ok = np.zeros((N, G), np.bool_)
        ia = np.where(act)[0]
        iq = np.where(~act)[0]
        if ia.size:
            la, oa = fit_cells_analytic(np.ascontiguousarray(U[ia]), np.ascontiguousarray(lam_prev[ia]),
                                        self.bounds, self.rho_floor, self.n_sigma)
            lam[ia] = la; ok[ia] = oa
        if iq.size:
            lq, oq = _quiet_lams(U, iq, self.lam1, self.bounds, self.rho_floor, self.n_sigma)
            lam[iq] = lq; ok[iq] = oq
        return lam, ok

    def __call__(self, U):
        """Update the active set and project the quiet cells of U in place.
        Returns the active mask (N,). Ghost cells 0 and N-1 stay active."""
        N = U.shape[0]
        if self.active is None:
            self.active = np.ones(N, bool)
        if self.lam1 is None:
            self.lam1 = np.zeros((N, 1, 5))
        tot = U.sum(1)
        lam1, ok1 = fit_cells_analytic(np.ascontiguousarray(tot[:, None, :]), self.lam1, self.union,
                                       self.rho_floor, self.n_sigma)
        self.lam1 = lam1
        P, dist = _project(U, lam1[:, 0], ok1[:, 0], self.bounds)
        n = tot[:, 0]
        ux = tot[:, 1] / n
        T = 2.0 * (tot[:, 4] / n - ux * ux) / 3.0
        est = dist * self.tau_c(n, T) / self.dt
        act = np.where(self.active, dist >= 0.5 * self.thr, est > self.thr)
        for _ in range(self.buffer):
            a = act.copy()
            act[1:] |= a[:-1]
            act[:-1] |= a[1:]
        act[0] = act[-1] = True
        act |= ~np.isfinite(dist)
        self.active = act
        q = ~act
        U[q] = P[q]
        self.active_steps += int(act.sum())
        self.steps += 1
        return act
