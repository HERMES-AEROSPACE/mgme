"""Linearized Delta box operator for cells near equilibrium, with the full
operator (box_delta.BoxDeltaRates) for every other cell.

The Delta rate is zero at the cell's Maxwellian M(n, u, T), and to first order

    C(U) = n J(u, T) (U - U_M),      J = dC/dU at the unit-density Maxwellian.

J (5G x 5G) is built once, by central differences of the full operator about a
reference state, together with its slopes in ux, uy and T: 7 matrices built, 4
kept. No pairs, no network and no maxent fit at run time. J inherits the
network's error and belongs to one partition and one gas.

A cell takes the matrix only if
  departure   |U - U_M| / n (cell-frame, thermal units) <= dep_max: the
              relative error is about half the departure;
  tails       no group with > 1e-6 of the cell's mass has |n_g - n_g,M| >
              ratio_max n_g,M: J is undefined where f fills a group M leaves empty;
  range       (u, T) within (du_max sqrt(T0), dT_max T0) of the reference: the
              slopes in u and T are first order.

T here is the variance of v (as the lam of the fits), half the drivers' T.
"""
import time

import numpy as np
from scipy.special import erf

from ..physics.maxent_batch import fit_cells_analytic

_COLS = (0, 1, 2, 4)            # pz stays zero in a vx-vy partition


def _axis_moments(lo, hi, u, T):
    """int v^m N(u, T) dv over [lo, hi], m = 0, 1, 2 (edges may be infinite)."""
    s = np.sqrt(T)
    a, b = (lo - u) / s, (hi - u) / s
    fa, fb = np.where(np.isfinite(a), a, 0.0), np.where(np.isfinite(b), b, 0.0)
    pa = np.where(np.isfinite(a), np.exp(-0.5 * fa * fa), 0.0) / np.sqrt(2.0 * np.pi)
    pb = np.where(np.isfinite(b), np.exp(-0.5 * fb * fb), 0.0) / np.sqrt(2.0 * np.pi)
    m0 = 0.5 * (erf(b / np.sqrt(2.0)) - erf(a / np.sqrt(2.0)))
    m1 = pa - pb
    m2 = m0 + fa * pa - fb * pb
    return m0, u * m0 + s * m1, u * u * m0 + 2.0 * u * s * m1 + T * m2


def cell_state(U):
    """n, u (N, 3), T (variance) of the cells."""
    t = U.sum(axis=1)
    n = t[:, 0]
    u = t[:, 1:4] / n[:, None]
    return n, u, (t[:, 4] / n - (u * u).sum(axis=1)) / 3.0


def maxwellian_moments(n, u, T, bounds):
    """Moments (N, G, 5) of the cells' Maxwellians on the boxes."""
    (x0, x1, x2), (y0, y1, y2), (z0, z1, z2) = (
        _axis_moments(bounds[None, :, 2 * k], bounds[None, :, 2 * k + 1], u[:, k, None], T[:, None]) for k in range(3))
    return n[:, None, None] * np.stack([x0 * y0 * z0, x1 * y0 * z0, x0 * y1 * z0, x0 * y0 * z1,
                                        x2 * y0 * z0 + x0 * y2 * z0 + x0 * y0 * z2], axis=-1)


class BoxLinearRates:
    """Collision rates (N, G, 5), called as BoxDeltaRates(U, lam, ok).

    full: the BoxDeltaRates it linearizes and falls back to; u0 (2,), T0: the
    reference state."""

    def __init__(self, full, u0, T0, dep_max=0.05, ratio_max=1.0, du_max=0.25, dT_max=0.1, n_sigma=4.0):
        self.full, self.bounds = full, full.bounds
        self.u0, self.T0 = np.array([u0[0], u0[1], 0.0]), float(T0)
        self.dep_max, self.ratio_max = float(dep_max), float(ratio_max)
        self.du_max, self.dT_max, self.n_sigma = float(du_max), float(dT_max), float(n_sigma)
        self.stats = dict(calls=0, cells=0, full_cells=0, dep=0, tails=0, range=0, full_cells_last=0)
        self.timers = dict(linear=0.0, full=0.0)
        t0 = time.perf_counter()
        du, dT = 0.1 * np.sqrt(self.T0), 0.04 * self.T0
        ex, ey = np.array([du, 0.0, 0.0]), np.array([0.0, du, 0.0])
        J = self._jacobian
        self.J = np.stack([J(self.u0, self.T0),
                           (J(self.u0 + ex, self.T0) - J(self.u0 - ex, self.T0)) / (2.0 * du),
                           (J(self.u0 + ey, self.T0) - J(self.u0 - ey, self.T0)) / (2.0 * du),
                           (J(self.u0, self.T0 + dT) - J(self.u0, self.T0 - dT)) / (2.0 * dT)])
        self.build_time = time.perf_counter() - t0

    def _jacobian(self, u, T, h=1e-3):
        """dC/dU at the unit-density Maxwellian (u, T), steps h of each group's own moments."""
        B = maxwellian_moments(np.ones(1), u[None], np.array([T]), self.bounds)[0]
        s = np.sqrt(T)
        step = h * B[:, :1] * np.array([1.0, s, s, s, 3.0 * T])
        cols = [(g, m) for g in range(len(B)) for m in _COLS]
        P = np.repeat(B[None], 2 * len(cols), axis=0)
        for k, (g, m) in enumerate(cols):
            P[2 * k, g, m] += step[g, m]
            P[2 * k + 1, g, m] -= step[g, m]
        lam, ok = fit_cells_analytic(P, np.zeros_like(P), self.bounds, self.full.rho_floor, self.n_sigma)
        if not ok.all():
            raise ValueError('linearized box rate: groups ' + str(np.unique(np.nonzero(~ok)[1]).tolist())
                             + f' of the reference Maxwellian (u {u[:2]}, T {T:.3g}) cannot be fit '
                             '(too little mass?); use the full operator on this partition')
        bad = self.full.stats['bad']
        r = self.full(P, lam, ok)
        if self.full.stats['bad'] > bad:
            raise ValueError('linearized box rate: the full operator dropped pairs while building the matrix')
        J = np.zeros((B.size, B.size))
        for k, (g, m) in enumerate(cols):
            J[:, 5 * g + m] = ((r[2 * k] - r[2 * k + 1]) / (2.0 * step[g, m])).ravel()
        return J

    def near_equilibrium(self, U, M, n, u, T):
        """Mask of the cells that may take the matrix; counts why the others may not."""
        D = U - M
        v = u[:, None, :]
        dp = D[..., 1:4] - D[..., :1] * v
        de = D[..., 4] - 2.0 * (v * D[..., 1:4]).sum(-1) + (v * v).sum(-1) * D[..., 0]
        T1 = T[:, None]
        dep = np.sqrt((D[..., 0] ** 2 + (dp * dp).sum(-1) / T1 + (de / (3.0 * T1)) ** 2).sum(axis=1)) / n
        far = ~(dep <= self.dep_max)
        tails = ((np.abs(D[..., 0]) > self.ratio_max * M[..., 0]) & (U[..., 0] > 1e-6 * n[:, None])).any(axis=1)
        out = ~((np.sqrt(((u - self.u0) ** 2).sum(axis=1)) <= self.du_max * np.sqrt(self.T0))
                & (np.abs(T - self.T0) <= self.dT_max * self.T0))
        for key, m in (('dep', far), ('tails', tails), ('range', out)):
            self.stats[key] += int(m.sum())
        return ~(far | tails | out)

    def __call__(self, U, lam, ok):
        t0 = time.perf_counter()
        n, u, T = cell_state(U)
        T_ok = np.where(T > 0.0, T, self.T0)                  # an unphysical cell goes to the full operator
        M = maxwellian_moments(n, u, T_ok, self.bounds)
        use = self.near_equilibrium(U, M, n, u, T_ok) & (T > 0.0)
        out = np.zeros(U.shape)
        i = np.nonzero(use)[0]
        if i.size:
            x = n[i, None] * (U[i] - M[i]).reshape(i.size, -1)
            J0, Jx, Jy, JT = self.J
            r = x @ J0.T
            r += (u[i, 0] - self.u0[0])[:, None] * (x @ Jx.T)
            r += (u[i, 1] - self.u0[1])[:, None] * (x @ Jy.T)
            r += (T[i] - self.T0)[:, None] * (x @ JT.T)
            out[i] = r.reshape(i.size, *U.shape[1:])
        t1 = time.perf_counter()
        j = np.nonzero(~use)[0]
        if j.size:
            out[j] = self.full(U[j], lam[j], ok[j])
        self.timers['linear'] += t1 - t0
        self.timers['full'] += time.perf_counter() - t1
        self.stats['calls'] += 1
        self.stats['cells'] += len(U)
        self.stats['full_cells'] += j.size
        self.stats['full_cells_last'] = int(j.size)
        return out
