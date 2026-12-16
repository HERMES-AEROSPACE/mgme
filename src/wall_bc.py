"""Kinetic wall boundary conditions for the 1-D (x = wall-normal) solver.

A wall sits at a boundary interface of the 1-D domain. Every velocity group
must be sign-definite in vx (a forced cut at vx = 0), so at a wall each group
is either ARRIVING (moving into the wall) or EMITTED (moving away from it):

    left wall  (domain on its +x side): arriving xhi <= 0, emitted xlo >= 0
    right wall (domain on its -x side): arriving xlo >= 0, emitted xhi <= 0

The wall supplies the interface flux H (G, 5) of [n, px, py, pz, e] directly
(KT_central2(H_left=..., H_right=...)) instead of a Rusanov flux through a
ghost state, which would leak mass out of a closed domain.

  arriving group g:  H_g = F_adj[g], the analytic half-range flux of the
                     adjacent interior cell's fit (first-order upwind).
  specular:          emitted mirror g' of g gets H_g' = M H_g,
                     M = diag(-1, +1, -1, -1, -1): mass, tangential momentum
                     and energy fluxes cancel; the normal momentum flux
                     doubles (wall pressure).
  diffuse:           the emitted groups carry a half-Maxwellian at the wall
                     (T_w, u = (0, u_w, 0)), H_g' = n_w Phi_g', where
                     Phi_g' = the flux of a unit-density wall Maxwellian over
                     box g' and n_w makes the net mass flux exactly zero.
  maxwell (alpha):   H_emit = alpha H_diffuse + (1 - alpha) H_specular.

Ghost cells are still needed for the second-order slopes of the first
interior cell (ghost_state). A specular wall uses the mirror image of the
adjacent cell (px -> -px, groups mapped to their vx-mirrors), which is the
exact symmetric extension. A diffuse/maxwell wall must not: an emitted
group's mirror is an ARRIVING group, unrelated to it, and the jump makes the
minmod limiter drop cell 1 to first order (measured: ~16% of the Couette shear
then rode on the KT dissipation term at the first interface). Instead each
group is extrapolated linearly through a known value: emitted groups through
their face value at the wall (the emitted half-Maxwellian, the same n_w as
flux()), arriving groups through cells 1 and 2.

Units are the solver's: f ~ n (1/(pi T))^1.5 exp(-|v - u|^2 / T), so
e = n (|u|^2 + 3T/2).
"""
import math

import numpy as np

# Flux reflection for a specular wall, on [n, px, py, pz, e] flux components.
SPECULAR_FLUX = np.array([-1.0, 1.0, -1.0, -1.0, -1.0])
# State reflection vx -> -vx, on [n, px, py, pz, e] moments.
MIRROR_STATE = np.array([1.0, -1.0, 1.0, 1.0, 1.0])


def _gauss_1d(lo, hi, w, beta):
    """J_k = int_lo^hi v^k exp(-beta (v - w)^2) dv for k = 0..3.
    lo/hi may be +-inf."""
    a, b = lo - w, hi - w
    sb = math.sqrt(beta)

    def edge(s, k):          # s^k exp(-beta s^2), zero at infinity
        return 0.0 if math.isinf(s) else s**k * math.exp(-beta * s * s)

    erf_a = -1.0 if a == -math.inf else (1.0 if a == math.inf else math.erf(sb * a))
    erf_b = -1.0 if b == -math.inf else (1.0 if b == math.inf else math.erf(sb * b))
    i2b = 1.0 / (2.0 * beta)
    K0 = 0.5 * math.sqrt(math.pi / beta) * (erf_b - erf_a)
    K1 = i2b * (edge(a, 0) - edge(b, 0))
    K2 = i2b * (K0 + edge(a, 1) - edge(b, 1))
    K3 = i2b * (2.0 * K1 + edge(a, 2) - edge(b, 2))
    return (K0,
            K1 + w * K0,
            K2 + 2 * w * K1 + w * w * K0,
            K3 + 3 * w * K2 + 3 * w * w * K1 + w**3 * K0)


def maxwellian_box(n, u, T, box):
    """Moments and x-fluxes of a drifting Maxwellian restricted to a box.

    n, T scalars; u = (ux, uy, uz); box = [xlo, xhi, ylo, yhi, zlo, zhi]
    (entries may be +-inf). Returns (mu, flux), each length 5 over
    [n, px, py, pz, e]: mu = int_box phi f dv, flux = int_box vx phi f dv,
    phi = [1, vx, vy, vz, |v|^2]."""
    beta = 1.0 / T
    A = n * (beta / math.pi)**1.5
    X = _gauss_1d(box[0], box[1], u[0], beta)
    Y = _gauss_1d(box[2], box[3], u[1], beta)
    Z = _gauss_1d(box[4], box[5], u[2], beta)
    mu = A * np.array([
        X[0] * Y[0] * Z[0],
        X[1] * Y[0] * Z[0],
        X[0] * Y[1] * Z[0],
        X[0] * Y[0] * Z[1],
        X[2] * Y[0] * Z[0] + X[0] * Y[2] * Z[0] + X[0] * Y[0] * Z[2]])
    flux = A * np.array([
        X[1] * Y[0] * Z[0],
        X[2] * Y[0] * Z[0],
        X[1] * Y[1] * Z[0],
        X[1] * Y[0] * Z[1],
        X[3] * Y[0] * Z[0] + X[1] * Y[2] * Z[0] + X[1] * Y[0] * Z[2]])
    return mu, flux


def mirror_map(bounds, atol=1e-12):
    """mirror[g] = index of the group whose box is g's box reflected in vx
    (xlo' = -xhi, xhi' = -xlo, same y/z). Raises if the partition is not
    vx-mirror-symmetric or a group straddles vx = 0."""
    bounds = np.asarray(bounds, dtype=float)
    G = bounds.shape[0]
    straddle = (bounds[:, 0] < 0.0) & (bounds[:, 1] > 0.0)
    if straddle.any():
        raise ValueError(f'groups {np.flatnonzero(straddle).tolist()} straddle vx = 0; '
                         'a wall needs a cut at vx = 0')
    refl = bounds.copy()
    refl[:, 0], refl[:, 1] = -bounds[:, 1], -bounds[:, 0]
    mirror = np.full(G, -1, dtype=np.int64)
    for g in range(G):
        hit = np.flatnonzero(np.all(np.abs(bounds - refl[g]) <= atol, axis=1))
        if hit.size != 1:
            raise ValueError(f'group {g} box {bounds[g].tolist()} has no unique vx-mirror; '
                             'the wall BC needs a vx-mirror-symmetric partition')
        mirror[g] = hit[0]
    return mirror


class WallBC:
    """One wall of the 1-D domain.

    bounds : (G, 6) group boxes [xlo, xhi, ylo, yhi, zlo, zhi]; must be
             vx-mirror-symmetric with a cut at vx = 0.
    side   : 'left' (wall at the first interface, domain at +x) or 'right'.
    kind   : 'specular', 'diffuse' or 'maxwell' (accommodation alpha).
    T_w    : wall temperature (diffuse/maxwell).
    u_w    : wall velocity in y (diffuse/maxwell). The wall does not move in x.
    alpha  : accommodation coefficient for kind='maxwell' (1 = diffuse,
             0 = specular).
    """

    def __init__(self, bounds, side, kind, T_w=None, u_w=0.0, alpha=None):
        if side not in ('left', 'right'):
            raise ValueError(f"side must be 'left' or 'right', not {side!r}")
        if kind == 'specular':
            alpha = 0.0
        elif kind == 'diffuse':
            alpha = 1.0
        elif kind == 'maxwell':
            if alpha is None or not 0.0 <= alpha <= 1.0:
                raise ValueError('maxwell wall needs 0 <= alpha <= 1')
        else:
            raise ValueError(f"kind must be 'specular', 'diffuse' or 'maxwell', not {kind!r}")
        if alpha > 0.0 and (T_w is None or T_w <= 0.0):
            raise ValueError(f'{kind} wall needs T_w > 0')

        self.bounds = np.asarray(bounds, dtype=float)
        self.side, self.kind, self.alpha = side, kind, float(alpha)
        self.T_w, self.u_w = T_w, float(u_w)
        self.mirror = mirror_map(self.bounds)
        if side == 'left':
            self.arriving = self.bounds[:, 1] <= 0.0
        else:
            self.arriving = self.bounds[:, 0] >= 0.0
        self.emitted = ~self.arriving

        # Unit-density wall-Maxwellian flux over each emitted box. It depends
        # only on (T_w, u_w, partition), so it is computed once.
        self.phi = np.zeros((self.bounds.shape[0], 5))
        if self.alpha > 0.0:
            for g in np.flatnonzero(self.emitted):
                _, self.phi[g] = maxwellian_box(1.0, (0.0, self.u_w, 0.0), self.T_w,
                                                self.bounds[g])
            self.phi_mass = float(self.phi[self.emitted, 0].sum())
            # Unit-density wall-Maxwellian MOMENTS over each emitted box: the
            # emitted groups' state at the wall face is n_w times this.
            self.mu_w = np.zeros_like(self.phi)
            for g in np.flatnonzero(self.emitted):
                self.mu_w[g], _ = maxwellian_box(1.0, (0.0, self.u_w, 0.0), self.T_w,
                                                 self.bounds[g])
            if self.phi_mass == 0.0:
                raise ValueError('wall Maxwellian has no mass inside the emitted boxes')

    def flux(self, F_adj):
        """Wall-interface flux (G, 5) given the per-group analytic flux
        F_adj (G, 5) of the adjacent interior cell (cell 1 for the left
        wall, cell N-2 for the right). Net mass flux is exactly zero."""
        F_adj = np.asarray(F_adj, dtype=float)
        H = np.zeros_like(F_adj)
        H[self.arriving] = F_adj[self.arriving]
        if self.alpha < 1.0:      # specular part: mirror each arriving group
            arr = np.flatnonzero(self.arriving)
            H[self.mirror[arr]] += (1.0 - self.alpha) * SPECULAR_FLUX * F_adj[arr]
        if self.alpha > 0.0:      # diffuse part: re-emit the arriving mass
            n_w = -F_adj[self.arriving, 0].sum() / self.phi_mass
            H[self.emitted] += self.alpha * n_w * self.phi[self.emitted]
        return H

    def ghost_state(self, U1, U2=None, F1=None):
        """Ghost-cell state (G, 5). It feeds only the slope of the first
        interior cell; the wall physics is in flux().

        U1, U2: the first and second interior cells from this wall (cells 1
        and 2 for the left wall, N-2 and N-3 for the right); F1: cell 1's
        per-group flux, which sets n_w exactly as flux() does.

        specular: mirror image of U1 (U2, F1 unused).
        otherwise: arriving groups 2 U1 - U2; emitted groups 2 V - U1 with V
        the face value, alpha n_w mu_w + (1 - alpha) mirror(U1). Any group the
        extrapolation leaves unfittable (non-positive mass or temperature,
        mean outside its box) falls back to U1 / V, i.e. zero slope."""
        U1 = np.asarray(U1, dtype=float)
        mirror = MIRROR_STATE * U1[self.mirror]
        if self.alpha == 0.0:
            return mirror
        if U2 is None or F1 is None:
            raise ValueError(f'{self.kind} wall ghost needs U2 and F1')
        U2 = np.asarray(U2, dtype=float)
        n_w = -np.asarray(F1, dtype=float)[self.arriving, 0].sum() / self.phi_mass
        V = self.alpha * n_w * self.mu_w + (1.0 - self.alpha) * mirror
        ghost = np.where(self.arriving[:, None], 2.0 * U1 - U2, 2.0 * V - U1)
        base = np.where(self.arriving[:, None], U1, V)
        for g in range(len(ghost)):
            if not _fittable_state(ghost[g], self.bounds[g]):
                ghost[g] = base[g]
        return ghost


def _fittable_state(U, box):
    """Positive mass and temperature, and mean velocity inside the box."""
    n = U[0]
    if not n > 0.0 or U[4] * n - (U[1]**2 + U[2]**2 + U[3]**2) <= 0.0:
        return False
    u = U[1:4] / n
    return bool(box[0] <= u[0] <= box[1] and box[2] <= u[1] <= box[3]
                and box[4] <= u[2] <= box[5])
