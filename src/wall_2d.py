"""Kinetic walls on the y edges of the 2-D solver.

The 1-D wall (wall_bc.WallBC) with x and y swapped, vectorized along x, and
with an accommodation coefficient that may vary from cell to cell: alpha = 0
is a specular wall (a symmetry plane), alpha = 1 a diffuse one, so one edge
can hold symmetry line | plate | symmetry line.

At the wall face each group is ARRIVING (moving into the wall) or EMITTED.
Arriving groups carry the flux reconstructed from the gas (interface_fluxes);
apply() then sets the emitted groups' flux from it:

    H_emit = alpha n_w Phi + (1 - alpha) mirror(H_arrive),

Phi the flux of the unit-density wall Maxwellian (T_w, tangential velocity
u_w) and n_w such that the net mass flux is exactly zero, in every cell.

ghosts() supplies the ghost FLUXES that the slopes of the first interior cell
need. Specular: the mirror image (exact symmetric extension). Diffuse:
emitted groups are extrapolated through their face value, arriving groups
through the first two cells (order=2) or held constant (order=1: the 1-D
driver's first-order wall face).
"""
import numpy as np

from .wall_bc import WallBC

SWAP = [2, 3, 0, 1, 4, 5]                                  # box indices, x <-> y
SWAP_M = [0, 2, 1, 3, 4]                                   # moments, px <-> py
SPECULAR_FY = np.array([-1.0, -1.0, 1.0, -1.0, -1.0])      # y-flux of (n, px, py, pz, e) under vy -> -vy


class WallY:
    """Wall on the low ('-') or high ('+') y edge.

    alpha: (Nx,) accommodation per cell column (or a scalar).
    T_w, u_w: wall temperature and x-velocity (needed where alpha > 0).
    """

    def __init__(self, bounds, side, alpha, T_w=1.0, u_w=0.0, order=2):
        if side not in ('-', '+'):
            raise ValueError(f"side must be '-' or '+', not {side!r}")
        if order not in (1, 2):
            raise ValueError('order must be 1 or 2')
        self.alpha = np.atleast_1d(np.asarray(alpha, float))[:, None, None]
        if self.alpha.min() < 0.0 or self.alpha.max() > 1.0:
            raise ValueError('need 0 <= alpha <= 1')
        w = WallBC(np.asarray(bounds, float)[:, SWAP], 'left' if side == '-' else 'right', 'diffuse', T_w=T_w, u_w=u_w)
        self.side, self.order = side, order
        self.mirror, self.arriving, self.emitted = w.mirror, w.arriving, w.emitted
        self.phi, self.phi_mass = w.phi[:, SWAP_M], w.phi_mass

    def _emission(self, H):
        """Emitted-group flux for wall-face fluxes H (Nx, G, 5), whose
        arriving entries are used; arriving entries of the result are 0."""
        n_w = -H[:, self.arriving, 0].sum(axis=1) / self.phi_mass
        spec = SPECULAR_FY * H[:, self.mirror]
        out = self.alpha * n_w[:, None, None] * self.phi + (1.0 - self.alpha) * spec
        out[:, self.arriving] = 0.0
        return out

    def apply(self, H):
        """Wall-face flux (Nx, G, 5): arriving groups as given, emitted ones
        set by the wall. Net mass flux zero in every cell."""
        return np.where(self.arriving[:, None], H, self._emission(H))

    def ghosts(self, F0, F1):
        """Ghost y-fluxes (Nx, 2, G, 5), nearest layer FIRST, from the first
        and second interior rows F0, F1 (Nx, G, 5)."""
        s1, s2 = SPECULAR_FY * F0[:, self.mirror], SPECULAR_FY * F1[:, self.mirror]
        V = self._emission(F0)
        if self.order == 2:
            arr = 2.0 * F0 - F1
            # no extrapolation where it could reverse a group's mass flux
            arr = np.where((np.abs(F1[..., :1]) < 2.0 * np.abs(F0[..., :1])), arr, F0)
        else:
            arr = F0
        d = np.where(self.arriving[:, None], arr, 2.0 * V - F0)
        a = self.alpha
        return np.stack([a * d + (1 - a) * s1, a * d + (1 - a) * s2], axis=1)
