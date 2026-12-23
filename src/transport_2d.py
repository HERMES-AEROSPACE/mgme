"""2-D transport for MGME: per-group maxent fluxes in x and y, and an upwind
finite-volume divergence with minmod flux reconstruction.

Each velocity group is a box [xlo,xhi]x[ylo,yhi]x[zlo,zhi]. In 2-D both vx
and vy carry particles across cell faces, so a group has an x-flux and a
y-flux of its five moments phi = [1, vx, vy, vz, |v|^2]:

    Fx = int_box vx phi f dv,     Fy = int_box vy phi f dv,

with f the group's maxent fit f = exp(lam . phi) (a truncated Maxwellian),
evaluated analytically (erf integrals): no sample grid, so the flux matches
the fit exactly, as in shock_helper.calc_flux_analytical.

Upwinding needs every group sign-definite in vx AND vy (cuts at vx = 0 and
vy = 0): the group's flux-Jacobian eigenvalues along an axis are averages of
that velocity component over its box (see shock_helper.KT_central2), so they
all share the box's sign and the upwind side is unambiguous per group.

The divergence works on flux arrays carrying NG = 2 ghost layers on each
side of their own axis, so periodic, kinetic (inflow/outflow) or later wall
conditions only have to fill the ghosts (fill_ghosts); the interior scheme
never changes. Every interface flux is
computed once and differenced, so the update telescopes exactly.
"""
import math

import numpy as np
from numba import njit

from .physics.maxent_batch import _erf_diff
from .shock_helper import minmod3

NG = 2      # ghost layers per side, enough for a minmod slope next to the boundary


@njit(cache=True)
def _axis_moments(lo, hi, w, beta, out):
    """out[k] = int_lo^hi v^k exp(-beta (v - w)^2) dv for k = 0..3."""
    sb = math.sqrt(beta)
    a = lo - w
    b = hi - w
    ea = math.exp(-beta * a * a)
    eb = math.exp(-beta * b * b)
    inv2b = 0.5 / beta
    J0 = 0.5 * math.sqrt(math.pi / beta) * _erf_diff(sb * a, sb * b)
    J1 = (ea - eb) * inv2b
    J2 = (a * ea - b * eb) * inv2b + J0 * inv2b
    J3 = (a * a * ea - b * b * eb) * inv2b + J1 / beta
    out[0] = J0
    out[1] = J1 + w * J0
    out[2] = J2 + 2.0 * w * J1 + w * w * J0
    out[3] = J3 + 3.0 * w * J2 + 3.0 * w * w * J1 + w * w * w * J0


@njit(cache=True)
def _fallback(U, bd, Fx, Fy):
    """Advection at the box-clamped mean velocity for a group with mass but
    no usable fit (shock_helper._fallback_flux, both axes). Without it,
    upwinding traps mass in unfitted groups: they receive flux and never
    pass it on."""
    n = U[0]
    if not n > 1e-30:
        return
    ux = min(max(U[1] / n, bd[0]), bd[1])
    uy = min(max(U[2] / n, bd[2]), bd[3])
    for m in range(5):
        Fx[m] = ux * U[m]
        Fy[m] = uy * U[m]


@njit(cache=True)
def group_fluxes(U, lam, ok, bounds, fallback=True):
    """x- and y-fluxes of every (cell, group) from its maxent fit.

    U, lam (N, G, 5); ok (N, G) from maxent_batch.fit_cells_analytic (whose
    lam uses the continuous calibration, but only the shape lam[1:] is used
    here: the amplitude comes from the group's density U[0]).
    Returns Fx, Fy (N, G, 5). Unfitted groups get the clamped advective
    fallback when fallback=True, else zero.
    """
    N, G = U.shape[0], U.shape[1]
    Fx = np.zeros((N, G, 5))
    Fy = np.zeros((N, G, 5))
    X = np.empty(4)
    Y = np.empty(4)
    Z = np.empty(4)
    for i in range(N):
        for g in range(G):
            l = lam[i, g]
            bd = bounds[g]
            if not ok[i, g] or l[4] >= 0.0 or U[i, g, 0] <= 0.0:
                if fallback:
                    _fallback(U[i, g], bd, Fx[i, g], Fy[i, g])
                continue
            beta = -l[4]
            _axis_moments(bd[0], bd[1], l[1] / (2.0 * beta), beta, X)
            _axis_moments(bd[2], bd[3], l[2] / (2.0 * beta), beta, Y)
            _axis_moments(bd[4], bd[5], l[3] / (2.0 * beta), beta, Z)
            if not (X[0] > 0.0 and Y[0] > 0.0 and Z[0] > 0.0):
                if fallback:
                    _fallback(U[i, g], bd, Fx[i, g], Fy[i, g])
                continue
            for V in (X, Y, Z):                  # per axis: the product of the three can underflow
                for k in (1, 2, 3, 0):
                    V[k] /= V[0]
            A = U[i, g, 0]
            # x-flux: int vx phi f
            Fx[i, g, 0] = A * X[1] * Y[0] * Z[0]
            Fx[i, g, 1] = A * X[2] * Y[0] * Z[0]
            Fx[i, g, 2] = A * X[1] * Y[1] * Z[0]
            Fx[i, g, 3] = A * X[1] * Y[0] * Z[1]
            Fx[i, g, 4] = A * (X[3] * Y[0] * Z[0] + X[1] * Y[2] * Z[0] + X[1] * Y[0] * Z[2])
            # y-flux: int vy phi f
            Fy[i, g, 0] = A * X[0] * Y[1] * Z[0]
            Fy[i, g, 1] = A * X[1] * Y[1] * Z[0]
            Fy[i, g, 2] = A * X[0] * Y[2] * Z[0]
            Fy[i, g, 3] = A * X[0] * Y[1] * Z[1]
            Fy[i, g, 4] = A * (X[2] * Y[1] * Z[0] + X[0] * Y[3] * Z[0] + X[0] * Y[1] * Z[2])
    return Fx, Fy


def upwind_signs(bounds, y=True):
    """(G,) booleans: group moves in +x / +y. Raises unless every group is
    sign-definite in vx and (when y) in vy. y=False skips the vy check and
    returns None for it: only valid when there is no y-transport (Ny = 1)."""
    px, nx = bounds[:, 0] >= 0.0, bounds[:, 1] <= 0.0
    if not np.all(px | nx):
        raise ValueError('2-D upwinding needs every group sign-definite in vx (a cut at vx = 0)')
    if not y:
        return px, None
    py, ny = bounds[:, 2] >= 0.0, bounds[:, 3] <= 0.0
    if not np.all(py | ny):
        raise ValueError('2-D upwinding needs every group sign-definite in vy (a cut at vy = 0); '
                         'only a single row of cells (Ny = 1) may skip it')
    return px, py


def interface_fluxes(F, axis, pos, theta):
    """Upwind interface fluxes along one physical axis.

    F: (Nx + 2NG, Ny + 2NG, G, 5) ghost-padded group fluxes along `axis`.
    pos: (G,) True where the group moves in +axis.
    Returns H with the interfaces of the interior cells along `axis`
    (N + 1 of them, from the face left of the first interior cell to the
    face right of the last), the other axis kept at its full padded length.

    Each group takes its flux from its upwind cell, reconstructed to the
    face with a theta-minmod slope of F (the 1-D KT_central2 flux='upwind'
    form, theta in [1, 2]).
    """
    F = np.moveaxis(F, axis, 0)
    n = F.shape[0] - 2 * NG
    # minmod slopes (times dx) of cells 1 .. n + 2NG - 2
    s = minmod3(theta * (F[1:-1] - F[:-2]), 0.5 * (F[2:] - F[:-2]), theta * (F[2:] - F[1:-1]))
    # interface right of cell L, for L = NG-1 .. NG-1+n (left ghost .. last interior)
    L = np.arange(NG - 1, NG + n)
    H_pos = F[L] + 0.5 * s[L - 1]            # group moving +: from cell L
    H_neg = F[L + 1] - 0.5 * s[L]            # group moving -: from cell L + 1
    H = np.where(pos[:, None], H_pos, H_neg)
    return np.moveaxis(H, 0, axis)


def divergence(Fx, Fy, dx, dy, pos_x, pos_y, theta, boundary=False, walls=(None, None), wall_flux=None):
    """-(dFx/dx + dFy/dy) on the interior cells: (Nx, Ny, G, 5).

    Fx ghost-padded along x (Nx + 2NG, Ny, G, 5), Fy along y (Nx, Ny + 2NG,
    G, 5); see fill_ghosts. Fy None: no y-transport (a single row, Ny = 1).
    boundary=True also returns the net outflow through the domain edges,
    (G, 5) per unit time: sum over the edge faces of H . n times the face
    length, so that d/dt sum(U) dx dy = -outflow exactly (the update
    telescopes).
    walls: (low, high) wall_2d.WallY on the y edges, or None: the wall sets
    the emitted groups' flux on its face. wall_flux: a dict that receives the
    wall-face y-fluxes, {'y-': (Nx, G, 5), 'y+': ...}."""
    Hx = interface_fluxes(Fx, 0, pos_x, theta)                # (Nx+1, Ny, G, 5)
    k = -(Hx[1:] - Hx[:-1]) / dx
    out = (Hx[-1] - Hx[0]).sum(axis=0) * dy
    if Fy is not None:
        Hy = interface_fluxes(Fy, 1, pos_y, theta)            # (Nx, Ny+1, G, 5)
        for wall, j, key in ((walls[0], 0, 'y-'), (walls[1], -1, 'y+')):
            if wall is not None:
                Hy[:, j] = wall.apply(Hy[:, j])
                if wall_flux is not None:
                    wall_flux[key] = Hy[:, j].copy()
        k = k - (Hy[:, 1:] - Hy[:, :-1]) / dy
        out = out + (Hy[:, -1] - Hy[:, 0]).sum(axis=0) * dx
    return (k, out) if boundary else k


def _pad_side(F, axis, side, spec, moves_in):
    """Ghost values for one domain edge along `axis` (side 0 = low, 1 = high)
    of an array already holding only interior cells along that axis.

    spec: 'zerograd' (copy the edge cell), or ('kinetic', F_res): a group
    entering the domain through this edge takes the reservoir flux F_res
    ((G, 5), or (n_other, G, 5) varying along the edge), a group leaving takes
    the edge cell's own flux (zero gradient). This is the 1-D shock's kinetic
    group-upwinding BC (boltzmann_shock outflow_mode='kinetic'): both ghost
    layers carry the same value, so the minmod slope at the edge is 0 and the
    edge face gets the first-order flux F_res (entering) or F_edge (leaving),
    exactly the 1-D scheme's first-order inlet/outlet interfaces."""
    edge = np.take(F, [0 if side == 0 else -1], axis=axis)
    if spec == 'zerograd':
        g = edge
    elif isinstance(spec, tuple) and spec[0] == 'kinetic':
        Fr = np.asarray(spec[1], float)
        if Fr.ndim == 2:                                       # (G, 5): uniform along the edge
            Fr = np.broadcast_to(Fr, edge.shape)
        else:                                                  # (n_other, G, 5)
            Fr = np.expand_dims(Fr, axis)
        g = np.where(moves_in[:, None], Fr, edge)
    else:
        raise ValueError(f'unknown boundary spec {spec!r}')
    return np.repeat(g, NG, axis=axis)


def shifted_rows(F, m):
    """Ghost-pad F (Nx, Ny, ...) along y with the shifted-periodic
    condition U(x, y + Ly) = U(x + m dx, y): row Ny + r is row r moved m
    cells in x (row -1 - r is row Ny - 1 - r moved -m). A plane wave whose
    normal (cos phi, sin phi) has tan(phi) = m dx / Ly satisfies it exactly,
    so an oblique shock fits a periodic strip of any Ny >= 1. Columns moved
    past the x edges take the edge column (the far field is uniform there).
    Every ghost is an exact image of an interior cell, so the reconstruction
    across the seam matches the interior one and the y-flux leaving through
    the top of column i enters through the bottom of column i + m."""
    Nx, Ny = F.shape[0], F.shape[1]
    jj = np.r_[np.arange(-NG, 0), np.arange(Ny, Ny + NG)]
    q = np.floor_divide(jj, Ny)                      # how many strip heights away
    r = jj - q * Ny
    cols = np.clip(np.arange(Nx)[:, None] + q[None, :] * m, 0, Nx - 1)   # (Nx, 2NG)
    ghost = F[cols, r[None, :]]                      # (Nx, 2NG, ...)
    return np.concatenate([ghost[:, :NG], F, ghost[:, NG:]], axis=1)


def fill_ghosts(F, axis, bc, pos):
    """Ghost-pad interior fluxes F (Nx, Ny, G, 5) along `axis` with NG layers
    per side. bc: 'periodic'; ('shifted', m) (y only, see shifted_rows); or a
    pair (low_spec, high_spec) of _pad_side specs, or ('wall', WallY) on a y
    edge (the wall face itself is then set in divergence(walls=)). pos (G,): group moves in
    +axis, i.e. enters through the low edge."""
    if bc == 'periodic':
        pad = [(0, 0)] * F.ndim
        pad[axis] = (NG, NG)
        return np.pad(F, pad, mode='wrap')
    if isinstance(bc, tuple) and bc[0] == 'shifted':
        if axis != 1:
            raise ValueError("the 'shifted' BC is for the y axis")
        return shifted_rows(F, int(bc[1]))
    out = [None, F, None]
    for side, spec, moves_in in ((0, bc[0], pos), (1, bc[1], ~pos)):
        if isinstance(spec, tuple) and spec[0] == 'wall':
            if axis != 1:
                raise ValueError('walls are for the y axis')
            g = spec[1].ghosts(F[:, 0], F[:, 1]) if side == 0 else spec[1].ghosts(F[:, -1], F[:, -2])
            out[2 * side] = g[:, ::-1] if side == 0 else g         # nearest layer next to the edge
        else:
            out[2 * side] = _pad_side(F, axis, side, spec, moves_in)
    return np.concatenate(out, axis=axis)


def pad_periodic(A):
    """Ghost-pad the two leading (physical) axes periodically."""
    return np.pad(A, ((NG, NG), (NG, NG)) + ((0, 0),) * (A.ndim - 2), mode='wrap')


def maxwellian_lam(u, T):
    """Shape multipliers of a drifting Maxwellian in the shock units,
    f ~ exp(-|v - u|^2 / T) (velocity in sqrt(2 k T_ref / m), as
    wall_bc.maxwellian_box): lam = [0, 2u/T, -1/T] (lam0 unused). What
    group_fluxes needs for a reservoir (it takes the amplitude from U[0])."""
    return np.array([0.0, 2 * u[0] / T, 2 * u[1] / T, 2 * u[2] / T, -1.0 / T])
