"""Wall boundary conditions (src/wall_bc.py) and the pieces of the 1-D solver
they plug into: the transverse py flux and the KT wall-flux override."""
import math

import numpy as np
import pytest

from src.shock_helper import KT_central2, _maxwellian_moments_box, calc_flux_analytical
from src.wall_bc import WallBC, _fittable_state, maxwellian_box, mirror_map

CUTS = [-5.0, -2.5, -1.0, 0.0, 1.0, 2.5, 5.0]      # vx-mirror-symmetric
YZ = 6.0


def _bounds(cuts=CUTS, yz=YZ):
    b = np.zeros((len(cuts) - 1, 6))
    b[:, 0], b[:, 1] = cuts[:-1], cuts[1:]
    b[:, 2], b[:, 3], b[:, 4], b[:, 5] = -yz, yz, -yz, yz
    return b


def _maxwellian_cell(n, u, T, bounds):
    """Per-group (mu, flux) of one Maxwellian over the partition."""
    mu = np.zeros((len(bounds), 5))
    F = np.zeros((len(bounds), 5))
    for g, box in enumerate(bounds):
        mu[g], F[g] = maxwellian_box(n, u, T, box)
    return mu, F


# ------------------------------------------------------------ maxwellian_box

def test_half_range_closed_form():
    """Boxes tiling vx > 0 (y, z unbounded) sum to the closed-form half-range
    flux of a Maxwellian drifting in y."""
    n, uy, T = 1.7, 0.6, 0.8
    cuts = [0.0, 0.7, 1.9, math.inf]
    tot = np.zeros(5)
    for lo, hi in zip(cuts[:-1], cuts[1:]):
        tot += maxwellian_box(n, (0.0, uy, 0.0), T, [lo, hi, -math.inf, math.inf, -math.inf, math.inf])[1]
    j = n * math.sqrt(T) / (2.0 * math.sqrt(math.pi))     # particle flux
    expect = [j, n * T / 4.0, j * uy, 0.0, j * (2.0 * T + uy * uy)]
    assert np.allclose(tot, expect, rtol=1e-13, atol=1e-15)


def test_box_moments_match_shock_helper():
    """mu agrees with the existing x-drift-only box integral."""
    box = [-0.3, 1.4, -2.0, 1.5, -1.0, 3.0]
    mu, _ = maxwellian_box(1.3, (0.4, 0.0, 0.0), 0.9, box)
    ref = _maxwellian_moments_box(1.3, 0.4, 0.9, *box)
    assert np.allclose(mu, ref, rtol=1e-13, atol=1e-15)


@pytest.mark.parametrize('transverse', [False, True])
def test_box_flux_matches_calc_flux_analytical(transverse):
    """The maxent flux of a Maxwellian fit (lam = Maxwellian's multipliers)
    equals the Maxwellian's box flux; transverse switches the py flux on."""
    n, u, T = 1.2, (0.3, 0.5, 0.0), 0.7
    bounds = _bounds()
    mu, F = _maxwellian_cell(n, u, T, bounds)
    beta = 1.0 / T
    lam = np.tile([0.0, 2 * beta * u[0], 2 * beta * u[1], 2 * beta * u[2], -beta], (len(bounds), 1))
    got = calc_flux_analytical(lam, bounds, len(bounds), mu, transverse)
    cols = [0, 1, 2, 4] if transverse else [0, 1, 4]
    live = mu[:, 0] >= 1e-5            # calc_flux_analytical's density floor
    assert live.sum() >= 4
    assert np.allclose(got[live][:, cols], F[live][:, cols], rtol=1e-11, atol=1e-14)
    if not transverse:
        assert not np.any(got[:, 2])
    assert not np.any(got[:, 3])


@pytest.mark.parametrize('box, beta, wx', [
    ((0.0, 0.625), 0.111, 17.5),       # Ma 4, 14 groups: the group that ran away
    ((0.0, 0.1875), 0.56, 7.8),        # Ma 3, 28 groups
    ((0.0, 0.625), 0.111, -17.5),
    ((-1.25, 0.0), 0.02, 78.0),
    ((0.0, 0.625), 0.111, 4.0),        # near and inside: the closed form
    ((0.0, 0.625), 0.14, 0.3)])
def test_flux_with_peak_far_outside_box(box, beta, wx):
    """The flux matches quadrature however far the fitted peak lies outside the
    box; erf(b) - erf(a) there is round-off (the flux came out with the wrong sign)."""
    n, wy, yz = 5e-5, 0.4, 8.0
    x, w = np.polynomial.legendre.leggauss(200)

    def mean(lo, hi, c, k):
        v = 0.5 * (lo + hi) + 0.5 * (hi - lo) * x
        e = -beta * (v - c)**2
        f = w * np.exp(e - e.max())
        return (f * v**k).sum() / f.sum()

    x1, x2, x3 = (mean(*box, wx, k) for k in (1, 2, 3))
    y1, y2, z2 = mean(-yz, yz, wy, 1), mean(-yz, yz, wy, 2), mean(-yz, yz, 0.0, 2)
    expect = n * np.array([x1, x2, x1 * y1, 0.0, x3 + x1 * (y2 + z2)])
    bounds = np.array([[*box, -yz, yz, -yz, yz]])
    lam = np.array([[0.0, 2 * beta * wx, 2 * beta * wy, 0.0, -beta]])
    U = np.array([[n, n * x1, n * y1, 0.0, n * (x2 + y2 + z2)]])
    got = calc_flux_analytical(lam, bounds, 1, U, True)[0]
    assert np.allclose(got, expect, rtol=1e-10, atol=1e-18)


# ------------------------------------------------------------ partition checks

def test_mirror_map_and_refusals():
    m = mirror_map(_bounds())
    assert list(m) == [5, 4, 3, 2, 1, 0]
    with pytest.raises(ValueError, match='mirror'):
        mirror_map(_bounds([-5.0, -1.0, 0.0, 2.0, 5.0]))
    with pytest.raises(ValueError, match='straddle'):
        mirror_map(_bounds([-5.0, -1.0, 1.0, 5.0]))


# ------------------------------------------------------------ wall flux

KINDS = [dict(kind='specular'),
         dict(kind='diffuse', T_w=1.3, u_w=0.4),
         dict(kind='maxwell', T_w=1.3, u_w=0.4, alpha=0.35)]


def _random_adjacent_flux(seed, bounds):
    """A non-equilibrium adjacent cell: a different Maxwellian per group, so
    the arriving fluxes are not those of any single Maxwellian."""
    rng = np.random.default_rng(seed)
    F = np.zeros((len(bounds), 5))
    for g, box in enumerate(bounds):
        u = (rng.uniform(-0.5, 0.5), rng.uniform(-0.5, 0.5), 0.0)
        _, F[g] = maxwellian_box(rng.uniform(0.2, 2.0), u, rng.uniform(0.5, 1.5), box)
    return F


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('kw', KINDS, ids=lambda k: k['kind'])
def test_zero_net_mass_flux(side, kw):
    bounds = _bounds()
    F = _random_adjacent_flux(3, bounds)
    wall = WallBC(bounds, side, **kw)
    H = wall.flux(F)
    assert abs(H[:, 0].sum()) < 1e-14 * np.abs(F[:, 0]).sum()
    # Arriving groups pass through untouched.
    assert np.array_equal(H[wall.arriving], F[wall.arriving])


@pytest.mark.parametrize('side', ['left', 'right'])
def test_specular_no_shear_no_heat(side):
    bounds = _bounds()
    F = _random_adjacent_flux(5, bounds)
    H = WallBC(bounds, side, 'specular').flux(F)
    tot = H.sum(axis=0)
    scale = np.abs(F).sum(axis=0)
    assert abs(tot[2]) < 1e-14 * scale[2] and abs(tot[4]) < 1e-14 * scale[4]
    # Normal momentum flux doubles: the wall pressure.
    arr = WallBC(bounds, side, 'specular').arriving
    assert np.isclose(tot[1], 2.0 * F[arr, 1].sum(), rtol=1e-14)


@pytest.mark.parametrize('side', ['left', 'right'])
def test_maxwell_interpolates(side):
    bounds = _bounds()
    F = _random_adjacent_flux(9, bounds)
    spec = WallBC(bounds, side, 'specular').flux(F)
    diff = WallBC(bounds, side, 'diffuse', T_w=0.9, u_w=-0.3).flux(F)
    for a in (0.0, 0.4, 1.0):
        mx = WallBC(bounds, side, 'maxwell', T_w=0.9, u_w=-0.3, alpha=a).flux(F)
        assert np.allclose(mx, a * diff + (1 - a) * spec, rtol=0, atol=1e-15)


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('u_w', [0.0, 0.45])
def test_diffuse_equilibrium(side, u_w):
    """Gas Maxwellian at the wall's (T_w, u_w): the emitted flux is the gas's
    own, group by group, so the wall changes nothing."""
    bounds = _bounds()
    T_w = 1.15
    _, F = _maxwellian_cell(0.8, (0.0, u_w, 0.0), T_w, bounds)
    H = WallBC(bounds, side, 'diffuse', T_w=T_w, u_w=u_w).flux(F)
    assert np.allclose(H, F, rtol=1e-13, atol=1e-16)


@pytest.mark.parametrize('side', ['left', 'right'])
def test_specular_equilibrium(side):
    """Any Maxwellian at rest in x is reflected onto itself."""
    bounds = _bounds()
    _, F = _maxwellian_cell(1.4, (0.0, 0.3, 0.0), 0.6, bounds)
    H = WallBC(bounds, side, 'specular').flux(F)
    assert np.allclose(H, F, rtol=1e-13, atol=1e-16)


def test_diffuse_emits_wall_half_maxwellian():
    """Emitted groups carry the wall Maxwellian's shape: per-group flux ratios
    match a Maxwellian at (T_w, u_w), whatever arrives."""
    bounds = _bounds()
    F = _random_adjacent_flux(11, bounds)
    wall = WallBC(bounds, 'left', 'diffuse', T_w=0.7, u_w=0.5)
    H = wall.flux(F)
    _, Fw = _maxwellian_cell(1.0, (0.0, 0.5, 0.0), 0.7, bounds)
    e = wall.emitted
    n_w = H[e, 0].sum() / Fw[e, 0].sum()
    assert np.allclose(H[e], n_w * Fw[e], rtol=1e-13, atol=1e-16)


@pytest.mark.parametrize('side', ['left', 'right'])
@pytest.mark.parametrize('kw', KINDS[1:], ids=lambda k: k['kind'])
def test_diffuse_ghost_in_equilibrium(side, kw):
    """Uniform gas at the wall's own (T_w, u_w): every ghost group equals the
    interior (emitted face value = gas state, arriving extrapolation flat)."""
    bounds = _bounds()
    mu, F = _maxwellian_cell(0.9, (0.0, kw['u_w'], 0.0), kw['T_w'], bounds)
    ghost = WallBC(bounds, side, **kw).ghost_state(mu, mu, F)
    assert np.allclose(ghost, mu, rtol=1e-12, atol=1e-16)


def test_diffuse_ghost_extrapolates_and_falls_back():
    bounds = _bounds()
    wall = WallBC(bounds, 'left', 'diffuse', T_w=1.0, u_w=0.2)
    U1, F1 = _maxwellian_cell(1.0, (0.0, 0.0, 0.0), 1.1, bounds)
    U2, _ = _maxwellian_cell(1.05, (0.0, -0.05, 0.0), 1.15, bounds)
    ghost = wall.ghost_state(U1, U2, F1)
    a = wall.arriving
    assert np.allclose(ghost[a], 2 * U1[a] - U2[a])
    n_w = -F1[a, 0].sum() / wall.phi_mass
    V = n_w * wall.mu_w
    lin = 0
    for g in np.flatnonzero(~a):         # each emitted group: linear, or face value
        if _fittable_state(2 * V[g] - U1[g], bounds[g]):
            assert np.allclose(ghost[g], 2 * V[g] - U1[g]); lin += 1
        else:
            assert np.allclose(ghost[g], V[g])
    assert lin >= 1
    # A steep interior gradient would extrapolate to negative mass: fall back.
    ghost = wall.ghost_state(U1, 3.0 * U1, F1)
    assert np.allclose(ghost[a], U1[a])


def test_ghost_state_is_mirror_image():
    bounds = _bounds()
    mu, _ = _maxwellian_cell(1.0, (0.4, 0.2, 0.0), 0.9, bounds)
    ghost = WallBC(bounds, 'left', 'specular').ghost_state(mu)
    mu_ref, _ = _maxwellian_cell(1.0, (-0.4, 0.2, 0.0), 0.9, bounds)
    assert np.allclose(ghost, mu_ref, rtol=1e-13, atol=1e-16)


def test_bad_arguments():
    b = _bounds()
    with pytest.raises(ValueError):
        WallBC(b, 'left', 'diffuse')                  # no T_w
    with pytest.raises(ValueError):
        WallBC(b, 'left', 'maxwell', T_w=1.0)         # no alpha
    with pytest.raises(ValueError):
        WallBC(b, 'top', 'specular')


# ------------------------------------------------------------ KT override

def test_kt_wall_override_telescopes():
    """With wall fluxes, sum_cells k dx = H_left - H_right exactly; the
    ghost-state flux is gone. Mass through two walls nets to zero."""
    rng = np.random.default_rng(2)
    bounds = _bounds()
    G, numXj, dx = len(bounds), 25, 0.1
    U = 1.0 + 0.1 * rng.standard_normal((numXj, G, 5))
    F = 0.3 * rng.standard_normal((numXj, G, 5))
    HL = WallBC(bounds, 'left', 'diffuse', T_w=1.0, u_w=-0.5).flux(F[1])
    HR = WallBC(bounds, 'right', 'diffuse', T_w=1.0, u_w=0.5).flux(F[-2])
    k = KT_central2(U, F, numXj, G, 0.001, dx, bounds, 1.0, H_left=HL, H_right=HR)
    net = k[1:-1].sum(axis=0) * dx
    assert np.allclose(net, HL - HR, rtol=0, atol=1e-13)
    assert abs(net[:, 0].sum()) < 1e-13
    assert not np.any(k[0]) and not np.any(k[-1])


def test_fallback_flux_for_unfitted_groups():
    """fallback=True gives a group with no fit the advective flux at its mean
    clamped into its box (exact mass flux when the mean is inside); fitted
    groups are unchanged, and fallback=False keeps the old zero flux."""
    n, u, T = 1.2, (0.3, 0.5, 0.0), 0.7
    bounds = _bounds()
    mu, F = _maxwellian_cell(n, u, T, bounds)
    beta = 1.0 / T
    lam = np.tile([0.0, 2 * beta * u[0], 2 * beta * u[1], 0.0, -beta], (len(bounds), 1))
    lam[2] = 0.0                                   # group 2: "fit failed"
    off = calc_flux_analytical(lam, bounds, len(bounds), mu, True, False)
    on = calc_flux_analytical(lam, bounds, len(bounds), mu, True, True)
    assert not np.any(off[2])
    keep = [g for g in range(len(bounds)) if g != 2 and mu[g, 0] >= 1e-5]
    assert np.array_equal(on[keep], off[keep])
    m = mu[2]
    uc = min(max(m[1] / m[0], bounds[2, 0]), bounds[2, 1])     # mean clamped into the box
    assert np.allclose(on[2], [uc * m[0], uc * m[1], uc * m[2], 0.0, uc * m[4]], rtol=1e-12)
    # A tiny group with a wild mean is clamped, not extrapolated.
    junk = mu.copy(); junk[2] = [1e-12, 7.5e-9, 0.0, 0.0, 1e-12]
    f = calc_flux_analytical(lam, bounds, len(bounds), junk, True, True)[2]
    assert np.isfinite(f).all() and np.isclose(f[0], bounds[2, 1] * 1e-12)
    # Group 0 sits below the 1e-5 density floor: it now gets a flux too.
    assert mu[0, 0] < 1e-5 and np.isclose(on[0, 0], mu[0, 1], rtol=1e-12)
