"""2-D transport (transport_2d) and the periodic 2-D driver (drivers/boltzmann_2d).

Fluxes against the exact Maxwellian box integrals, the upwind divergence
against the 1-D scheme it generalizes (KT_central2 flux='upwind'),
conservation, x <-> y symmetry, and the 4-group equilibrium with MC collide.
"""
import numpy as np
import pytest

from src.drivers.boltzmann_2d import default_config, partition_bounds, run
from src.physics.maxent_batch import fit_cells_analytic
from src.shock_helper import KT_central2
from src.transport_2d import NG, divergence, fill_ghosts, group_fluxes, upwind_signs
from src.wall_bc import maxwellian_box

VEL = {'cx_range': (-5.0, 5.0), 'cy_range': (-5.0, 5.0), 'cz_range': (-5.0, 5.0)}
SWAP = [2, 3, 0, 1, 4, 5]           # box index permutation x <-> y
SWAP_M = [0, 2, 1, 3, 4]            # moment permutation px <-> py


def test_fluxes_match_exact_maxwellian():
    """A drifting Maxwellian restricted to each box is exactly a maxent
    state, so the fitted fluxes must equal the analytic box integrals: Fx
    directly, Fy through the x <-> y swapped box."""
    bounds = partition_bounds([-1.0, 0.0, 1.5], [-0.5, 0.0, 2.0], VEL)
    n, u, T = 1.3, (0.4, -0.3, 0.0), 0.9
    mu = np.array([maxwellian_box(n, u, T, b)[0] for b in bounds])
    lam, ok = fit_cells_analytic(mu[None], np.zeros((1,) + mu.shape), bounds, 1e-8, 4.0)
    assert ok.all()
    Fx, Fy = group_fluxes(mu[None], lam, ok, bounds, False)
    us = (u[1], u[0], u[2])
    for g, b in enumerate(bounds):
        fx = maxwellian_box(n, u, T, b)[1]
        fy = maxwellian_box(n, us, T, b[SWAP])[1][SWAP_M]
        scale = np.abs(fx).max() + np.abs(fy).max()
        assert np.allclose(Fx[0, g], fx, rtol=0, atol=1e-9 * scale), g
        assert np.allclose(Fy[0, g], fy, rtol=0, atol=1e-9 * scale), g


def test_upwind_signs_refuse_straddling_groups():
    with pytest.raises(ValueError):
        upwind_signs(np.array([[-1.0, 1.0, 0.0, 1.0, -1.0, 1.0]]))


def _bounds4():
    return partition_bounds([0.0], [0.0], VEL)


def test_divergence_reduces_to_1d_upwind():
    """Data varying only in x: the y-divergence vanishes and the x part is
    the 1-D upwind scheme on every cell with two 2nd-order interfaces."""
    rng = np.random.default_rng(0)
    bounds = _bounds4()
    pos_x, pos_y = upwind_signs(bounds)
    M, Ny, G, dx = 14, 5, bounds.shape[0], 0.3
    F1 = rng.normal(size=(M, G, 5))
    U1 = rng.normal(size=(M, G, 5))
    Fx = np.broadcast_to(F1[:, None], (M, Ny, G, 5)).copy()                # x-padded: M = Nx + 2NG
    Fy = np.broadcast_to(rng.normal(size=(1, 1, G, 5)), (M - 2 * NG, Ny + 2 * NG, G, 5)).copy()   # uniform: no y-divergence
    for theta in (1.0, 1.5):
        k2 = divergence(Fx, Fy, dx, 0.7, pos_x, pos_y, theta)
        k1 = KT_central2(U1, F1, M, G, 0.0, dx, bounds, theta, flux='upwind')
        for j in range(Ny):
            assert np.allclose(k2[:, j], k1[NG:M - NG], rtol=0, atol=1e-12)


def test_periodic_divergence_telescopes():
    rng = np.random.default_rng(1)
    bounds = _bounds4()
    pos_x, pos_y = upwind_signs(bounds)
    Fx = fill_ghosts(rng.normal(size=(7, 9, 4, 5)), 0, 'periodic', pos_x)
    Fy = fill_ghosts(rng.normal(size=(7, 9, 4, 5)), 1, 'periodic', pos_y)
    k = divergence(Fx, Fy, 0.2, 0.3, pos_x, pos_y, 1.0)
    assert np.abs(k.sum(axis=(0, 1))).max() < 1e-12


def _cfg(**sp):
    c = default_config()
    c['PHYS_SPACE'].update(Nx=8, Ny=8)
    c['SIMULATION_PARAMS'].update(output_every=10**9, n_jobs=1, **sp)
    return c


@pytest.mark.parametrize('ic', ['equilibrium', 'drift'])
def test_uniform_states_are_steady_without_collisions(ic):
    r = run(_cfg(collisions='off', ic=ic, t_end=1.0), verbose=False)
    assert np.allclose(r['U'], r['U0'], rtol=0, atol=1e-13)


def test_wave_conserves_and_is_xy_symmetric():
    """A density wave along x and the same wave along y are mirror images:
    swap the physical axes, the groups' (ix, iy) and px <-> py."""
    rx = run(_cfg(collisions='off', ic='wave', ic_k=(1, 0), t_end=3.0), verbose=False)
    ry = run(_cfg(collisions='off', ic='wave', ic_k=(0, 1), t_end=3.0), verbose=False)
    for r in (rx, ry):
        tot0, tot = r['U0'].sum(axis=(0, 1, 2)), r['U'].sum(axis=(0, 1, 2))
        assert np.allclose(tot, tot0, rtol=0, atol=1e-12 * tot0[0])
    assert np.abs(rx['U'] - rx['U0']).max() > 1e-3          # it actually moved
    perm = [0, 2, 1, 3]                                      # g = 2 ix + iy -> 2 iy + ix
    Uy_as_x = ry['U'].transpose(1, 0, 2, 3)[:, :, perm][..., SWAP_M]
    assert np.allclose(rx['U'], Uy_as_x, rtol=0, atol=1e-12)


def test_four_group_equilibrium_with_mc_collide():
    """MC collisions on a uniform equilibrium: totals conserved to round-off,
    every fit succeeds, per-group drift at the MC noise level."""
    r = run(_cfg(collisions='mc', n_coll=10000, t_end=0.5, seed=3), verbose=False)
    U, U0 = r['U'], r['U0']
    tot0, tot = U0.sum(axis=(0, 1, 2)), U.sum(axis=(0, 1, 2))
    assert abs(tot[0] / tot0[0] - 1) < 1e-13
    assert abs(tot[4] / tot0[4] - 1) < 1e-13
    assert np.abs(tot[1:3]).max() < 1e-12
    dev = (U[..., 0] - U0[..., 0]) / U0[..., 0]
    assert np.abs(dev).max() < 2e-2
    assert np.abs(dev.mean(axis=(0, 1))).max() < 2e-3        # no systematic group drift


# --- free streaming against the exact solution (scripts/free_stream_2d) ----

def test_exact_wave_matches_ic_at_t0():
    from src.drivers.boltzmann_2d import initial_state
    from src.scripts.free_stream_2d import cuts_for, exact_wave
    c = default_config()
    c['SIMULATION_PARAMS'].update(ic='wave', ic_k=(1, 2), ic_amp=0.1)
    c['PARTITION'].update(vx_cuts=cuts_for(1.0), vy_cuts=cuts_for(1.0))
    b = partition_bounds(c['PARTITION']['vx_cuts'], c['PARTITION']['vy_cuts'], c['VELOCITY_SPACE'])
    xc = (np.arange(8) + 0.5) * 10.0 / 8
    assert np.abs(exact_wave(c, b, xc, xc, 0.0) - initial_state(c, b, xc, xc)).max() < 1e-14


def test_exact_wave_Q_matches_quadrature():
    from scipy import integrate
    from src.scripts.free_stream_2d import box_Q
    box, sx, sy = (0.0, 1.0, -1.0, 0.0, -5.0, 5.0), 0.9, -1.7
    Q = box_Q(box, 1.0, sx, sy)
    for m in (0, 1, 4):
        def f(vz, vy, vx):
            phi = (1.0, vx, vy, vz, vx * vx + vy * vy + vz * vz)[m]
            return phi * np.pi ** -1.5 * np.exp(-(vx * vx + vy * vy + vz * vz)) * np.cos(sx * vx + sy * vy)
        q = integrate.tplquad(f, *box, epsabs=1e-11)[0]
        assert abs(Q[m].real - q) < 1e-10


def test_free_streaming_converges_second_order():
    """x-wave, core spacing 0.5 (closure floor ~3e-4, below these errors),
    SSP-RK2. Measured 2026-12-18: err n 3.10e-3 -> 8.71e-4 (order 1.83),
    px 4.95e-3 -> 1.47e-3."""
    from src.scripts.free_stream_2d import wave_error
    e64, _ = wave_error(64, 0.5, 2.0, 'ssprk2', k=(1, 0), Ny=1)
    e128, _ = wave_error(128, 0.5, 2.0, 'ssprk2', k=(1, 0), Ny=1)
    assert e64[0] < 4e-3 and e128[0] < 1.1e-3
    assert e128[1] < 1.9e-3
    assert np.log2(e64[0] / e128[0]) > 1.6


def test_free_streaming_diagonal_wave():
    """Oblique wave k = (1, 1): exercises both directions at once. Measured
    2026-12-18 (36 groups, core h 1, N 32, SSP-RK2): err n 1.65e-2, px 2.61e-2."""
    from src.scripts.free_stream_2d import wave_error
    e, G = wave_error(32, 1.0, 2.0, 'ssprk2', k=(1, 1))
    assert G == 36
    assert e[0] < 2e-2 and e[1] < 3.5e-2
    assert np.isclose(e[1], e[2], rtol=1e-8)          # px and py errors equal by symmetry


# --- open boundaries: kinetic ghosts and the extruded 1-D shock -------------

def _kinetic_1d_bc(F1, FL, FR, pos):
    """The 1-D shock's BC cells: incoming groups take the reservoir, outgoing
    ones copy their neighbour (boltzmann_shock outflow_mode='kinetic')."""
    F1 = F1.copy()
    F1[0] = np.where(pos[:, None], FL, F1[1])
    F1[-1] = np.where(pos[:, None], F1[-2], FR)
    return F1


@pytest.mark.parametrize('theta', [1.0, 2.0])
def test_kinetic_ghosts_reproduce_1d_shock_bc(theta):
    """Kinetic ghost fill == KT_central2(flux='upwind') with the 1-D
    driver's BC cells, on every interior cell (both first-order edge faces
    and the 2nd-order faces next to them)."""
    rng = np.random.default_rng(4)
    bounds = partition_bounds([-1.0, 0.0, 2.0], [], VEL)
    pos_x, _ = upwind_signs(bounds, y=False)
    M, G, dx = 12, bounds.shape[0], 0.3
    FL, FR = rng.normal(size=(G, 5)), rng.normal(size=(G, 5))
    F1 = _kinetic_1d_bc(rng.normal(size=(M, G, 5)), FL, FR, pos_x)
    k1 = KT_central2(rng.normal(size=(M, G, 5)), F1, M, G, 0.0, dx, bounds, theta, flux='upwind')
    Fx = fill_ghosts(F1[1:-1, None], 0, (('kinetic', FL), ('kinetic', FR)), pos_x)
    k2 = divergence(Fx, None, dx, 1.0, pos_x, None, theta)
    assert np.allclose(k2[:, 0], k1[1:-1], rtol=0, atol=1e-12)


def test_open_boundary_outflow_closes_the_budget():
    """sum(k) dx dy = -(net edge outflow), with kinetic edges in x and y
    (reservoirs varying along the edge) or periodic y."""
    rng = np.random.default_rng(5)
    bounds = _bounds4()
    pos_x, pos_y = upwind_signs(bounds)
    Nx, Ny, G, dx, dy = 7, 6, 4, 0.2, 0.35
    for ybc in ('periodic', (('kinetic', rng.normal(size=(Nx, G, 5))), ('kinetic', rng.normal(size=(G, 5))))):
        Fx = fill_ghosts(rng.normal(size=(Nx, Ny, G, 5)), 0,
                         (('kinetic', rng.normal(size=(Ny, G, 5))), 'zerograd'), pos_x)
        Fy = fill_ghosts(rng.normal(size=(Nx, Ny, G, 5)), 1, ybc, pos_y)
        k, out = divergence(Fx, Fy, dx, dy, pos_x, pos_y, 1.0, boundary=True)
        assert np.allclose(k.sum(axis=(0, 1)) * dx * dy, -out, rtol=0, atol=1e-12)


def test_single_row_needs_no_vy_cut_but_many_rows_do():
    bounds = partition_bounds([0.0, 1.0], [], VEL)
    assert upwind_signs(bounds, y=False)[1] is None
    with pytest.raises(ValueError):
        upwind_signs(bounds)


def test_uniform_stream_with_kinetic_edges_is_steady():
    """A drifting Maxwellian fed by identical reservoirs on all four edges:
    nothing may change (collisionless)."""
    c = _cfg(collisions='off', ic='drift', ic_u=(0.3, -0.2), t_end=1.0, fit_decrement=0.0)     # to round-off
    c['BC'].update(x='kinetic', y='kinetic')
    st = (1.0, (0.3, -0.2, 0.0), 1.0)
    c['RESERVOIRS'] = {e: st for e in ('x-', 'x+', 'y-', 'y+')}
    r = run(c, verbose=False)
    assert np.allclose(r['U'], r['U0'], rtol=0, atol=1e-13)


def _small_shock(monkeypatch, num_xj=41):
    from src import config_1d
    monkeypatch.setitem(config_1d.PHYS_SPACE, 'num_xj', num_xj)
    monkeypatch.setitem(config_1d.CONVERGENCE, 'enable', False)


def test_extruded_shock_stays_uniform_in_y_and_conserves(monkeypatch):
    """Collisionless shock IC on 3 rows with a vy = 0 cut: rows stay
    identical, and totals change only by what crosses the x edges."""
    from src.drivers.boltzmann_2d import shock_config
    _small_shock(monkeypatch)
    c = shock_config(3.0, [-2.375, 0.0, 2.3125], [0.0], Ny=3)
    c['SIMULATION_PARAMS'].update(collisions='off', t_end=1e9, output_every=10, n_jobs=1)
    r = run(c, verbose=False, max_steps=40)
    U = r['U']
    assert np.abs(U - U[:, :1]).max() < 1e-13
    assert np.abs(U - r['U0']).max() > 1e-2                 # it moved
    assert r['hist']['cons'][-1] < 1e-13


def test_extruded_shock_matches_slab_shock(monkeypatch, tmp_path):
    """Ny = 1, no vy cut, slab-network collisions, upwind: the 2-D driver is
    the 1-D slab_shock with the upwind flux, cell for cell (to the fit
    tolerance: the 1-D BC cells are fitted each step, the 2-D reservoir
    flux is exact, and the network runs in single precision: 1e-8 in double)."""
    from src.collision_table import slab_shock
    from src.drivers.boltzmann_2d import shock_config
    _small_shock(monkeypatch)
    steps = 100
    d1 = str(tmp_path / 'one')
    slab_shock.run(slab_shock.CUTS_7G, d1, t_end=1e9, max_steps=steps, flux='upwind', quiet=False)
    c = shock_config(None, slab_shock.CUTS_7G)
    c['SIMULATION_PARAMS'].update(collisions='slab', t_end=1e9, output_every=50)
    r = run(c, verbose=False, max_steps=steps)
    U1 = np.load(f'{d1}/U{steps}.npy')[1:-1]
    U2 = r['U'][:, 0]
    keep = [0, 1, 4]                                     # py, pz are 0 in both by symmetry
    err = np.abs(U1 - U2)[..., keep].max(axis=(0, 1)) / np.abs(U1[..., keep]).max(axis=(0, 1))
    assert err.max() < 1e-6, err
    assert np.abs(U2[..., 2:4]).max() < 1e-12
    assert np.abs(U1 - np.load(f'{d1}/U0.npy')[1:-1]).max() > 1e-2


# --- oblique shock: shifted-periodic strip -----------------------------------

def test_shifted_ghosts_are_shifted_images():
    """Row Ny + r is row r moved m cells in x, row -1 - r is row Ny - 1 - r
    moved -m (columns clipped at the x edges), also when NG > Ny."""
    from src.transport_2d import shifted_rows
    rng = np.random.default_rng(6)
    for Ny, m in ((3, 2), (1, 1), (2, -1)):
        F = rng.normal(size=(12, Ny, 2, 5))
        P = shifted_rows(F, m)
        for i in range(12):
            for jj in range(-NG, Ny + NG):
                q, r = divmod(jj, Ny)
                assert np.array_equal(P[i, jj + NG], F[min(max(i + q * m, 0), 11), r])


def _oblique(Ny, **kw):
    from src.drivers.boltzmann_2d import shock_config
    c = shock_config(3.0, [-2.0, 0.0, 2.5], [0.0, 2.0], Ny=Ny, angle=45.0,
                     vel=((-6.5, 7.0), (-6.5, 7.0), (-6.5, 6.5)), **kw)
    c['SIMULATION_PARAMS'].update(collisions='off', t_end=1e9, output_every=10, n_jobs=1, fit_decrement=0.0)
    return c


def test_oblique_shock_strip_height_is_irrelevant(monkeypatch):
    """45 degrees, collisionless: a 3-row strip (shift 3) is the 1-row strip
    (shift 1) translated, U(i, j + 1) = U(i + 1, j), and its middle row (same
    normal coordinate) equals the single row, away from the x edges where
    the shifted ghosts are clipped. The open budget closes."""
    _small_shock(monkeypatch)
    c1, c3 = _oblique(1), _oblique(3)
    assert c1['BC']['y_shift'] == 1 and c3['BC']['y_shift'] == 3
    for k in ('Nx', 'Lx', 'x0'):
        c3['PHYS_SPACE'][k] = c1['PHYS_SPACE'][k]
    r1, r3 = run(c1, verbose=False, max_steps=40), run(c3, verbose=False, max_steps=40)
    assert r1['dt'] == r3['dt']
    U1, U3 = r1['U'], r3['U']
    # Clipped shifted ghosts at the x edges differ between the two strips
    # (shift 1 vs 3); on this short, coarse grid the far field is not yet
    # uniform there, and the outlet difference travels ~15 cells upstream
    # in 40 steps. Compare away from it, to round-off.
    sl = slice(4, U1.shape[0] - 25)
    assert np.abs(U1 - r1['U0']).max() > 1e-2
    assert np.allclose(U3[sl, 1], U1[sl, 0], rtol=0, atol=1e-12)
    assert np.allclose(U3[4:-26, 1:], U3[5:-25, :-1], rtol=0, atol=1e-12)
    assert r1['hist']['cons'][-1] < 1e-10 and r3['hist']['cons'][-1] < 1e-10
