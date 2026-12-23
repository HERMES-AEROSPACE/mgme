"""Walls on the y edges of the 2-D solver (wall_2d) and the flat plate case."""
import math

import numpy as np
import pytest

from src.drivers.boltzmann_2d import (default_config, partition_bounds, plate_config, plate_free_molecular,
                                      plate_surface, run)
from src.transport_2d import divergence, fill_ghosts, group_fluxes, maxwellian_lam, upwind_signs
from src.wall_2d import WallY
from src.wall_bc import maxwellian_box

VEL = {'cx_range': (-4.5, 4.5), 'cy_range': (-4.5, 4.5), 'cz_range': (-4.5, 4.5)}
CUTS = [-1.0, 0.0, 1.0]


def _bounds():
    return partition_bounds(CUTS, CUTS, VEL)


def _maxwellian_fy(b, u, T):
    U = np.array([maxwellian_box(1.0, u, T, x)[0] for x in b])
    lam = np.broadcast_to(maxwellian_lam(u, T), U.shape).copy()
    return group_fluxes(U[None], lam[None], np.ones((1, len(b)), np.bool_), b, True)[1][0]


@pytest.mark.parametrize('side', ['-', '+'])
@pytest.mark.parametrize('alpha', [0.0, 0.4, 1.0])
def test_wall_in_equilibrium_returns_the_maxwellian_flux(side, alpha):
    """Gas in equilibrium with the wall: emission restores the exact Maxwellian flux and the ghosts carry no jump."""
    b = _bounds()
    F = _maxwellian_fy(b, (0.0, 0.0, 0.0), 1.0)
    w = WallY(b, side, np.full(3, alpha), T_w=1.0)
    H = np.repeat(F[None], 3, 0)
    assert np.abs(w.apply(H) - H).max() < 1e-13
    assert np.abs(w.ghosts(H, H) - H[:, None]).max() < 1e-13


@pytest.mark.parametrize('side', ['-', '+'])
def test_wall_passes_no_mass(side):
    b = _bounds()
    F = _maxwellian_fy(b, (0.4, 0.1, 0.0), 1.3)
    w = WallY(b, side, np.array([0.0, 0.3, 1.0]), T_w=0.8, u_w=0.2)
    H = w.apply(np.repeat(F[None], 3, 0))
    assert np.abs(H[:, :, 0].sum(1)).max() < 1e-14
    assert abs(H[0, :, 1].sum()) < 1e-14 and abs(H[0, :, 4].sum()) < 1e-13        # specular: no shear, no heat


def test_specular_wall_is_a_symmetry_plane():
    """Half domain with a specular wall = lower/upper half of the mirrored full domain, to round-off."""
    b = _bounds()
    px, py = upwind_signs(b)
    rng = np.random.default_rng(3)
    w = WallY(b, '-', 0.0)
    F = rng.normal(size=(4, 6, len(b), 5))
    spec = np.array([-1.0, -1.0, 1.0, -1.0, -1.0])
    full = np.concatenate([(spec * F[:, :, w.mirror])[:, ::-1], F], axis=1)
    zero = np.zeros((4 + 4, 1, len(b), 5))
    half = divergence(np.broadcast_to(zero, (8, 6, len(b), 5)), fill_ghosts(F, 1, (('wall', w), 'zerograd'), py),
                      1.0, 0.5, px, py, 1.3, walls=(w, None))
    ref = divergence(np.broadcast_to(zero, (8, 12, len(b), 5)), fill_ghosts(full, 1, ('zerograd', 'zerograd'), py),
                     1.0, 0.5, px, py, 1.3)
    assert np.abs(half - ref[:, 6:]).max() < 1e-12


def _couette(cells, order, collisions='off', t_end=60.0):
    c = default_config()
    c['PHYS_SPACE'].update(Nx=2, Ny=cells, Lx=0.2, Ly=1.0)
    c['VELOCITY_SPACE'].update(VEL)
    c['PARTITION'].update(vx_cuts=[0.0], vy_cuts=[0.0])
    c['BC'].update(x='periodic', y=['wall', 'wall'])
    c['WALLS'] = {'y-': dict(T_w=1.0, u_w=-0.3, alpha=1.0, order=order), 'y+': dict(T_w=1.0, u_w=0.3, alpha=1.0, order=order)}
    c['SIMULATION_PARAMS'].update(collisions=collisions, t_end=t_end, output_every=10**9, ic='equilibrium')
    return c


@pytest.mark.parametrize('order', [1, 2])
def test_free_molecular_couette_in_y(order):
    """Collisionless Couette between y walls: shear = -(half-range density) u_w c_bar-type flux, exact at any group count."""
    r = run(_couette(8, order), verbose=False)
    H = r['wall_flux']['y-'].sum(1)
    n_half = r['U'][..., 0].sum(-1).mean()                                        # = 1, conserved
    exact = -n_half * 0.6 / (2 * math.sqrt(math.pi)) * 1.0
    assert abs(r['U'][..., 0].sum(-1).mean() - 1.0) < 1e-4
    assert np.allclose(H[:, 1], exact, rtol=2e-3)
    assert r['hist']['cons'][-1] < 1e-12
    assert np.abs(H[:, 0]).max() < 1e-14


def test_free_molecular_plate():
    """Collisionless plate: arriving molecules all come from the freestream, so shear and drag are exact."""
    cfg = plate_config(0.2, 1.0, cells_per_L=8, upstream=0.5, downstream=0.5, height=0.75)
    cfg['SIMULATION_PARAMS'].update(collisions='off', t_end=20.0, t_avg=None, output_every=10**9)
    r = run(cfg, verbose=False)
    s = plate_surface(cfg, r['wall_flux']['y-'], r['xc'])
    ex = plate_free_molecular(cfg)
    assert s['x'].size == 8
    assert np.allclose(s['tau'], ex['tau'], rtol=1e-3)
    assert abs(s['Cd'] / ex['Cd'] - 1) < 1e-3
    assert r['hist']['cons'][-1] < 1e-12


def test_plate_at_rest_in_equilibrium_is_steady():
    cfg = plate_config(0.2, 1.0, cells_per_L=4, upstream=0.5, downstream=0.5, height=0.5)
    for k in cfg['RESERVOIRS']:
        cfg['RESERVOIRS'][k] = (1.0, (0.0, 0.0, 0.0), 1.0)
    cfg['SIMULATION_PARAMS'].update(ic='equilibrium', collisions='off', t_end=3.0, t_avg=None, output_every=10**9)
    r = run(cfg, verbose=False)
    assert np.abs(r['U'] - r['U0']).max() < 1e-10


def test_wall_needs_a_symmetric_partition():
    with pytest.raises(ValueError):
        WallY(partition_bounds([0.0], [-1.0, 0.0, 2.0], VEL), '-', 1.0)


def test_held_collision_rates_conserve_and_are_refused_when_too_long():
    c = _couette(6, 2, collisions='mc', t_end=0.3)
    c['SIMULATION_PARAMS'].update(coll_every=4, n_coll=500, n_jobs=1, seed=1)
    r = run(c, verbose=False)
    assert r['hist']['cons'][-1] < 1e-12
    c['SIMULATION_PARAMS']['coll_every'] = 1000
    with pytest.raises(ValueError):
        run(c, verbose=False)


def test_supersonic_plate_preset():
    from src.drivers.boltzmann_2d import plate_config
    c = plate_config(3.0, 0.05)
    sp, pt = c['SIMULATION_PARAMS'], c['PARTITION']
    assert (len(pt['vx_cuts']) + 1) * (len(pt['vy_cuts']) + 1) == 36
    assert (c['PHYS_SPACE']['Nx'], c['PHYS_SPACE']['Ny']) == (108, 60)
    assert sp['cfl'] == 1.0 and sp['coll_every'] == 3
    with pytest.raises(ValueError):
        plate_config(5.0, 0.05)                      # the velocity groups are tuned for Mach 2.5 to 3.5
