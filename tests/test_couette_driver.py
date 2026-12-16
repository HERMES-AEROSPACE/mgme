"""1-D wall driver (drivers/boltzmann_couette.py) against exact limits.

Collisionless runs only (seconds each): the free-molecular steady state
between two diffuse walls is exact for any vx-mirror partition with a cut at
0, so MGME must hit the oracle to round-off, and a closed box conserves mass
to round-off for every wall type.
"""
import numpy as np
import pytest

from src.drivers.boltzmann_couette import default_config, partition_bounds, run


def _cfg(walls, cuts, gap=1.0, cells=12, t_end=30.0, collisions='off', flux='kt'):
    c = default_config()
    c['WALLS'] = walls
    c['PARTITION']['vx_cuts'] = cuts
    c['PHYS_SPACE'].update(gap=gap, num_cells=cells)
    c['VELOCITY_SPACE'].update(cx_range=(-6.0, 6.0), cy_range=(-6.0, 6.0), cz_range=(-6.0, 6.0))
    c['SIMULATION_PARAMS'].update(collisions=collisions, t_end=t_end, output_every=10**9, flux=flux)
    return c


COUETTE = {'left': {'kind': 'diffuse', 'T_w': 1.0, 'u_w': -0.4},
           'right': {'kind': 'diffuse', 'T_w': 1.0, 'u_w': 0.6}}
FOURIER = {'left': {'kind': 'diffuse', 'T_w': 0.8, 'u_w': 0.0},
           'right': {'kind': 'diffuse', 'T_w': 1.25, 'u_w': 0.0}}


@pytest.mark.parametrize('flux', ['kt', 'upwind'])
@pytest.mark.parametrize('cuts', [[0.0], [-1.0, 0.0, 1.0]])
def test_free_molecular_couette(cuts, flux):
    r = run(_cfg(COUETTE, cuts, flux=flux), outdir=None, verbose=False)
    o = r['oracle']
    assert abs(r['mass_drift']) < 1e-13
    for H in (r['H_L'], r['H_R']):
        assert np.isclose(H[:, 2].sum(), o['P_xy'], rtol=1e-8)
    # Uniform state: uy is the wall mean, T carries the stream spread.
    assert np.allclose(r['uy'], 0.1, atol=1e-8)
    assert np.allclose(r['T'], 1.0 + 2.0 / 3.0 * 0.5 ** 2, rtol=1e-8)


@pytest.mark.parametrize('flux', ['kt', 'upwind'])
def test_free_molecular_fourier(flux):
    r = run(_cfg(FOURIER, [0.0], flux=flux, t_end=90.0), outdir=None, verbose=False)
    o = r['oracle']
    for H in (r['H_L'], r['H_R']):
        assert np.isclose(0.5 * H[:, 4].sum(), o['Q'], rtol=1e-8)
    assert np.allclose(r['T'], np.sqrt(0.8 * 1.25), rtol=1e-8)


def test_specular_box_conserves_everything():
    """Specular walls exchange no mass, y-momentum or energy: a sheared,
    non-equilibrium start keeps all three to round-off."""
    walls = {'left': {'kind': 'specular'}, 'right': {'kind': 'specular'}}
    c = _cfg(walls, [-1.0, 0.0, 1.0], t_end=5.0)
    c['SIMULATION_PARAMS']['ic'] = 'linear'          # needs wall u_w: give the IC one
    c['WALLS']['left']['u_w'], c['WALLS']['right']['u_w'] = -0.3, 0.3
    r = run(c, outdir=None, verbose=False)
    h = r['hist']
    assert abs(r['mass_drift']) < 1e-13
    assert np.allclose(h['py'], h['py'][0], rtol=0, atol=1e-13)
    assert np.allclose(h['e'], h['e'][0], rtol=1e-13)


def test_wall_equilibrium_is_steady():
    """Gas at rest at the wall temperature between still diffuse walls, with
    collisions on: nothing should move beyond MC noise (and mass exactly)."""
    walls = {'left': {'kind': 'diffuse', 'T_w': 1.0, 'u_w': 0.0},
             'right': {'kind': 'diffuse', 'T_w': 1.0, 'u_w': 0.0}}
    c = _cfg(walls, [0.0], t_end=1.0, collisions='mc')
    c['SIMULATION_PARAMS'].update(n_coll=2000, n_jobs=1)
    r = run(c, outdir=None, verbose=False)
    assert abs(r['mass_drift']) < 1e-13
    assert np.allclose(r['n'], 1.0, atol=5e-3)
    assert np.allclose(r['T'], 1.0, atol=5e-3)


def test_partition_refusals():
    vel = default_config()['VELOCITY_SPACE']
    with pytest.raises(ValueError, match='include 0'):
        partition_bounds([-1.0, 1.0], vel)
    with pytest.raises(ValueError, match='mirror'):
        partition_bounds([-1.0, 0.0, 2.0], vel)
