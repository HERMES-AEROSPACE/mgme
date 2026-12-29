"""drivers/shock_boxes: AMR in vx times fixed (vy, vz) boxes."""
import numpy as np
import pytest

from src import config_1d as C
from src.amr import VelocityGroup, shock_amr
from src.amr.shock_amr import halve_boxes, update_slab_signals
from src.drivers.shock_boxes import run, shock_states, transverse_edges
from src.physics.box_mc import fit_flux, half_rates, mirror_average, wide_fit
from src.shock_helper import ic_analytic

EX = np.array([-5.5, 0., 2., 7.])
EY = np.array([-6.5, -1.5, 1.5, 6.5])
BOXES = np.array([[EX[i], EX[i+1], EY[j], EY[j+1], EY[k], EY[k+1]]
                  for i in range(3) for j in range(3) for k in range(3)])


def _maxwellian(boxes=BOXES):
    return ic_analytic(np.array([1., 3.]), np.array([2.87, .96]), np.array([1.1, 4.]), 2, boxes)


def test_rates_conserve_and_vanish_at_equilibrium():
    U = _maxwellian()
    lam, ok, _ = fit_flux(U, np.zeros_like(U), BOXES, 1e-7)
    R = half_rates(U, lam, ok, BOXES, EX, EY, EY, 200000, 1., .7)
    R = mirror_average(R, (6, 3, 3))
    loss = U[:, :, 0].sum(1)**2
    assert np.abs(R.sum(1)).max() < 1e-9 * loss.max()
    assert (np.abs(R[..., 0]).max(1) / loss).max() < 5e-3


def test_halving_is_exact_for_a_maxwellian():
    U = _maxwellian()
    lam, ok, _ = fit_flux(U, np.zeros_like(U), BOXES, 1e-7)
    for g in (4, 13, 22):                                 # the central boxes
        assert ok[:, g].all()
        a, b = BOXES[g, :2]
        left, right = halve_boxes(U[:, g], lam[:, g], ok[:, g], a, b)
        want = _maxwellian(np.array([[a, .5 * (a + b), *BOXES[g, 2:]]]))[:, 0]
        np.testing.assert_allclose(left, want, atol=1e-6 * U[:, g, 0].max())
        np.testing.assert_allclose(left + right, U[:, g], rtol=1e-13, atol=1e-15)


def test_wide_fit_handles_positive_lam4():
    """Mass piled up at both walls: variance above the uniform one."""
    box = np.array([0., 1., 0., 1., 0., 1.])
    u = np.array([.5, .5, .5])
    V = 3 * .11                                           # uniform: 3 / 12
    U = np.array([2., *(2 * u), 2 * (V + (u * u).sum())])
    lam, m = np.zeros(5), np.zeros((3, 4))
    assert wide_fit(U, np.zeros(5), box, lam, m)
    assert lam[4] > 0
    np.testing.assert_allclose(m[:, 1], u, atol=1e-6)
    np.testing.assert_allclose(m[:, 2].sum(), U[4] / U[0], rtol=1e-6)


@pytest.mark.parametrize('cuts,n_t', [((-1.5, 1.5), 9), ((), 1)])
def test_short_run_splits_and_keeps_the_end_states(tmp_path, cuts, n_t):
    U, boxes = run({'num_xj': 61, 'n_coll': 2000, 'transverse_cuts': cuts, 'threads': 4},
                   str(tmp_path), max_steps=60)
    assert len(boxes) % n_t == 0 and len(boxes) > 2 * n_t
    assert not ((boxes[:, 0] < 0) & (boxes[:, 1] > 0)).any()
    assert np.isfinite(U).all()
    rho = U[..., 0].sum(1)
    np.testing.assert_allclose(rho[[1, -2]], [1., shock_states(3.)[1][0]], rtol=2e-2)
    assert np.load(tmp_path / 'U60.npy').shape == (59, len(boxes), 5)


def test_slab_without_a_fit_gets_its_signal_later(monkeypatch):
    """A slab whose first fit fails has no samples: no crash, no split. Once fitted it must be able to split."""
    amr = dict(C.AMR, split_mode='binary', split_axes=[0])
    VelocityGroup.set_amr_config(amr)
    VelocityGroup.set_master_grid(dict(C.MASTER_GRID, bounds=((0., 4.), (-6.5, 6.5), (-6.5, 6.5)), spacing=(.02, 1., 1.)))
    leaf = VelocityGroup(bounds=np.array([[0., 4.], [-6.5, 6.5], [-6.5, 6.5]]), depth=0, max_depth=8,
                         split_axes=[0], split_mode='binary')
    box = np.array([[0., 4., -6.5, 6.5, -6.5, 6.5]])
    cold, hot = (ic_analytic(np.ones(1), np.array([u]), np.array([T]), 1, box) for u, T in ((1., .5), (2.5, 1.5)))
    rates = np.ones((1, 1, 2, 5))
    with monkeypatch.context() as m:
        m.setattr(shock_amr, 'fit_maxent_weights', lambda *a, **k: None)
        assert update_slab_signals([leaf], cold, rates, .1, amr) == []
    assert update_slab_signals([leaf], cold, rates, .1, amr) == []
    assert leaf.kl_accum < 1e-6
    assert update_slab_signals([leaf], hot, rates, .1, amr) == [0]


def test_bad_options_raise():
    with pytest.raises(ValueError):
        run({'ncoll': 5})
    with pytest.raises(ValueError):
        run({'mach': 3.5})
    with pytest.raises(ValueError):
        transverse_edges((-1., 2.), 6.5, 3.)
