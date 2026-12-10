"""End-to-end smoke of the real shock driver: a few steps of run_simulation()
for each collision model, in-process (one joblib worker), writing to a temp
dir. Checks that the full step (BC, AMR signal pass, batched maxent fit,
collide or surrogate, analytic flux, KT transport, dump-step diagnostics)
runs and leaves a finite state of the expected shape.

Earlier versions re-implemented the driver loop inline, which let the copy
drift from the driver; this runs the driver itself.
"""
import os

import numpy as np
import pytest

from src.config_1d import PHYS_SPACE
from src.physics.collide import seed_collide

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
SURROGATE = os.path.join(ROOT, 'src', 'collision_table', 'results',
                         'shock_Ma3_7g_pair_v2.npz')
MA3_CUTS = '-2.375,0,0.75,2.3125,3.875,5.4375'   # partition the model was trained on


def _run(monkeypatch, tmp_path, n_steps, **env):
    from src.drivers.boltzmann_shock import run_simulation
    monkeypatch.setenv('MGME_OUTDIR', str(tmp_path))
    monkeypatch.setenv('MGME_MAXSTEPS', str(n_steps))
    monkeypatch.setenv('MGME_NJOBS', '1')
    for k, v in env.items():
        monkeypatch.setenv(k, v)
    seed_collide(1)
    run_simulation()
    return np.load(tmp_path / f'U{n_steps}.npy')


def _check(U, n_groups=None):
    assert U.shape[0] == PHYS_SPACE['num_xj'] and U.shape[2] == 5
    if n_groups is not None:
        assert U.shape[1] == n_groups
    assert np.all(np.isfinite(U))
    assert np.all(U[:, :, 0].sum(axis=1) > 0.0)


def test_end_to_end_mc(monkeypatch, tmp_path):
    """Monte Carlo collide() with runtime AMR."""
    U = _run(monkeypatch, tmp_path, 50)
    _check(U)
    for name in ('Tx50.npy', 'tau50.npy', 'q50.npy', 'bounds50.npy'):
        assert (tmp_path / name).exists()
    Tx = np.load(tmp_path / 'Tx50.npy')
    assert np.all(np.isfinite(Tx)) and np.all(Tx[1:-1] > 0.0)


@pytest.mark.skipif(not os.path.exists(SURROGATE), reason='surrogate model not present')
def test_end_to_end_surrogate(monkeypatch, tmp_path):
    """Collision surrogate on its fixed 7-group Ma3 partition."""
    U = _run(monkeypatch, tmp_path, 50, MGME_FIXED_CUTS=MA3_CUTS,
             MGME_COLLISION='surrogate', MGME_SURROGATE=SURROGATE)
    _check(U, n_groups=7)
