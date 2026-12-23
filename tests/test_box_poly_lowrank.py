"""The small-group BGK blend of the low-rank cubic rates (box_poly_lowrank._relax_small)."""
import numpy as np

from src.collision_table.box_poly_lowrank import _relax_small

IDX, SHARE = [0, 1, 2, 4], (1e-6, 1e-5)


def _cell():
    """Three groups: one large, one inside the blending band, one far below it."""
    n = np.array([1.0, 3e-6, 1e-9])
    M = np.outer(n, [1.0, 0.3, -0.2, 0.0, 1.5])[None]
    U = M * np.array([1.0, 0.5, 1.2])[None, :, None]
    LM = np.stack([0.7 * M[..., i] for i in IDX], -1)
    C = np.random.default_rng(0).standard_normal((1, 3, 4)) * n[None, :, None]
    C[:, 0] -= C.sum(1)                              # the rates conserve before the blend
    return U, M, LM, C


def test_blend_conserves_and_relaxes_the_smallest_group():
    U, M, LM, C = _cell()
    new = C.copy()
    _relax_small(U, M, LM, SHARE, new)
    np.testing.assert_allclose(new.sum(1), 0.0, atol=1e-15)
    np.testing.assert_allclose(new[0, 2], 0.7 * (M - U)[0, 2, IDX], rtol=1e-12)
    assert not np.allclose(new[0, 1], C[0, 1], rtol=1e-3)


def test_large_groups_are_untouched():
    U, M, LM, C = _cell()
    U[0, 1:], M[0, 1:] = 0.2 * U[0, 0], 0.2 * M[0, 0]
    new = C.copy()
    _relax_small(U, M, LM, SHARE, new)
    np.testing.assert_allclose(new, C, rtol=0, atol=1e-15)


def test_equilibrium_stays_put():
    _, M, LM, C = _cell()
    new = np.zeros_like(C)
    _relax_small(M, M, LM, SHARE, new)
    np.testing.assert_array_equal(new, 0.0)
