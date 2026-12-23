"""The low-rank cubic rates (box_poly_lowrank): the small-group BGK blend and the choice of training rows."""
import numpy as np

from src.collision_table import box_poly_lowrank as LR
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


def test_selected_rows_reproduce_the_full_least_squares_fit():
    rng = np.random.default_rng(0)
    x = rng.uniform(-1.0, 1.0, (6000, 2))
    F = np.column_stack([x[:, 0] ** i * x[:, 1] ** j for i in range(4) for j in range(4 - i)])
    w = np.exp(rng.uniform(-6.0, 0.0, len(x)))[:, None]              # most rows carry little weight
    y = np.exp(x[:, :1] - 0.5 * x[:, 1:])                            # not in the span of F
    full = np.linalg.lstsq(F * w, y * w, rcond=None)[0]
    i, r = LR._select(F * w, 400, rng)
    assert abs(i.size - 400) <= 1 and np.unique(i).size == i.size
    g = w[i] * r[:, None]
    part = np.linalg.lstsq(F[i] * g, y[i] * g, rcond=None)[0]
    err = [np.linalg.norm(w * (F @ c - y)) for c in (full, part)]
    assert err[1] < 1.1 * err[0]


def test_select_keeps_every_row_of_a_small_set():
    i, r = LR._select(np.ones((50, 3)), 400, np.random.default_rng(0))
    assert np.array_equal(i, np.arange(50)) and np.all(r == 1.0)


def _one_group(a, b, V, n=2.0):
    """Moments (1, 1, 5) of a group with mean (a, b, 0) and total variance V."""
    return n * np.array([[[1.0, a, b, 0.0, a * a + b * b + V]]])


def _fitted_loss(a, b, V, n=2.0, nu=5.0):
    """A loss as fitted: particles 0.03 faster in vx than the state it was fitted at, 5% more spread."""
    q = a + 0.03
    return nu * n * np.array([[[1.0, q, b, q * q + b * b + 1.05 * V]]])


def test_loss_beyond_the_fitted_range_keeps_a_group_realizable():
    """Range: vx 0.1..0.9, vy 0.1..0.9, V 0.3..3 in the box [0, 1]^2. A loss evaluated at the clamped
    features takes the group's own energy and cannot push its mean through a wall."""
    lv = np.sqrt([0.1, 1.0])
    mid, half = np.array([[0.5, 0.5, lv.mean()]]), np.array([[0.4, 0.4, 0.5 * np.ptp(lv)]])
    box, use = np.array([[0.0, 1.0, 0.0, 1.0, -6.0, 6.0]]), np.ones((1, 1), bool)
    U, L = _one_group(0.5, 0.5, 1.0), _fitted_loss(0.5, 0.5, 1.0)
    ref = L.copy()
    LR._loss_beyond_range(U, use, mid, half, box, L)
    assert np.array_equal(L, ref)                            # inside the range: untouched
    for a, V in ((0.5, 1e-4), (0.999, 1.0), (0.999, 1e-4)):
        U, L = _one_group(a, 0.5, V), _fitted_loss(min(a, 0.9), 0.5, max(V, 0.3))
        LR._loss_beyond_range(U, use, mid, half, box, L)
        W = U[0, 0].copy()
        for _ in range(500):                                 # shrink at a fixed shape: only the loss acts
            W[[0, 1, 2, 4]] -= 1e-3 * L[0, 0] * W[0] / U[0, 0, 0]
            m = W[1:3] / W[0]
            assert W[4] / W[0] - m @ m > 0.0 and np.all((m > 0.0) & (m < 1.0))
    V = 0.3 * (1.0 - 1e-9)                                   # continuous across the edge of the range
    U, L = _one_group(0.5, 0.5, V), _fitted_loss(0.5, 0.5, 0.3)
    ref = L.copy()
    LR._loss_beyond_range(U, use, mid, half, box, L)
    np.testing.assert_allclose(L, ref, rtol=1e-7)
