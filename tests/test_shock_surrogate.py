"""Shock collision surrogate (collision_table/shock_pair + physics/collide_surrogate).

The v3 model exists because v2 let a bystander group's gain go negative (pair
(4,4) -> group 1 in the cold upstream), which trapped that group in an
unfittable state for the rest of the run. These tests pin the properties that
fix it: the log-link fit, and deposits that are non-negative and realizable for
any input.
"""
import os

import numpy as np
import pytest

from src.collision_table.shock_pair import design, exponents, loglink_fit
from src.physics.collide_surrogate import load_model, model_args, surrogate_rates

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
MODEL_V3 = os.path.join(ROOT, 'src', 'collision_table', 'results', 'shock_Ma3_7g_pair_v3.npz')


def test_loglink_fit_recovers_exponential_with_zeros():
    """Counts drawn from mu = exp(cubic) spanning ~5 decades, many exactly 0.
    The fit stays positive, tracks mu where it is resolvable, and its total
    equals the labels' total (score equation of the constant term)."""
    rng = np.random.default_rng(0)
    z = rng.uniform(-1, 1, size=(4000, 2))
    A = design(z, exponents(2, 3))
    eta = 2.0 + 4.0 * z[:, 0] + 1.5 * z[:, 0] * z[:, 1] - 0.8 * z[:, 1] ** 2
    mu = np.exp(eta)
    y = rng.poisson(mu).astype(float) * 1e-6          # scaled counts, like MC labels
    assert np.mean(y == 0) > 0.1
    beta, it = loglink_fit(A, y)
    fit = np.exp(A @ beta)
    assert it < 200
    assert np.all(fit > 0)
    assert np.isclose(fit.sum(), y.sum(), rtol=1e-8)
    big = mu > 50
    assert np.median(np.abs(fit[big] / (1e-6 * mu[big]) - 1)) < 0.05


@pytest.mark.skipif(not os.path.exists(MODEL_V3), reason='v3 model not present')
def test_v3_deposits_nonnegative_and_realizable():
    """Random (also out-of-range) group states: every bystander deposit has
    n >= 0 and e >= px^2 / n, and each cell conserves n, px, e."""
    M = load_model(MODEL_V3)
    assert int(M['version']) == 3
    args = model_args(M)
    B = M['bounds']
    G = len(B)
    rng = np.random.default_rng(1)
    N = 400
    U = np.zeros((N, G, 5))
    for g in range(G):
        lo, hi = M['lo'][g], M['hi'][g]
        w = hi - lo
        ux = rng.uniform(lo[0] - 0.2 * w[0], hi[0] + 0.2 * w[0], N)
        T = np.exp(rng.uniform(lo[1] - 0.3 * w[1], hi[1] + 0.3 * w[1], N))
        n = 10 ** rng.uniform(-6, 0, N)
        U[:, g, 0] = n
        U[:, g, 1] = n * ux
        U[:, g, 4] = n * (ux ** 2 + 1.5 * T)
    ok = np.ones((N, G), np.bool_)
    total, _ = surrogate_rates(U, ok, *args)
    for k in (0, 1, 4):
        assert np.max(np.abs(total[..., k].sum(axis=1))) < 1e-12 * max(1.0, np.abs(total[..., k]).max())
    for p, (b, c) in enumerate(M['pairs']):
        one = tuple(x[p:p + 1] if j < 8 else x for j, x in enumerate(args))
        r, _ = surrogate_rates(U, ok, *one)
        for a in range(G):
            if a in (b, c):
                continue
            n, px, e = r[:, a, 0], r[:, a, 1], r[:, a, 4]
            assert np.all(n >= 0.0) and np.all(e >= 0.0)
            assert np.all(e * n >= px * px * (1 - 1e-12))
