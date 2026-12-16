"""Regression guard for the shock's KT transport (shock_helper.KT_central2).

KT_central2 is the interface-loop form: each interface flux is computed once
and scattered to its two neighbours. It replaced an older per-cell form
(H_plus / H_minus differencing) and was checked equal to it to 1e-13 on random
and real shock fields; that older form has been deleted. data/
kt_central2_reference.npz holds the interface-loop output, saved while both
forms existed and still agreed, so this test pins the matched-partition path
for later milestones (M1 masking, M2 mixed-partition flux).
"""
import os

import numpy as np
import pytest

from src.shock_helper import KT_central2

REF = os.path.join(os.path.dirname(__file__), 'data', 'kt_central2_reference.npz')


def _random_case(seed, numXj, n_groups):
    """Realistic-shape random inputs. KT is purely algebraic in U/F/bounds, so
    physical realizability isn't needed to exercise every branch bit-for-bit."""
    rng = np.random.default_rng(seed)
    # Smooth-ish fields so the minmod branches see a mix of limited/unlimited
    # slopes rather than pure noise (both are exercised, but this is closer to a
    # real profile).
    x = np.linspace(0.0, 1.0, numXj)[:, None, None]
    base = 1.0 + 0.5 * np.tanh(8.0 * (x - 0.5))          # a shock-like ramp
    U = base + 0.05 * rng.standard_normal((numXj, n_groups, 5))
    F = 0.3 * base + 0.05 * rng.standard_normal((numXj, n_groups, 5))
    # group_bounds: [xlo, xhi, ylo, yhi, zlo, zhi]; only cols 0:2 feed a_plus.
    xedges = np.linspace(-6.0, 6.0, n_groups + 1)
    bounds = np.zeros((n_groups, 6))
    bounds[:, 0] = xedges[:-1]
    bounds[:, 1] = xedges[1:]
    bounds[:, 2] = bounds[:, 4] = -8.0
    bounds[:, 3] = bounds[:, 5] = 8.0
    return U, F, bounds


@pytest.mark.parametrize("theta", [1.0, 0.8, 1.5])
@pytest.mark.parametrize("numXj,n_groups", [(12, 4), (40, 7), (7, 2)])
def test_matches_frozen_reference(theta, numXj, n_groups):
    U, F, bounds = _random_case(seed=1234, numXj=numXj, n_groups=n_groups)
    k = KT_central2(U, F, numXj, n_groups, 0.005, 0.2, bounds, theta)
    k_ref = np.load(REF)[f'k_{numXj}_{n_groups}_{theta}']
    assert np.allclose(k, k_ref, rtol=0.0, atol=1e-13), \
        "max abs diff = {:.3e}".format(np.max(np.abs(k - k_ref)))
    # Ghost/BC cells carry no transport update.
    assert not np.any(k[0]) and not np.any(k[-1])


def test_telescoping_conservation():
    """Sum of the update over interior cells equals the net boundary flux
    (inlet - outlet), the property M2 must preserve."""
    numXj, n_groups = 30, 5
    U, F, bounds = _random_case(seed=7, numXj=numXj, n_groups=n_groups)
    dx = 0.2
    k = KT_central2(U, F, numXj, n_groups, 0.005, dx, bounds, 1.0)

    a = float(np.max(np.abs(bounds[:, 0:2])))
    H_in = 0.5 * (F[0] + F[1]) - 0.5 * a * (U[1] - U[0])
    H_out = 0.5 * (F[-2] + F[-1]) - 0.5 * a * (U[-1] - U[-2])
    net = (k[1:-1].sum(axis=0)) * dx          # Σ interior k · dx
    assert np.allclose(net, H_in - H_out, rtol=0.0, atol=1e-12)


def _signed_bounds(n_groups):
    """Like _random_case's bounds but with a cut at vx = 0 (n_groups even)."""
    xedges = np.linspace(-6.0, 6.0, n_groups + 1)
    b = np.zeros((n_groups, 6))
    b[:, 0], b[:, 1] = xedges[:-1], xedges[1:]
    b[:, 2] = b[:, 4] = -8.0
    b[:, 3] = b[:, 5] = 8.0
    return b


def test_upwind_telescopes_and_uses_upwind_side():
    numXj, n_groups, dx = 30, 6, 0.2
    U, F, _ = _random_case(seed=11, numXj=numXj, n_groups=n_groups)
    b = _signed_bounds(n_groups)
    k = KT_central2(U, F, numXj, n_groups, 0.005, dx, b, 1.0, flux='upwind')
    pos = b[:, 0] >= 0.0
    H_in = np.where(pos[:, None], F[0], F[1])
    H_out = np.where(pos[:, None], F[-2], F[-1])
    assert np.allclose(k[1:-1].sum(axis=0) * dx, H_in - H_out, rtol=0.0, atol=1e-12)
    # Constant F: every interface flux equals it, so the interior update is 0.
    Fc = np.broadcast_to(F[5], F.shape).copy()
    k = KT_central2(U, Fc, numXj, n_groups, 0.005, dx, b, 1.0, flux='upwind')
    assert np.allclose(k, 0.0, atol=1e-13)


def test_upwind_refuses_straddling_group():
    U, F, b = _random_case(seed=1, numXj=10, n_groups=3)     # middle group spans vx = 0
    with pytest.raises(ValueError, match='sign-definite'):
        KT_central2(U, F, 10, 3, 0.005, 0.2, b, 1.0, flux='upwind')
