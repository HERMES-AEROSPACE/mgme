"""M0 regression: the interface-loop KT_central2_v2 must reproduce KT_central2.

The spatially-adaptive velocity-partition plan (agile-drifting-treehouse) rewrites
transport as a per-interface loop so a mismatched-partition seam can splice in
overlay-remapped face states. Milestone M0's exit check is that this refactor is
behavior-identical on the matched (uniform) partition -- i.e. KT_central2_v2 == the
original KT_central2 to ~1e-13. This test pins that invariant so later milestones
(M1 masking, M2 mixed-partition flux) can't silently perturb the matched path.
"""
import numpy as np
import pytest

from src.shock_helper import KT_central2, KT_central2_v2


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


@pytest.mark.parametrize("uniform_a_plus", [True, False])
@pytest.mark.parametrize("theta", [1.0, 0.8, 1.5])
@pytest.mark.parametrize("numXj,n_groups", [(12, 4), (40, 7), (7, 2)])
def test_interface_loop_matches_legacy(uniform_a_plus, theta, numXj, n_groups):
    U, F, bounds = _random_case(seed=1234, numXj=numXj, n_groups=n_groups)
    dt, dx, a_plus_scale = 0.005, 0.2, 0.9

    k_old = KT_central2(U, F, numXj, n_groups, dt, dx, bounds, theta,
                        uniform_a_plus, a_plus_scale)
    k_new = KT_central2_v2(U, F, numXj, n_groups, dt, dx, bounds, theta,
                           uniform_a_plus, a_plus_scale)

    assert np.allclose(k_new, k_old, rtol=0.0, atol=1e-13), \
        "max abs diff = {:.3e}".format(np.max(np.abs(k_new - k_old)))
    # Ghost/BC cells must stay untouched in both.
    assert not np.any(k_new[0]) and not np.any(k_new[-1])


def test_telescoping_conservation():
    """Sum of the interface-loop update over interior cells equals the net
    boundary flux (inlet - outlet), the property M2 must preserve."""
    numXj, n_groups = 30, 5
    U, F, bounds = _random_case(seed=7, numXj=numXj, n_groups=n_groups)
    dt, dx = 0.005, 0.2
    k = KT_central2_v2(U, F, numXj, n_groups, dt, dx, bounds, 1.0, True, 1.0)

    a = float(np.max(np.abs(bounds[:, 0:2])))
    H_in = 0.5 * (F[0] + F[1]) - 0.5 * a * (U[1] - U[0])
    H_out = 0.5 * (F[-2] + F[-1]) - 0.5 * a * (U[-1] - U[-2])
    net = (k[1:-1].sum(axis=0)) * dx          # Σ interior k · dx
    assert np.allclose(net, H_in - H_out, rtol=0.0, atol=1e-12)
