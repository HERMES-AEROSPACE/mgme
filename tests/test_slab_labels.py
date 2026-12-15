"""Slab-group collision labels (collision_table/slab_labels) and their oracles.

The labels are the training targets for a universal collision surrogate, so
these tests pin what makes them trustworthy: conservation, b<->c symmetry of
the gain, spectral convergence of the quadrature, the closed-form omega = 1
loss, and agreement with brute-force Monte Carlo of the definition at
omega != 1. The slow Bobylev (omega = 1 gain) comparison lives in
check_slab_labels.py.
"""
import numpy as np
import pytest

from src.collision_table.slab_labels import (SlabGroup, _J01, _J01_tab, _j_table, batch_loss,
                                             pair_gain_density, pair_gain_density_2d,
                                             pair_labels, pair_loss, pair_totals)
from src.collision_table.slab_oracles import _chf, analytic_loss_w1, mc_pair_labels

# Mean inside one box and outside the other; adjacent and overlapping-tail
# pairs; a self pair.
PAIRS = [
    (SlabGroup(-1.0, 0.5, -0.3, 0.8), SlabGroup(0.5, 3.0, 1.8, 0.4)),
    (SlabGroup(2.0, 3.0, -1.0, 0.3), SlabGroup(-3.0, -2.0, 1.0, 0.5)),
    (SlabGroup(-1.0, 1.0, 0.2, 1.0), SlabGroup(-1.0, 1.0, 0.2, 1.0)),
]
XQ = np.linspace(-5.0, 6.0, 23)


@pytest.mark.parametrize('omega', [1.0, 0.7, 0.5])
@pytest.mark.parametrize('gb,gc', PAIRS)
def test_conservation_and_symmetry(gb, gc, omega):
    xq = np.append(XQ, 60.0)
    L = pair_labels(gb, gc, omega, xq, check_symmetry=True)
    scale = np.abs(L['loss']).max(axis=1)
    assert np.all(np.abs(L['net'][:, -1]) < 1e-10 * scale)          # C(+inf) = 0
    assert np.all(np.abs(L['gain'] - L['gain_swapped']).max(axis=1) < 1e-10 * scale)
    # Mass cumulatives are monotone up to quadrature error (~1e-7 at n=16 for
    # overlapping boxes at omega != 1, see test_quadrature_converges).
    assert np.all(np.diff(L['gain'][0]) >= -1e-6 * scale[0])
    assert np.all(np.diff(L['loss'][0]) >= -1e-6 * scale[0])


@pytest.mark.parametrize('omega,pair,tol', [
    (1.0, 0, 1e-8), (0.7, 0, 1e-8),       # disjoint boxes: spectral
    (1.0, 2, 1e-6), (0.7, 2, 1e-6),       # overlapping boxes: the
])                                        # (D, rho) -> 0 corner is algebraic
def test_quadrature_converges(omega, pair, tol):
    gb, gc = PAIRS[pair]
    lo = pair_labels(gb, gc, omega, XQ, n=16, n_lag=24)['net']
    hi = pair_labels(gb, gc, omega, XQ, n=48, n_lag=48)['net']
    scale = np.abs(hi).max(axis=1)
    assert np.all(np.abs(lo - hi).max(axis=1) < tol * scale)


@pytest.mark.parametrize('gb,gc', PAIRS)
def test_loss_matches_closed_form_at_omega_1(gb, gc):
    L = pair_labels(gb, gc, 1.0, XQ)
    ref = analytic_loss_w1(gb, gc, XQ)
    assert np.abs(L['loss'] - ref).max() < 1e-10 * np.abs(ref).max()


# a cold beam whose window spans many sigma, beside a hot group
LOSS_PAIRS = PAIRS + [(SlabGroup(-12.0, 12.0, 4.0, 0.02), SlabGroup(-3.0, 3.0, 0.0, 1.0))]


def _own_scale(L):
    """Per-particle scale: a vx moment that is 0 by symmetry is not a 0 scale."""
    return np.array([L[0], np.sqrt(L[0] * L[2]), L[2]])


@pytest.mark.parametrize('omega', [1.0, 0.7, 0.5])
@pytest.mark.parametrize('gb,gc', LOSS_PAIRS)
def test_pair_loss_matches_label_loss(gb, gc, omega):
    """The loss-only paths (1-D in D, default; 2-D in (vx, wx)) agree with the
    3-D label quadrature's total loss, and with each other per particle."""
    ref = pair_totals(gb, gc, omega, n=32, n_lag=48)
    Lb, Lc = pair_loss(gb, gc, omega)
    assert np.all(np.abs(Lb + Lc - ref) < 1e-7 * _own_scale(ref))
    Lb2, Lc2 = pair_loss(gb, gc, omega, n=32, method='2d')
    for L, L2 in ((Lb, Lb2), (Lc, Lc2)):
        assert np.all(np.abs(L - L2) < 1e-7 * _own_scale(L2))


@pytest.mark.parametrize('p', [0.5, 0.3, 0.19])
def test_j_table(p):
    tab = _j_table(p)
    z = np.exp(np.random.default_rng(0).uniform(np.log(1e-8), np.log(1e3), 2000))
    for zz in z:
        exact, tabbed = _J01(p, zz), _J01_tab(p, zz, tab)
        assert abs(tabbed[0] / exact[0] - 1) < 1e-11
        assert abs(tabbed[1] / exact[1] - 1) < 1e-11


def test_batch_loss_matches_pair_loss():
    """batch_loss (params in numba, one call) == pair_loss, and stays finite
    for a box whose mean is on its far side (a ~1e-17-wide vx interval once
    rounded log Z to -inf: 0 * inf in the moments)."""
    groups = [g for pair in LOSS_PAIRS for g in pair] + [
        SlabGroup(-1.6666666666666667, -0.8333333333333334, 6.261e-14, 1.0),
        SlabGroup(-3.3333333333333335, -2.5, 2.158e-11, 1.0)]
    a, b, m, T = (np.array([getattr(g, k) for g in groups]) for k in 'abmT')
    pb, pc = np.triu_indices(len(groups))
    for omega in (0.7, 1.0):
        Lb, Lc = batch_loss(a, b, m, T, pb, pc, omega)
        assert np.isfinite(Lb).all() and np.isfinite(Lc).all()
        for k in range(pb.size):
            rb, rc = pair_loss(groups[pb[k]], groups[pc[k]], omega)
            assert np.allclose(Lb[k], rb, rtol=1e-12, atol=1e-14)
            assert np.allclose(Lc[k], rc, rtol=1e-12, atol=1e-14)


@pytest.mark.parametrize('gb,gc', PAIRS)
def test_pair_loss_closed_form_at_omega_1(gb, gc):
    Lb, Lc = pair_loss(gb, gc, 1.0)
    assert np.array_equal(Lb, gb.moments()[[0, 1, 4]])
    assert np.array_equal(Lc, gc.moments()[[0, 1, 4]])


@pytest.mark.parametrize('g', [g for pair in PAIRS for g in pair])
def test_characteristic_function(g):
    v, w = np.polynomial.legendre.leggauss(200)
    v = g.a + (g.b - g.a) * (v + 1) / 2
    w = w * (g.b - g.a) / 2 * g.pdf(v)
    t = np.array([0.0, 0.7, 3.0, 11.0])
    h, J1, J2 = _chf(g, t)
    E = np.exp(1j * np.outer(t, v))
    for got, ref in ((h, E @ w), (J1, E @ (w * v)), (J2, E @ (w * v * v))):
        assert np.abs(got - ref).max() < 1e-10


@pytest.mark.parametrize('omega', [0.7, 1.0])
def test_matches_monte_carlo(omega):
    """Within 5 standard errors (2e6 collisions). The 1e-5 floor covers the
    far tails, where MC has no samples and so reports zero error."""
    for gb, gc in PAIRS:
        L = pair_labels(gb, gc, omega, XQ)
        M = mc_pair_labels(gb, gc, omega, XQ, n_samples=2 * 10**6, batch=2 * 10**5, seed=1)
        scale = np.abs(L['loss']).max(axis=1, keepdims=True)
        for k in ('gain', 'loss', 'net'):
            assert np.all(np.abs(L[k] - M[k]) <= 5 * M[k + '_se'] + 1e-5 * scale)


# ---------------------------------------------------------- peaked groups

@pytest.mark.parametrize('gb,gc', [
    (SlabGroup(-5.5, -2.375, -4.0, 0.04), SlabGroup(0.0, 2.25, 1.0, 1.0)),   # cold beam in a wide box
    (SlabGroup(0.0, 3.0, -2.0, 0.1), SlabGroup(-2.0, 0.0, -1.0, 0.5)),        # steep exponential edge
    (SlabGroup(-5.5, -2.375, -4.0, 0.01), SlabGroup(-5.5, -2.375, -4.0, 0.01)),
])
def test_peaked_groups(gb, gc):
    """Groups much narrower than their box: the window + sigma-panels keep
    the default rule accurate (it was 1e-4 to O(1) wrong without them)."""
    xq = np.linspace(-6.0, 7.0, 27)
    lo = pair_labels(gb, gc, 0.7, xq)
    hi = pair_labels(gb, gc, 0.7, xq, n=32, n_lag=32)
    scale = np.abs(hi['loss']).max(axis=1, keepdims=True)
    assert np.all(np.abs(lo['net'] - hi['net']) < 1e-7 * scale)


# ---------------------------------------------------------------- sampler

def test_maxwellian_slab_moments_sum_to_whole():
    from src.collision_table.slab_sampler import maxwellian_slab_moments
    edges = np.array([-30.0, -1.0, 0.3, 0.31, 2.0, 30.0])
    U = maxwellian_slab_moments(0.4, 0.7, edges).sum(axis=0)
    assert np.allclose(U, [1.0, 0.4, 0.0, 0.0, 0.4 ** 2 + 3 * 0.7], atol=1e-12)


def test_cell_fit_normalize_and_to_physical():
    from src.collision_table.slab_sampler import fit_groups, make_cell, mixture_cell, to_physical
    rng = np.random.default_rng(5)
    for _ in range(5):
        edges, U, meta = mixture_cell(rng)
        cell = make_cell(edges, U, 1, meta)
        gs = [g for g in fit_groups(U, edges) if g is not None]
        tot = sum(n * g.moments() for g, n in zip(cell['groups'], cell['n']))
        assert np.allclose(tot[[0, 1, 4]], [1.0, 0.0, 3.0], atol=1e-12)
        x = cell['u'] + cell['s'] * np.array([-0.5, 0.8])
        P = pair_labels(gs[0], gs[-1], 0.8, x)['net']
        N = pair_labels(cell['groups'][0], cell['groups'][-1], 0.8, (x - cell['u']) / cell['s'])['net']
        assert np.allclose(to_physical(N, cell['u'], cell['s'], 0.8), P, rtol=1e-9, atol=1e-12)


def test_assemble_offsets():
    from src.collision_table.slab_sampler import assemble, label_cell, make_cell, mixture_cell
    rng = np.random.default_rng(6)
    cells = []
    while len(cells) < 2:
        c = make_cell(*mixture_cell(rng)[:2], 1, None)
        if c is not None and len(c['groups']) <= 4:
            cells.append(c)
    res = [label_cell(c, 0.7, n=8, n_lag=12) for c in cells]
    d = assemble(cells, [0.7, 0.7], res)
    for i, (c, r) in enumerate(zip(cells, res)):
        G = len(c['groups'])
        assert d['cell_g0'][i + 1] - d['cell_g0'][i] == G
        assert d['cell_p0'][i + 1] - d['cell_p0'][i] == G * (G + 1) // 2
        p = d['cell_p0'][i]
        nq = d['cell_q0'][i + 1] - d['cell_q0'][i]
        assert d['lab_off'][p + 1] - d['lab_off'][p] == nq
        assert np.array_equal(d['lab'][d['lab_off'][p]:d['lab_off'][p + 1]], r['lab'][0])


@pytest.mark.parametrize('omega', [1.0, 0.7])
@pytest.mark.parametrize('gb,gc', LOSS_PAIRS)
def test_gain_density_2d_matches_3d(gb, gc, omega):
    """Closed-form-transverse density == the 3-D label rule's density in the
    bulk (where the 3-D rule is accurate), and d1 = x d0 exactly."""
    x = np.linspace(-4.0, 7.0, 12)
    ref = pair_gain_density(gb, gc, omega, x, n=32, n_lag=32)
    d = pair_gain_density_2d(gb, gc, omega, x)
    bulk = ref[0] > 1e-6 * ref[0].max()
    for c in (0, 2):
        assert np.all(np.abs(d[c][bulk] - ref[c][bulk]) < 2e-6 * np.abs(ref[c][bulk]))
    assert np.array_equal(d[1], x * d[0])


@pytest.mark.parametrize('omega', [1.0, 0.7])
def test_gain_density_2d_integrates_to_cumulative(omega):
    """Slab integrals of the density == differences of the cumulative label,
    and the density stays positive and converged far out in the tails."""
    gb, gc = PAIRS[0]
    edges = np.array([-2.0, -1.0, 0.5, 2.0, 3.0, 4.0])     # every box edge is a slab edge
    C = pair_labels(gb, gc, omega, edges)['gain']
    glx, glw = np.polynomial.legendre.leggauss(40)
    for k in range(edges.size - 1):
        a, b = edges[k], edges[k + 1]
        x = 0.5 * (a + b) + 0.5 * (b - a) * glx
        # the density has kinks at the boxes' edges (-1, 0.5, 3): those are slab edges here
        I = pair_gain_density_2d(gb, gc, omega, x) @ (0.5 * (b - a) * glw)
        assert np.all(np.abs(I - (C[:, k + 1] - C[:, k])) < 1e-10 * np.abs(C[:, -1]).max())
    far = np.array([-15.0, -10.0, 12.0, 18.0])
    lo, hi = pair_gain_density_2d(gb, gc, omega, far, 16), pair_gain_density_2d(gb, gc, omega, far, 32)
    assert np.all(lo[0] > 0) and np.all(np.abs(lo[0] / hi[0] - 1) < 1e-6)
