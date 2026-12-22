"""The equilibrium-exact box operator (collision_table/box_delta). Needs an exported box_delta_*.npz (untracked)."""
import os

import numpy as np
import pytest

from src.drivers.boltzmann_2d import partition_bounds
from src.physics.maxent_batch import fit_cells_analytic
from src.wall_bc import maxwellian_box

NET = os.path.join(os.path.dirname(__file__), '..', 'src', 'collision_table', 'results', 'box_delta_pilot.npz')


def test_zero_at_equilibrium_and_conservative():
    if not os.path.exists(NET):
        pytest.skip('no trained network')
    from src.collision_table.box_delta import BoxDeltaRates
    v = (-4.5, 4.5)
    b = partition_bounds([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], {'cx_range': v, 'cy_range': v, 'cz_range': v})
    M = np.array([maxwellian_box(1.0, (0.2, 0.0, 0.0), 1.0, x)[0] for x in b])
    W = np.array([maxwellian_box(1.0, (0.0, 0.0, 0.0), 1.2, x)[0] for x in b])
    U = np.stack([M, np.where((b[:, 2] >= 0)[:, None], W, M)])
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), b, 1e-5, 4.0)
    op = BoxDeltaRates(NET, 0.7, 1.0, b, 1e-5, threads=4)
    k = op(U, lam, ok)
    assert np.abs(k[0]).max() < 1e-7
    assert np.abs(k[1]).max() > 1e-3
    assert np.abs(k.sum(1)).max() < 1e-13
    assert op.stats['bad'] == 0
    with pytest.raises(ValueError):
        BoxDeltaRates(NET, 1.0, 1.0, b, 1e-5)


def test_maxwellian_rows_share_axis_nodes_exactly():
    """_prepare_M (axis nodes set up once per cell) = box_fast._prepare, bitwise."""
    from src.collision_table import box_delta as BD
    from src.collision_table import box_fast as BF
    e = np.array([-6.0, -1.0, 0.3, 1.2, 6.0])
    b = np.array([[e[i], e[i + 1], e[j], e[j + 1], -8.0, 8.0] for i in range(4) for j in range(4)])
    b = b[np.random.default_rng(0).permutation(16)]            # group order must not matter
    ix, iy = np.searchsorted(e, b[:, 0]), np.searchsorted(e, b[:, 2])
    grp = np.empty((3, 16, 7))
    for c, (u, v, T) in enumerate(((0.2, 0.0, 0.5), (-0.4, 0.3, 0.8), (1.0, -0.5, 0.3))):
        grp[c] = np.column_stack([b[:, 0], b[:, 1], np.full(16, u), b[:, 2], b[:, 3], np.full(16, v), np.full(16, T)])
    iu, ju = np.triu_indices(16)
    pc = np.repeat([0, 2], iu.size)                            # cell 1 has no rows
    pb, pg = np.tile(iu, 2), np.tile(ju, 2)
    glx, glw = np.polynomial.legendre.leggauss(4)
    p = 0.3
    tab = BF.k_table(p)
    new = lambda: [np.zeros((pc.size, m)) for m in (4, 4, 2, 13, BF.NPAN + 1, BF.NPAN + 1, 3)]
    A, B = new(), new()
    BF._prepare(pc, pb, pg, grp, p, glx, glw, tab, *A)
    BD._prepare_M(np.array([0, iu.size, pc.size]), pc, pb, pg, grp, ix, iy, 4, 4, p, glx, glw, tab, *B)
    for x, y in zip(A, B):
        assert np.array_equal(x, y)


@pytest.fixture(scope='module')
def linear_op():
    if not os.path.exists(NET):
        pytest.skip('no trained network')
    from src.collision_table.box_delta import BoxDeltaRates
    from src.collision_table.box_linear import BoxLinearRates
    v = (-4.5, 4.5)
    b = partition_bounds([-1.0, 0.0, 1.0], [-1.0, 0.0, 1.0], {'cx_range': v, 'cy_range': v, 'cz_range': v})
    return BoxLinearRates(BoxDeltaRates(NET, 0.7, 1.0, b, 1e-5, threads=4), (0.1, 0.0), 0.5)


def _mix(b, states):
    """Cells whose vy >= 0 half comes from one Maxwellian and the rest from another."""
    out = []
    for lo, hi in states:
        A, B = (np.array([maxwellian_box(n, (ux, uy, 0.0), T, x)[0] for x in b]) for n, ux, uy, T in (lo, hi))
        out.append(np.where((b[:, 2] >= 0)[:, None], A, B))
    return np.array(out)


def test_linearized_rate_matches_full_near_equilibrium(linear_op):
    op = linear_op
    U = _mix(op.bounds, [((1.0, 0.18, 0.0, 1.0), (1.0, 0.14, 0.0, 1.0)), ((1.3, 0.05, 0.01, 1.02), (1.32, 0.08, 0.0, 1.0)),
                         ((0.9, 0.2, 0.0, 1.0), (0.9, 0.2, 0.0, 1.0))])
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), op.bounds, 1e-5, 4.0)
    k, ref = op(U, lam, ok), op.full(U, lam, ok)
    assert op.stats['full_cells_last'] == 0
    assert np.abs(k[:2] - ref[:2]).max() < 0.02 * np.abs(ref[:2]).max(axis=(1, 2)).min()
    assert np.abs(k[2]).max() < 1e-7                                   # exactly Maxwellian
    assert np.abs(k.sum(1)).max() < 1e-10


def test_linearized_rate_falls_back_to_full(linear_op):
    op = linear_op
    U = _mix(op.bounds, [((1.0, 0.18, 0.0, 1.0), (1.0, 0.14, 0.0, 1.0)),   # near equilibrium
                         ((1.0, 0.6, 0.0, 1.3), (1.0, -0.4, 0.0, 0.8)),    # large departure
                         ((1.0, 0.9, 0.0, 1.0), (1.0, 0.9, 0.0, 1.0))])    # Maxwellian outside the (u, T) range
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), op.bounds, 1e-5, 4.0)
    k = op(U, lam, ok)
    assert op.stats['full_cells_last'] == 2
    assert np.array_equal(k[1:], op.full(U[1:], lam[1:], ok[1:]))
    M = np.full((1, 16, 5), 1e-3); M[..., 0] = 1e-7                    # a group f fills and M leaves empty
    n, u, T = np.ones(1), np.array([[0.1, 0.0, 0.0]]), np.array([0.5])
    V = M.copy(); V[0, 3, 0] = 1e-4
    assert not op.near_equilibrium(V, M, n, u, T)[0]


def test_polynomial_pair_rates(linear_op):
    """Fitted on random mixtures: accurate on unseen cells, exact at f = M, conservative."""
    from src.collision_table.box_poly import BoxPolyRates
    full = linear_op.full
    op = BoxPolyRates(full, [(0.2, 0.0, 1.0), (0.0, 0.0, 1.0)], degree=2, n_train=400, threads=4)
    U = _mix(op.bounds, [((1.0, 0.5, 0.0, 1.2), (1.0, -0.3, 0.0, 0.9)), ((2.0, 0.0, 0.0, 1.0), (1.5, 0.4, 0.1, 1.0)),
                         ((0.9, 0.2, 0.0, 1.0), (0.9, 0.2, 0.0, 1.0))])
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), op.bounds, 1e-5, 4.0)
    k, ref = op(U, lam, ok), full(U, lam, ok)
    for c in (0, 1):
        assert np.abs(k[c] - ref[c]).max() < 0.1 * np.abs(ref[c]).max()
    assert np.abs(k[2]).max() < 1e-7
    assert np.abs(k.sum(1)).max() < 1e-11


def test_low_rank_pair_rates(linear_op):
    """The low-rank gain: close to the pair-by-pair polynomial, exact at f = M, conservative."""
    from src.collision_table.box_poly import BoxPolyRates
    from src.collision_table.box_poly_lowrank import BoxPolyLowRankRates
    full, states = linear_op.full, [(0.2, 0.0, 1.0), (0.0, 0.0, 1.0)]
    kw = dict(degree=2, n_train=400, threads=4)
    U = _mix(full.bounds, [((1.0, 0.5, 0.0, 1.2), (1.0, -0.3, 0.0, 0.9)), ((2.0, 0.0, 0.0, 1.0), (1.5, 0.4, 0.1, 1.0)),
                           ((0.9, 0.2, 0.0, 1.0), (0.9, 0.2, 0.0, 1.0))])
    lam, ok = fit_cells_analytic(U, np.zeros_like(U), full.bounds, 1e-5, 4.0)
    op = BoxPolyLowRankRates(full, states, rank=200, n_refit=1000, **kw)
    k, ref = op(U, lam, ok), BoxPolyRates(full, states, **kw)(U, lam, ok)
    for c in (0, 1):
        assert np.abs(k[c] - ref[c]).max() < 0.03 * np.abs(ref[c]).max()
    assert np.abs(k[2]).max() < 1e-7
    assert np.abs(k.sum(1)).max() < 1e-11
