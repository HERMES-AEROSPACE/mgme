"""collide()'s group lookup: O(1) cell index vs the linear box scan.

collide() routes each pre- and post-collision velocity to the leaf whose box
contains it. Up to SCAN_MAX_GROUPS leaves it scans the boxes; above that it
uses build_group_index's bucketed rectilinear cell grid. The two must agree
on every point that is not exactly on a shared face, so switching between
them can never change a run's results. These tests pin that down on
partitions of every shape the code produces (uniform octree, mixed-depth,
non-dyadic split_at-style cuts), including the rounding edge cases the
bucket table has to correct for, and check that the two compiled kernels
return bitwise-identical moments under the same seed.
"""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from numba import types

from src.physics import collide as C

KEY_TYPE = types.UniTuple(types.int64, 2)
DOM = 3.0


def scan(bounds, v):
    """The original find_group: first closed box containing v, else 0."""
    for g, b in enumerate(bounds):
        if (b[0] <= v[0] <= b[1] and b[2] <= v[1] <= b[3]
                and b[4] <= v[2] <= b[5]):
            return g
    return 0


def index_lookup(bounds, pts):
    idx = C.build_group_index(bounds)
    return np.array([C.lookup_group(*idx, p[0], p[1], p[2]) for p in pts])


def octree(levels):
    e = np.linspace(-DOM, DOM, 2**levels + 1)
    n = 2**levels
    return np.array([[e[i], e[i + 1], e[j], e[j + 1], e[k], e[k + 1]]
                     for i in range(n) for j in range(n) for k in range(n)])


def random_kd(n_leaves, seed):
    """Random kd partition: repeatedly cut a random leaf at a random position
    along a random axis. Non-dyadic, mixed sizes -- like split_at, generalised."""
    rng = np.random.default_rng(seed)
    leaves = [np.array([-DOM, DOM, -DOM, DOM, -DOM, DOM])]
    while len(leaves) < n_leaves:
        b = leaves.pop(rng.integers(len(leaves)))
        ax = rng.integers(3)
        lo, hi = b[2 * ax], b[2 * ax + 1]
        cut = lo + (hi - lo) * rng.uniform(0.2, 0.8)
        left, right = b.copy(), b.copy()
        left[2 * ax + 1] = cut
        right[2 * ax] = cut
        leaves += [left, right]
    return np.array(leaves)


def mixed_depth():
    """Octree with one octant refined two more levels: uneven edge spacing."""
    base = octree(1)
    fine = octree(2)
    sub = fine[(fine[:, 0] >= 0) & (fine[:, 2] >= 0) & (fine[:, 4] >= 0)]
    finer = []
    for b in sub:
        mx, my, mz = (b[0] + b[1]) / 2, (b[2] + b[3]) / 2, (b[4] + b[5]) / 2
        for xs in ((b[0], mx), (mx, b[1])):
            for ys in ((b[2], my), (my, b[3])):
                for zs in ((b[4], mz), (mz, b[5])):
                    finer.append([*xs, *ys, *zs])
    keep = base[~((base[:, 0] >= 0) & (base[:, 2] >= 0) & (base[:, 4] >= 0))]
    return np.vstack([keep, np.array(finer)])


def vx_slabs(cuts):
    e = np.concatenate([[-DOM], np.sort(cuts), [DOM]])
    return np.array([[e[g], e[g + 1], -DOM, DOM, -DOM, DOM]
                     for g in range(len(e) - 1)])


PARTITIONS = {
    'single': octree(0),
    'octree_L2': octree(2),
    'octree_L3': octree(3),
    'mixed_depth': mixed_depth(),
    'kd_100': random_kd(100, 0),
    'kd_500': random_kd(500, 1),
    'slabs_split_at': vx_slabs([0.0, -1.3, 0.37, 1.9, -0.61, 2.4]),
    # two cuts 1e-9 apart: far narrower than the bucket cap allows, so
    # lookups have to walk across many cells from their bucket's guess
    'slabs_tiny_gap': vx_slabs(np.r_[np.linspace(-2.5, 2.5, 20), 0.1 + 1e-9]),
}


@pytest.mark.parametrize('name', PARTITIONS)
def test_index_matches_scan_interior(name):
    bounds = PARTITIONS[name]
    rng = np.random.default_rng(42)
    pts = np.vstack([rng.uniform(-DOM, DOM, (3000, 3)),
                     np.clip(rng.normal(size=(3000, 3)), -DOM, DOM)])
    got = index_lookup(bounds, pts)
    want = np.array([scan(bounds, p) for p in pts])
    assert np.array_equal(got, want)


@pytest.mark.parametrize('name', PARTITIONS)
def test_index_matches_scan_next_to_edges(name):
    """One ulp either side of every interior edge: where a bucket guess can be
    off by one cell through rounding. Off the face itself, so the scan's
    answer is unambiguous."""
    bounds = PARTITIONS[name]
    rng = np.random.default_rng(7)
    pts = []
    for ax in range(3):
        edges = np.unique(bounds[:, 2 * ax:2 * ax + 2])[1:-1]
        for e in edges:
            for v in (np.nextafter(e, -np.inf), np.nextafter(e, np.inf)):
                p = rng.uniform(-DOM, DOM, 3)
                p[ax] = v
                pts.append(p)
    if not pts:
        pytest.skip('no interior edges')
    pts = np.array(pts)
    got = index_lookup(bounds, pts)
    want = np.array([scan(bounds, p) for p in pts])
    assert np.array_equal(got, want)


@pytest.mark.parametrize('name', PARTITIONS)
def test_outer_faces_and_outside(name):
    """Only one leaf touches an outer face, so both lookups must agree there
    (collide() accepts velocities up to and including the box faces). Points
    outside every box go to leaf 0, as the scan's fallback did."""
    bounds = PARTITIONS[name]
    rng = np.random.default_rng(3)
    pts = rng.uniform(-DOM, DOM, (600, 3))
    for i, p in enumerate(pts):
        p[i % 3] = DOM if (i // 3) % 2 else -DOM
    got = index_lookup(bounds, pts)
    want = np.array([scan(bounds, p) for p in pts])
    assert np.array_equal(got, want)

    outside = np.array([[DOM + 1e-6, 0, 0], [0, -DOM - 1, 0], [0, 0, 50.0]])
    assert np.all(index_lookup(bounds, outside) == 0)


def test_interior_face_goes_to_upper_leaf():
    """The ONE documented difference: on a shared interior face the scan picks
    the lower-index leaf, the index the leaf on the upper side. collide()
    never looks up such a point except with probability zero (sample nodes
    are midpoints, strictly inside their leaf)."""
    bounds = vx_slabs([0.5])
    assert scan(bounds, (0.5, 0.0, 0.0)) == 0
    assert index_lookup(bounds, np.array([[0.5, 0.0, 0.0]]))[0] == 1


def _state(bounds, n_side=40):
    """Midpoint nodes over the root box with Maxwellian weights: no node on a
    leaf face, as with the real per-leaf sample grids."""
    m = -DOM + 2 * DOM * (np.arange(n_side) + 0.5) / n_side
    X, Y, Z = (a.ravel() for a in np.meshgrid(m, m, m, indexing='ij'))
    w = np.exp(-((X - 0.3)**2 + Y**2 + Z**2) / 1.4)
    w /= w.sum()
    return X, Y, Z, w


@pytest.mark.parametrize('name', ['octree_L2', 'mixed_depth', 'kd_100',
                                  'slabs_split_at'])
def test_kernels_bitwise_identical(name):
    """Same seed -> same pairs and angles -> the scan and index kernels must
    return identical moments (and so the dispatcher's threshold is free)."""
    bounds = PARTITIONS[name]
    X, Y, Z, w = _state(bounds)
    args = (X, Y, Z, w, len(w), bounds, len(bounds), 20000,
            -DOM, DOM, -DOM, DOM, -DOM, DOM, KEY_TYPE, 1.0, 1.0, 1.0)
    C.seed_collide(11)
    a = np.array(C._collide_scan(*args))
    C.seed_collide(11)
    b = np.array(C._collide_index(*args))
    assert np.array_equal(a, b)
    # and the collision step itself still conserves
    assert np.all(np.abs(a.sum(axis=1)) < 1e-12 * np.abs(a).max())


def test_dispatcher_threshold():
    """collide() takes the scan at or below SCAN_MAX_GROUPS, the index above;
    both give the same answer, so check routing by result equality."""
    for G in (C.SCAN_MAX_GROUPS, C.SCAN_MAX_GROUPS + 1):
        bounds = random_kd(G, G)
        X, Y, Z, w = _state(bounds, n_side=24)
        args = (X, Y, Z, w, len(w), bounds, G, 5000,
                -DOM, DOM, -DOM, DOM, -DOM, DOM, KEY_TYPE, 1.0, 1.0, 1.0)
        C.seed_collide(5)
        via = np.array(C.collide(*args))
        C.seed_collide(5)
        ref = np.array(C._collide_scan(*args))
        assert np.array_equal(via, ref)


@pytest.mark.parametrize('kernel', ['_collide_scan', '_collide_index'])
def test_gains_stay_inside_their_box(kernel):
    """Narrow, empty end slabs next to a hot gas: they only gain, so the mean
    of the gain must lie inside the slab. Crediting particles that leave the
    velocity box to the end slabs put it outside."""
    bounds = vx_slabs([-DOM + 0.05, 0.0, DOM - 0.05])
    X, Y, Z, w = _state(bounds, n_side=30)
    w = np.where(np.abs(X) < DOM - 0.05, np.exp(-(X**2 + Y**2 + Z**2) / 4.0), 0.0)
    w /= w.sum()
    C.seed_collide(3)
    n, px, _, _, e = np.array(getattr(C, kernel)(
        X, Y, Z, w, len(w), bounds, len(bounds), 200000,
        -DOM, DOM, -DOM, DOM, -DOM, DOM, KEY_TYPE, 1.0, 1.0, 1.0))
    for g in (0, 3):
        assert n[g] > 0
        assert bounds[g, 0] <= px[g] / n[g] <= bounds[g, 1]
        assert e[g] / n[g] <= 3 * DOM**2
    for tot, scale in ((n, n), (px, px), (e, e)):
        assert abs(tot.sum()) < 1e-11 * np.abs(scale).max()


def test_truncated_maxwellian_is_stationary():
    """A Maxwellian cut off at the box is the equilibrium: every group's mean
    rate is zero within its sampling error, in a box only ~2 thermal speeds
    wide, where crediting outside particles to the end groups is far off."""
    bounds = vx_slabs([-2.0, -1.0, 0.0, 1.0, 2.0])
    m = -DOM + 2 * DOM * (np.arange(60) + 0.5) / 60
    X, Y, Z = (a.ravel() for a in np.meshgrid(m, m, m, indexing='ij'))
    w = np.exp(-(X**2 + Y**2 + Z**2) / 4.0)
    w /= w.sum()
    C.seed_collide(8)
    r = np.array([C.collide(X, Y, Z, w, len(w), bounds, len(bounds), 50000,
                            -DOM, DOM, -DOM, DOM, -DOM, DOM, KEY_TYPE,
                            1.0, 1.0, 1.0) for _ in range(40)])[:, [0, 1, 4]]
    z = r.mean(0) / (r.std(0, ddof=1) / np.sqrt(len(r)))
    assert np.abs(z).max() < 5.0
