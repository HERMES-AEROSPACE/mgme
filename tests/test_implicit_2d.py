"""The implicit step for steady 2-D flows (implicit_2d) and its use in the driver."""
import numpy as np
import pytest

from src.collision_table import box_poly_lowrank as LR
from src.collision_table.box_poly import cell_state, maxwellian_moments
from src.drivers import boltzmann_2d as D
from src.implicit_2d import ImplicitStep, StripStep, jacobians, maxwell_gain
from src.physics.maxent_batch import fit_cells_analytic
from src.transport_2d import group_fluxes, upwind_signs

NU = 1.5


class BGK:
    """Stand-in for the cubic rates: relaxation to the cell Maxwellian, conserving by a small shift of its moments."""
    build_time = 0.0

    def __init__(self, bounds):
        self.bounds = bounds

    def __call__(self, U, lam, ok, nu=None):
        if nu is not None:
            nu[:] = NU
        M = maxwellian_moments(*cell_state(U), self.bounds)
        return NU * (M - U + (U.sum(1) - M.sum(1))[:, None] * (M[:, :, :1] / M[:, :, :1].sum(1)[:, None]))


def _cfg(**implicit):
    c = D.plate_config(3.0, 0.3, cells_per_L=10, vx_cuts=(0.0, 2.7), vy_cuts=(-1.0, 0.0, 1.0))
    c['SIMULATION_PARAMS'].update(collisions='cubic', fit_threads=2)
    c['SIMULATION_PARAMS']['implicit'].update(implicit)
    return c


@pytest.fixture
def bgk(monkeypatch):
    monkeypatch.setattr(D, 'cubic_collisions', lambda cfg, bounds: BGK(bounds))


@pytest.fixture
def flow(bgk):
    """A developing plate flow: state, fit, stepper."""
    c = _cfg()
    c['SIMULATION_PARAMS'].update(coll_every=1)
    r = D.run(c, verbose=False, max_steps=40)
    U, b = r['U'], r['bounds']
    Uf = U.reshape(-1, len(b), 5)
    lam, ok = fit_cells_analytic(Uf, np.zeros_like(Uf), b, 1e-5, 4.0)
    px, py = upwind_signs(b)
    s = ImplicitStep(b, r['dx'], r['dy'], px, py, D.wall_specs(c, b, r['xc'])[0], threads=2)
    return U, lam, ok, b, s


def test_jacobian_is_the_derivative_of_the_group_flux(flow):
    U, lam, ok, b, _ = flow
    V = U.reshape(-1, len(b), 5)
    d = 1e-5 * V[:, :, :1] * np.random.default_rng(0).standard_normal(V.shape)
    F = []
    for s in (1.0, -1.0):
        l, o = fit_cells_analytic(V + s * d, lam, b, 1e-5, 4.0)
        F.append(group_fluxes(V + s * d, l, o, b, True))
    big = ok & (V[:, :, 0] > 1e-2)
    for A, p, m in zip(jacobians(V, lam, ok, b), *F):
        fd, an = 0.5 * (p - m)[big], np.einsum('igab,igb->iga', A, d)[big]
        err = np.linalg.norm(fd - an, axis=1) / np.linalg.norm(fd, axis=1)
        assert err.max() < 1e-4


def test_sweep_solves_the_transport_system_and_conserves(flow):
    U, lam, ok, b, s = flow
    R, dt = np.random.default_rng(1).standard_normal(U.shape) * U[..., :1], 50.0
    dU, out, sweeps = s(U, lam, ok, R, dt)
    dx, dy, px, py = s.geom
    fx, fy = (np.einsum('ijgab,ijgb->ijga', A, dU) for A in s.A[:2])
    X = np.pad(fx, ((1, 1), (0, 0), (0, 0), (0, 0)))
    Y = np.pad(fy, ((0, 0), (1, 1), (0, 0), (0, 0)))
    HX = np.where(px[:, None], X[:-1], X[1:])
    HY = np.where(py[:, None], Y[:, :-1], Y[:, 1:])
    HY[:, 0] = s.wall.apply(HY[:, 0])
    res = dU / dt + np.diff(HX, axis=0) / dx + np.diff(HY, axis=1) / dy - R
    assert sweeps == 1 and abs(res).max() < 1e-11 * abs(R).max()
    net = ((dU / dt - R).sum((0, 1, 2)) * dx * dy + out)
    assert abs(net).max() < 1e-10 * abs(R).sum() * dx * dy


def test_predicted_gain_conserves(flow):
    U, _, _, b, _ = flow
    nu = np.random.default_rng(2).uniform(0.5, 4.0, U.shape[:3])
    B = maxwell_gain(U, nu, b).sum(2)[:, :, [0, 1, 2, 4]]
    assert abs(B - np.eye(4)).max() < 1e-11


def test_small_step_is_forward_euler(flow):
    U, lam, ok, b, s = flow
    k = BGK(b)(U.reshape(-1, len(b), 5), lam, ok).reshape(U.shape)
    R = np.random.default_rng(3).standard_normal(U.shape) * U[..., :1]
    s.tol = 1e-8
    dU, _, _ = s(U, lam, ok, R, 1e-7, k, np.full(U.shape[:3], NU))
    assert abs(dU / 1e-7 - R).max() < 1e-4 * abs(R).max()


def test_reaches_the_explicit_steady_state(bgk):
    c = _cfg()
    c['SIMULATION_PARAMS'].update(t_end=25.0, t_avg=None, coll_every=1, cfl=0.5)     # at cfl 1 the limiter chatters
    e = D.run(c, verbose=False)
    c = _cfg(stop=1e-7)
    c['SIMULATION_PARAMS']['integrator'] = 'implicit'
    i = D.run(c, verbose=False)
    assert i['n_steps'] < 60 < e['n_steps'] and i['hist']['change'][-1] < 1e-7
    assert abs(i['hist']['Cd'][-1] / e['hist']['Cd'][-1] - 1) < 1e-6
    assert abs(i['U'] - e['U']).max() < 1e-5


def test_unsupported_setups_are_refused(bgk):
    c = D.default_config()
    c['SIMULATION_PARAMS'].update(collisions='off', integrator='implicit')
    with pytest.raises(ValueError, match='kinetic edges'):
        D.run(c, verbose=False)
    c = _cfg()
    c['SIMULATION_PARAMS'].update(collisions='mc', integrator='implicit')
    with pytest.raises(ValueError, match="'off' or 'cubic'"):
        D.run(c, verbose=False)


def test_low_rank_model_reports_its_loss_rate():
    """nu n is the loss of the group in f, or of its Maxwellian where larger; the rates do not change."""
    G, bounds = 2, np.array([[-6.0, 0.0, -6.0, 6.0, -6.0, 6.0], [0.0, 6.0, -6.0, 6.0, -6.0, 6.0]])
    m = object.__new__(LR.BoxPolyLowRankRates)                       # constant loss rate 0.7 n per group, no gain
    m.bounds, m.rho_floor, m.relax_share = bounds, 1e-9, (1e-6, 1e-5)
    m.rank = 1
    m.gmid, m.ghalf, m.gpar, m.gvar = np.zeros((G, 3)), np.ones((G, 3)), np.array([0]), np.array([0])
    m.A = m.B = np.zeros((G, 1))
    m.Vt = np.zeros((1, 4 * G))
    m.Q, m.K, m.first = np.ones((G, G)), np.zeros((G, 4, 1)), np.arange(G + 1)
    m.K[:, 0] = 0.7
    m.glo, m.ghi, m.gvmin = np.full((G, 3), -9.0), np.full((G, 3), 99.0), np.full(G, 1e-3)
    U = maxwellian_moments(np.array([2.0]), np.zeros((1, 3)), np.array([1.0]), bounds)
    lam, ok = np.tile([0.0, 0.0, 0.0, 0.0, -1.0], (1, G, 1)), np.ones((1, G), bool)
    nu = np.zeros((1, G))
    r = m._block(U, lam, ok, nu)
    np.testing.assert_array_equal(r, m._block(U, lam, ok))
    np.testing.assert_allclose(nu, 0.7 * U[:, :, 0].sum(1)[:, None] * np.ones((1, G)), rtol=1e-12)


@pytest.fixture
def shock(bgk):
    """A developing 45 degree shock on one shifted row: config, state, fit, stepper."""
    c = D.shock_config(3.0, [-2.0, 0.0, 2.5], [-2.0, 0.0, 2.5], angle=45.0, vel=((-6.5, 7.0), (-6.5, 7.0), (-6.5, 6.5)))
    c['SIMULATION_PARAMS'].update(collisions='cubic', fit_threads=2)
    r = D.run(c, verbose=False, max_steps=40)
    U, b = r['U'], r['bounds']
    Uf = U.reshape(-1, len(b), 5)
    lam, ok = fit_cells_analytic(Uf, np.zeros_like(Uf), b, 1e-5, 4.0)
    return c, U, lam, ok, b, StripStep(b, r['dx'], r['dy'], *upwind_signs(b), c['BC']['y_shift'], threads=2)


@pytest.mark.parametrize('shift', [1, 0, -1])
def test_strip_solves_the_shifted_system_and_conserves(shock, shift):
    _, U, lam, ok, b, s = shock
    s.shift = shift
    R, dt = np.random.default_rng(1).standard_normal(U.shape) * U[..., :1], 50.0
    dU, out, _ = s(U, lam, ok, R, dt)
    dx, dy, px, py = s.geom
    fx, fy = (np.einsum('igab,igb->iga', A, dU[:, 0]) for A in s.jac)
    X, i = np.pad(fx, ((1, 1), (0, 0), (0, 0))), np.arange(len(fy))
    HX = np.where(px[:, None], X[:-1], X[1:])
    below, above = fy[np.clip(i - shift, 0, i[-1])], fy[np.clip(i + shift, 0, i[-1])]        # as transport_2d.shifted_rows
    div = np.diff(HX, axis=0) / dx + np.where(py[:, None], fy - below, above - fy) / dy
    assert abs(dU[:, 0] / dt + div - R[:, 0]).max() < 1e-10 * abs(R).max()
    assert abs((dU / dt - R).sum((0, 1, 2)) * dx * dy + out).max() < 1e-9 * abs(R).sum() * dx * dy


def test_implicit_shock_keeps_its_shape_in_the_explicit_scheme(shock, tmp_path):
    """The profile found by the implicit steps only slides when stepped on explicitly."""
    c = shock[0]
    c['SIMULATION_PARAMS'].update(integrator='implicit')
    i = D.run(c, verbose=False)
    assert i['n_steps'] < 60 and i['hist']['change'][-1] < 2e-4 and i['hist']['n_fail'][-1] == 0
    np.save(tmp_path / 'U.npy', i['U'])
    c['SIMULATION_PARAMS'].update(integrator='euler', t_end=2.0, restart=str(tmp_path / 'U.npy'))
    e = D.run(c, verbose=False)
    moved, left = shock[-1].drift(i['U'], e['U'] - i['U'])
    assert abs(moved) < 0.02 and abs(left).sum() < 2e-4 * i['U'][..., 0].sum()


def test_drift_is_the_shift_of_the_profile(shock):
    s, x = shock[-1], np.arange(200) * shock[-1].geom[0]
    U = np.zeros((200, 1, 2, 5))
    f = lambda a: np.stack([2 + np.tanh((x - 20 - a) / 3), 1 - 0.5 * np.tanh((x - 20 - a) / 3)], axis=1)
    U[:, 0, :, 0], dU = f(0.0), np.zeros_like(U)
    dU[:, 0, :, 0] = f(0.01) - f(0.0)
    moved, left = s.drift(U, dU)
    assert abs(moved / 0.01 - 1) < 0.01 and abs(left).max() < 0.02 * abs(dU).max()
