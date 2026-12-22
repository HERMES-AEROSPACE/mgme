"""2-D MGME driver: periodic box, or open (kinetic) boundaries in x.

    python -m src.drivers.boltzmann_2d                                # 4-group equilibrium, MC collide
    python -m src.drivers.boltzmann_2d --ic wave --collisions off --t-end 4
    python -m src.drivers.boltzmann_2d --shock 3 --cells 151,1 --collisions slab --t-end 50
    python -m src.drivers.boltzmann_2d --plate 0.2 --kn 0.1 --outdir simulation_data_2d/plate

Physical space is (x, y), with Nx x Ny cells. Velocity space is a fixed
partition of vx x vy cuts (every group spans the whole vz range); a cut at
vx = 0 is required, since the upwind flux needs each group sign-definite in
x, and a cut at vy = 0 too unless Ny = 1 (a single row has no y-transport).
The default [0] x [0] is four quadrant groups.

Boundaries (BC): each axis is 'periodic' or 'kinetic'; y may also be
'shifted' (U(x, y + Ly) = U(x + m dx, y), m = BC['y_shift']), which holds an
oblique plane wave or shock with tan(phi) = m dx / Ly on a strip of any Ny. Kinetic is the 1-D
shock's group-upwinding BC applied through the flux ghosts
(transport_2d.fill_ghosts): a group entering through an edge takes the flux
of that edge's reservoir Maxwellian, a group leaving takes zero gradient.
Reservoirs are (n, (ux, uy, uz), T) per edge. BC['y'] may also be a pair of
per-edge kinds, each 'kinetic' or 'wall': a wall (wall_2d.WallY, parameters in
WALLS) is diffuse with accommodation alpha over x_range and specular (a
symmetry plane) elsewhere, and needs vy cuts symmetric about 0.

The flat plate (--plate MACH --kn KN, plate_config): a plate of zero thickness
and length L at zero incidence, upper half only. The bottom edge is the
symmetry line, diffuse on 0 < x < L; the other three edges are kinetic with
the freestream reservoir, which suits subsonic flow (each edge takes from
outside only the groups that enter through it).

The extruded 1-D shock (--shock MACH, shock_config): the production 1-D
setup of config_1d (states, units, cosine-ramp IC, partition, dt) on Nx =
num_xj - 2 cells, which are the 1-D driver's interior cells (its two end
cells are BC cells, here replaced by ghosts), kinetic BC in x, periodic in y.
With Ny = 1, no vy cuts and collisions='slab' (the slab gain network, the
deterministic collision operator of collision_table/slab_shock) it must
reproduce slab_shock --fast --flux upwind step for step. With angle != 0 the
same shock is tilted, normal (cos phi, sin phi), on a shifted-periodic strip:
the first genuinely 2-D test (needs a vy = 0 cut and MC collisions).

Each step:
  1. maxent fit of every (cell, group) (fit_cells_analytic),
  2. collide() per cell (MC), unless collisions='off',
  3. analytic group fluxes in x and y (transport_2d.group_fluxes),
  4. periodic ghosts, per-group upwind divergence with minmod reconstruction,
  5. forward Euler.

Units are the shock driver's: velocity in c_ref, length in lambda_ref,
time in lambda_ref / c_ref, T = 1 at T_ref, n = 1 at n_ref.

ICs:
  shock        the 1-D shock profile along x (shock_config), uniform in y.
  equilibrium  uniform rest Maxwellian (n0, T0). Exact steady state: any
               change is MC noise, fit error or a transport bug.
  drift        uniform Maxwellian drifting at (ux, uy). Also exactly steady.
  wave         n = n0 (1 + amp cos(kx x + ky y)), T = T0, at rest (cell
               averages): a density wave to exercise the transport in both
               directions. Collisionless, it has an exact solution
               (scripts/free_stream_2d.py).
"""
import argparse
import copy
import json
import math
import os
import time

import numpy as np
from joblib import Parallel, delayed, parallel_backend
from numba import types
from scipy import special

from ..physics.collide import collide
from ..physics.maxent_batch import fit_cells_analytic
from ..shock_helper import generate_regular_samples
from ..transport_2d import divergence, fill_ghosts, group_fluxes, maxwellian_lam, upwind_signs
from ..wall_2d import WallY
from ..wall_bc import maxwellian_box

KEY_TYPE = types.UniTuple(types.int64, 2)

CONFIG = {
    'GAS': {'n0': 1.0, 'T0': 1.0, 'omega': 1.0, 'alpha': 1.0},
    'PHYS_SPACE': {'Lx': 10.0, 'Ly': 10.0, 'Nx': 8, 'Ny': 8, 'x0': 0.0, 'y0': 0.0},   # lengths in lambda_ref; x0/y0 = low edges
    'VELOCITY_SPACE': {'cx_range': (-5.0, 5.0), 'cy_range': (-5.0, 5.0), 'cz_range': (-5.0, 5.0)},
    'PARTITION': {'vx_cuts': [0.0], 'vy_cuts': [0.0]},
    'BC': {'x': 'periodic', 'y': 'periodic', 'y_shift': 0},   # 'periodic' / 'kinetic'; y also 'shifted' (by y_shift cells in x)
    'RESERVOIRS': {},                             # kinetic edges: {'x-': (n, (ux, uy, uz), T), 'x+': ...}
    'WALLS': {},                                  # wall edges: {'y-': {'T_w', 'u_w', 'alpha', 'x_range', 'order'}}
    'SIMULATION_PARAMS': {
        'collisions': 'mc',      # 'mc', 'slab' (slab gain network; groups must span all of vy),
                                 # 'box' (box-pair gain network; vx-vy box groups) or 'off'
        'n_coll': 10000,
        'n_fine': 30,
        'n_sigma': 4.0,
        'cfl': 0.5,              # dt = cfl * min(1/nu, 1/(vx_max/dx + vy_max/dy))
        'dt': None,              # fixed dt instead of the cfl rule (shock_config sets the 1-D driver's)
        't_end': 1.0,
        'theta': 1.0,            # minmod limiter
        'integrator': 'euler',   # 'euler' (forward Euler, as the 1-D drivers) or 'ssprk2'
        'rho_floor': 1e-5,
        'ic': 'equilibrium',     # 'equilibrium', 'drift', 'wave', 'shock'
        'ic_shock': None,        # ic='shock': dict(n1, u1, T1, n2, u2, T2, ramp=(xa, xb)), set by shock_config
        'zero_py_rates': False,  # zero the py collision rates (planar in x: by symmetry they are pure noise)
        'slab': {'model': 's192', 'dtype': 'float64', 'series': False, 'tail_cut': 0.0, 'loss_n': 8},
        'box': {'model': 'box_lr_r8_long', 'threads': 32,
                'linear': None,   # box_delta_* only: dict of BoxLinearRates options ({} = defaults) to use the
                                  # linearized rate in near-equilibrium cells; optional 'ref': (ux, uy, T)
                'poly': None},    # box_delta_* only: dict of BoxPolyRates options ({} = defaults): per-pair polynomial
                                  # rates fitted to the operator at startup; optional 'states': [(ux, uy, T), ...],
                                  # 'rank': R for the low-rank gain (box_poly_lowrank)
        'ic_u': (0.3, -0.2),     # drift velocity for ic='drift'
        'ic_amp': 0.1,           # wave amplitude for ic='wave'
        'ic_k': (1, 1),          # wave numbers (in periods per box) for ic='wave'
        'output_every': 10,
        'coll_every': 1,         # recompute the collision rates every this many steps and hold them in between
                                 # (euler only). The steady state is unchanged; needs coll_every dt nu << 1
        't_avg': None,           # accumulate time averages of U and of the wall fluxes from this time on
        'n_jobs': 32,
        'seed': None,            # seeds numba's RNG in every worker (reproducible MC)
    },
}


def default_config():
    return copy.deepcopy(CONFIG)


def partition_bounds(vx_cuts, vy_cuts, vel):
    """(G, 6) boxes of the vx x vy cut grid, full vz range. g = ix * Ny_g + iy."""
    if 0.0 not in vx_cuts:
        raise ValueError('vx_cuts must include 0 (upwinding needs sign-definite groups)')
    ex = [vel['cx_range'][0], *sorted(vx_cuts), vel['cx_range'][1]]
    ey = [vel['cy_range'][0], *sorted(vy_cuts), vel['cy_range'][1]]
    b = []
    for i in range(len(ex) - 1):
        for j in range(len(ey) - 1):
            b.append([ex[i], ex[i + 1], ey[j], ey[j + 1], *vel['cz_range']])
    return np.array(b, dtype=float)


def shock_config(mach=None, vx_cuts=None, vy_cuts=(), Ny=1, dy=None, angle=0.0, y_shift=None,
                 vel=None, dt=None):
    """2-D config of the 1-D production shock, from config_1d as it stands
    (patch config_1d first, as run_study / run_mach_sweep do).

    Same nondimensionalization as boltzmann_shock / slab_shock.shock_setup
    (n in n1, T in 273 K, velocity in c_ref = sqrt(2 k 273 / m), length in
    lambda_ref), same cosine-ramp IC over s in [-10, 10], s the coordinate
    along the shock normal. vx_cuts: interior vx cuts (default the
    slab_shock 7-group partition); vy_cuts: () for groups spanning all vy.

    angle = 0: the extruded shock. The 1-D grid xj has BC cells at both
    ends; the 2-D interior is xj[1:-1], so Nx = num_xj - 2, and dt is the 1-D
    driver's: Ny = 1 reproduces it exactly.

    angle = phi (degrees): normal (cos phi, sin phi), upstream on the left,
    shifted-periodic in y by y_shift = m cells with tan(phi) = m dx / (Ny dy)
    (default m = that, which must come out an integer). Nx covers the 1-D
    normal extent, num_xj - 2 cells of dx along s, plus the m-cell tilt.
    dt: default the 1-D rule, with the convective limit 1 / (vx_max/dx +
    vy_max/dy) when there is y-transport. vel: (cx, cy, cz) ranges
    (default config_1d's).
    """
    from ..config_1d import (CONSTANTS, FREESTREAM_PARAMS, PHYS_SPACE as P1D,
                             SIMULATION_PARAMS as S1D, THRESHOLDS, VELOCITY_SPACE as V1D)
    gamma, R, m_, k = CONSTANTS['gamma'], CONSTANTS['R'], CONSTANTS['m'], CONSTANTS['k']
    T1, P1 = FREESTREAM_PARAMS['T1'], FREESTREAM_PARAMS['P1']
    Ma = float(FREESTREAM_PARAMS['Ma1'] if mach is None else mach)
    omega = float(FREESTREAM_PARAMS['omega'])
    u1 = Ma * math.sqrt(gamma * R * T1)
    T2 = T1 * (((gamma - 1) * Ma ** 2 + 2) * (2 * gamma * Ma ** 2 - (gamma - 1))) / ((gamma + 1) ** 2 * Ma ** 2)
    P2 = P1 * (2 * gamma * Ma ** 2 - (gamma - 1)) / (gamma + 1)
    r21 = (P2 / T2) / (P1 / T1)                       # n2 / n1
    T_ref = 273.0
    c_ref = math.sqrt(2 * k * T_ref / m_)
    phi = math.radians(float(angle))
    cphi, sphi = math.cos(phi), math.sin(phi)

    xj = np.linspace(*P1D['xj_range'], P1D['num_xj'])
    dx = float(xj[1] - xj[0])
    dy = dx if dy is None else float(dy)
    Ny = int(Ny)
    Ly = Ny * dy
    if y_shift is None:
        mf = math.tan(phi) * Ly / dx
        y_shift = int(round(mf))
        if abs(mf - y_shift) > 1e-9:
            raise ValueError(f'tan(angle) Ny dy / dx = {mf:.6g} is not an integer: pick Ny, dy or y_shift')
    y_shift = int(y_shift)
    phi = math.atan2(y_shift * dx, Ly) if y_shift else phi
    cphi, sphi = math.cos(phi), math.sin(phi)
    Nx = (xj.size - 2) if y_shift == 0 else int(round((xj.size - 2) / cphi)) + abs(y_shift)
    st = dict(n1=1.0, u1=u1 / c_ref, T1=T1 / T_ref, n2=r21, u2=u1 / r21 / c_ref, T2=T2 / T_ref,
              ramp=(-10.0, 10.0), angle=math.degrees(phi), yc=0.5 * Ly)

    vel = (tuple(V1D['cx_range']), tuple(V1D['cy_range']), tuple(V1D['cz_range'])) if vel is None else vel
    y_transport = Ny > 1 or y_shift != 0
    if dt is None:
        v_x = max(abs(vel[0][0]), abs(vel[0][1]))
        v_y = max(abs(vel[1][0]), abs(vel[1][1]))
        conv = 1 / (v_x / dx + v_y / dy) if y_transport else dx / v_x
        tc = 1 / (2 * st['n2'] * math.sqrt(2 / math.pi) * st['T2'] ** (1 - omega))   # d = d_ref, T_d = 1
        dt = float(np.round(S1D['cfl'] * min(tc, conv), 3 if not y_transport else 4))

    cfg = default_config()
    cfg['GAS'].update(n0=1.0, T0=st['T1'], omega=omega, alpha=1.0)
    cfg['PHYS_SPACE'].update(Nx=Nx, Ny=Ny, Lx=Nx * dx, Ly=Ly, x0=-0.5 * Nx * dx, y0=0.0)
    cfg['VELOCITY_SPACE'].update(cx_range=tuple(vel[0]), cy_range=tuple(vel[1]), cz_range=tuple(vel[2]))
    cuts = [-2.375, 0.0, 0.75, 2.3125, 3.875, 5.4375] if vx_cuts is None else list(vx_cuts)
    cfg['PARTITION'].update(vx_cuts=cuts, vy_cuts=list(vy_cuts))
    cfg['BC'].update(x='kinetic', y='shifted' if y_shift else 'periodic', y_shift=y_shift)
    cfg['RESERVOIRS'] = {'x-': (st['n1'], (st['u1'] * cphi, st['u1'] * sphi, 0.0), st['T1']),
                         'x+': (st['n2'], (st['u2'] * cphi, st['u2'] * sphi, 0.0), st['T2'])}
    cfg['SIMULATION_PARAMS'].update(ic='shock', ic_shock=st, dt=dt, theta=float(S1D['theta']),
                                    n_sigma=float(S1D['n_sigma']), n_fine=int(S1D['n_fine']),
                                    n_coll=int(S1D['n_coll']), rho_floor=float(THRESHOLDS['cell_rho_floor']),
                                    zero_py_rates=len(vy_cuts) == 0 and y_shift == 0, mach=Ma)
    return cfg


def plate_config(mach=0.2, kn=0.1, T_w=1.0, cells_per_L=20, upstream=1.5, downstream=1.5, height=2.0,
                 vx_cuts=(-1.0, 0.0, 1.0), vy_cuts=(-1.0, 0.0, 1.0), vmax=4.5, omega=0.7, alpha=1.0, t_end=None):
    """Subsonic flow over a flat plate at zero incidence, upper half domain.

    Freestream n = 1, T = 1, u = mach * a with a = sqrt(5/6) (this code's
    units); plate length L = lambda / kn with lambda = 1/sqrt(2) the
    freestream VHS mean free path in lambda_ref. The plate is 0 < x < L on
    y = 0; upstream, downstream and height are the margins in units of L.
    downstream=0 runs the plate into the outlet. Square cells, L /
    cells_per_L. t_end default: 3 flow-through times of the plate plus the
    viscous time over its length, L^2 / nu_visc.
    """
    L = 1.0 / (math.sqrt(2.0) * kn)
    u = mach * math.sqrt(5.0 / 6.0)
    h = L / int(cells_per_L)
    n_up, n_dn, Ny = (int(round(m * cells_per_L)) for m in (upstream, downstream, height))
    Nx = n_up + int(cells_per_L) + n_dn
    cfg = default_config()
    cfg['GAS'].update(n0=1.0, T0=1.0, omega=float(omega), alpha=1.0)
    cfg['PHYS_SPACE'].update(Nx=Nx, Ny=Ny, Lx=Nx * h, Ly=Ny * h, x0=-n_up * h, y0=0.0)
    cfg['VELOCITY_SPACE'].update({k: (-float(vmax), float(vmax)) for k in ('cx_range', 'cy_range', 'cz_range')})
    cfg['PARTITION'].update(vx_cuts=list(vx_cuts), vy_cuts=list(vy_cuts))
    cfg['BC'].update(x='kinetic', y=['wall', 'kinetic'], y_shift=0)
    free = (1.0, (u, 0.0, 0.0), 1.0)
    cfg['RESERVOIRS'] = {'x-': free, 'x+': free, 'y+': free}
    cfg['WALLS'] = {'y-': dict(T_w=float(T_w), u_w=0.0, alpha=float(alpha), x_range=(0.0, L))}
    if t_end is None:
        visc = 0.5 * (2.0 / math.sqrt(math.pi)) / math.sqrt(2.0)          # ~ c_bar lambda / 2
        t_end = 3.0 * L / u + L * L / visc
    cfg['SIMULATION_PARAMS'].update(ic='drift', ic_u=(u, 0.0), t_end=float(t_end), t_avg=0.6 * float(t_end),
                                    output_every=100)
    cfg['PLATE'] = dict(mach=float(mach), kn=float(kn), L=L, u=u, T_w=float(T_w))
    return cfg


def plate_surface(cfg, H, xc):
    """Surface quantities on the plate from the wall-face y-flux H (Nx, G, 5):
    x/L, shear tau (x-momentum given to the plate), pressure p, heat flux q
    into the plate, Cf = tau / (n u^2 / 2), and the one-sided drag coefficient
    Cd = mean Cf. Fluxes are in the solver's units, where the momentum flux
    is n u^2 (so the density-weighted dynamic pressure is n u^2 / 2) and e is
    |v|^2: q is twice the mass-specific energy flux."""
    pl = cfg['PLATE']
    on = (xc > 0.0) & (xc < pl['L'])
    tot = H.sum(axis=1)[on]
    qd = 0.5 * pl['u'] ** 2
    tau = -tot[:, 1]
    return dict(x=xc[on] / pl['L'], tau=tau, p=tot[:, 2], q=-tot[:, 4], Cf=tau / qd, Cd=float(tau.mean() / qd))


def plate_free_molecular(cfg):
    """Exact collisionless plate values: every arriving molecule comes from
    the freestream, so tau = n u sqrt(T/pi)/2 and Cd = 2 tau / (n u^2)."""
    u = cfg['PLATE']['u']
    tau = 0.5 * u / math.sqrt(math.pi)
    return dict(tau=tau, Cd=tau / (0.5 * u * u))


def shock_normal_coord(st, x, y):
    """s = distance along the shock normal (0 at the ramp centre line)."""
    phi = math.radians(st.get('angle', 0.0))
    return x * math.cos(phi) + (y - st.get('yc', 0.0)) * math.sin(phi)


def shock_profile(st, s):
    """n, |u|, T of the cosine-ramp shock IC at normal coordinate s."""
    xa, xb = st['ramp']
    cf = 0.5 * (1 - np.cos(np.pi * np.clip((s - xa) / (xb - xa), 0, 1)))
    return (st['n1'] + cf * (st['n2'] - st['n1']), st['u1'] + cf * (st['u2'] - st['u1']),
            st['T1'] + cf * (st['T2'] - st['T1']))


def initial_state(cfg, bounds, xc, yc):
    """(Nx, Ny, G, 5) analytic box moments of the IC Maxwellian per cell."""
    gas, sp = cfg['GAS'], cfg['SIMULATION_PARAMS']
    n0, T0 = gas['n0'], gas['T0']
    G = bounds.shape[0]
    if sp['ic'] == 'shock':
        st = sp['ic_shock']
        phi = math.radians(st.get('angle', 0.0))
        X, Y = np.meshgrid(xc, yc, indexing='ij')
        n, u, T = shock_profile(st, shock_normal_coord(st, X, Y))
        out = np.empty(X.shape + (G, 5))
        for idx in np.ndindex(X.shape):
            uu = (u[idx] * math.cos(phi), u[idx] * math.sin(phi), 0.0)
            out[idx] = [maxwellian_box(n[idx], uu, T[idx], bounds[g])[0] for g in range(G)]
        return out
    Lx, Ly = cfg['PHYS_SPACE']['Lx'], cfg['PHYS_SPACE']['Ly']
    X, Y = np.meshgrid(xc, yc, indexing='ij')
    u = (0.0, 0.0, 0.0)
    n = np.full(X.shape, n0)
    if sp['ic'] == 'drift':
        u = (float(sp['ic_u'][0]), float(sp['ic_u'][1]), 0.0)
    elif sp['ic'] == 'wave':
        # exact cell averages (a finite-volume IC): averaging cos over a
        # dx x dy cell multiplies it by sinc(kx dx/2) sinc(ky dy/2)
        kx, ky = 2 * np.pi * sp['ic_k'][0] / Lx, 2 * np.pi * sp['ic_k'][1] / Ly
        dx, dy = Lx / len(xc), Ly / len(yc)
        avg = np.sinc(kx * dx / (2 * np.pi)) * np.sinc(ky * dy / (2 * np.pi))    # np.sinc(z) = sin(pi z)/(pi z)
        n = n0 * (1.0 + sp['ic_amp'] * avg * np.cos(kx * X + ky * Y))
    elif sp['ic'] != 'equilibrium':
        raise ValueError(f"ic must be 'equilibrium', 'drift', 'wave' or 'shock', not {sp['ic']!r}")
    unit = np.array([maxwellian_box(1.0, u, T0, bounds[g])[0] for g in range(G)])   # per unit density
    return n[:, :, None, None] * unit[None, None]


def _cell_collide(c, U_c, lam_c, ok_c, bounds, n_coll, dom, sigma_hat, omega, alpha, n_sigma, n_fine, seed):
    G = bounds.shape[0]
    if seed is not None:
        from ..physics.collide import seed_collide
        seed_collide(int(seed) + c)
    w, nvs, _, xs, ys, zs, _ = generate_regular_samples(U_c, G, bounds, lam_c, ok_c, n_sigma, n_fine)
    coll = collide(xs, ys, zs, w, nvs, bounds, G, n_coll, *dom, KEY_TYPE, sigma_hat, omega, alpha)
    return c, np.array(coll).T


def collision_rates(U, lam, ok, bounds, cfg, step):
    """(Nc, G, 5) MC collision rates for flat cell arrays."""
    sp, gas, vel = cfg['SIMULATION_PARAMS'], cfg['GAS'], cfg['VELOCITY_SPACE']
    omega, alpha = float(gas['omega']), float(gas['alpha'])
    sigma_hat = 0.5 ** (0.5 - omega) / special.gamma(2.5 - omega)
    dom = (*vel['cx_range'], *vel['cy_range'], *vel['cz_range'])
    seed = None if sp['seed'] is None else int(sp['seed']) + 1_000_003 * step
    args = (bounds, sp['n_coll'], dom, sigma_hat, omega, alpha, sp['n_sigma'], sp['n_fine'], seed)
    Nc = U.shape[0]
    n_jobs = int(os.environ.get('MGME_NJOBS', sp['n_jobs']))
    if n_jobs == 1:
        res = [_cell_collide(c, U[c], lam[c], ok[c], *args) for c in range(Nc)]
    else:
        with parallel_backend('loky', inner_max_num_threads=1):
            res = Parallel(n_jobs=n_jobs)(
                delayed(_cell_collide)(c, U[c], lam[c], ok[c], *args) for c in range(Nc))
    k = np.zeros_like(U)
    for c, r in res:
        k[c] = r
    k[:, :, 3] = 0.0          # planar 2-D: vz is symmetric, pz rates are pure MC noise
    return k


def wall_specs(cfg, bounds, xc):
    """(low, high) y-edge walls (WallY or None) from BC['y'] and WALLS."""
    kind = cfg['BC']['y']
    if isinstance(kind, str):
        return None, None
    out = []
    for side, k in zip('-+', kind):
        if k != 'wall':
            out.append(None)
            continue
        w = cfg['WALLS']['y' + side]
        lo, hi = w.get('x_range') or (-math.inf, math.inf)
        alpha = np.where((xc > lo) & (xc < hi), float(w.get('alpha', 1.0)), 0.0)
        out.append(WallY(bounds, side, alpha, T_w=w.get('T_w', 1.0), u_w=w.get('u_w', 0.0), order=w.get('order', 2)))
    return tuple(out)


def boundary_fluxes(cfg, bounds, walls=(None, None)):
    """Ghost specs per axis for fill_ghosts: 'periodic' or a (low, high)
    pair of ('kinetic', reservoir flux along that axis) or ('wall', WallY)."""
    out = {}
    for ax in ('x', 'y'):
        kind = cfg['BC'][ax]
        if kind == 'periodic':
            out[ax] = 'periodic'
            continue
        if kind == 'shifted' and ax == 'y':
            out[ax] = ('shifted', int(cfg['BC'].get('y_shift', 0)))
            continue
        kinds = (kind, kind) if isinstance(kind, str) else tuple(kind)
        if len(kinds) != 2 or any(k != 'kinetic' and not (k == 'wall' and ax == 'y') for k in kinds):
            raise ValueError(f"BC {ax} must be 'periodic', 'kinetic' or (y only) a pair of 'kinetic'/'wall', not {kind!r}")
        specs = []
        for side, k, wall in zip('-+', kinds, walls):
            if k == 'wall':
                specs.append(('wall', wall))
                continue
            n, u, T = cfg['RESERVOIRS'][ax + side]
            Ur = np.array([maxwellian_box(n, u, T, b)[0] for b in bounds])
            lam = np.broadcast_to(maxwellian_lam(u, T), Ur.shape).copy()
            Fx, Fy = group_fluxes(Ur[None], lam[None], np.ones((1, len(bounds)), np.bool_), bounds, True)
            specs.append(('kinetic', (Fx if ax == 'x' else Fy)[0]))
        out[ax] = tuple(specs)
    return out


def run(cfg=None, outdir=None, verbose=True, max_steps=0):
    """Run to t_end. Returns final U, history of conserved totals and the
    maximum per-(cell, group) deviation from the IC (the equilibrium test's
    measure)."""
    cfg = default_config() if cfg is None else cfg
    sp, gas, phys, vel = cfg['SIMULATION_PARAMS'], cfg['GAS'], cfg['PHYS_SPACE'], cfg['VELOCITY_SPACE']
    say = print if verbose else (lambda *a, **k: None)

    bounds = partition_bounds(cfg['PARTITION']['vx_cuts'], cfg['PARTITION']['vy_cuts'], vel)
    G = bounds.shape[0]
    Nx, Ny = int(phys['Nx']), int(phys['Ny'])
    shifted = cfg['BC']['y'] == 'shifted' and int(cfg['BC'].get('y_shift', 0)) != 0
    y_transport = Ny > 1 or shifted            # one plain periodic row: the y-divergence is identically 0
    pos_x, pos_y = upwind_signs(bounds, y=y_transport)
    dx, dy = phys['Lx'] / Nx, phys['Ly'] / Ny
    xc = phys.get('x0', 0.0) + (np.arange(Nx) + 0.5) * dx
    yc = phys.get('y0', 0.0) + (np.arange(Ny) + 0.5) * dy
    if not y_transport and cfg['BC']['y'] not in ('periodic', 'shifted'):
        raise ValueError('a single row (Ny = 1) needs a periodic or shifted y BC')
    walls = wall_specs(cfg, bounds, xc)
    if any(w is not None for w in walls) and Ny < 2:
        raise ValueError('a wall needs at least two rows of cells')
    bc = boundary_fluxes(cfg, bounds, walls)

    omega, n0, T0 = float(gas['omega']), float(gas['n0']), float(gas['T0'])
    vx_max = float(np.max(np.abs(bounds[:, 0:2])))
    vy_max = float(np.max(np.abs(bounds[:, 2:4])))
    dt_conv = 1.0 / (vx_max / dx + vy_max / dy)
    n_max = n0 * (1.0 + (sp['ic_amp'] if sp['ic'] == 'wave' else 0.0))
    nu_max = 2.0 * n_max * math.sqrt(2.0 / math.pi) * T0 ** (1.0 - omega)
    collisions = sp['collisions']
    if collisions not in ('mc', 'slab', 'box', 'off'):
        raise ValueError(f"collisions must be 'mc', 'slab', 'box' or 'off', not {collisions!r}")
    dt = sp['cfl'] * (dt_conv if collisions == 'off' else min(dt_conv, 1.0 / nu_max))
    if sp.get('dt'):
        dt = float(sp['dt'])
    slab = None
    if collisions == 'slab':
        slab = slab_collisions(cfg, bounds)
    elif collisions == 'box':
        slab = box_collisions(cfg, bounds)
        if hasattr(slab, 'degree'):
            say(f'polynomial pair rates (degree {slab.degree}) built in {slab.build_time:.0f} s'
                + (f'; {slab.summary}' if hasattr(slab, 'summary') else ''))
        elif hasattr(slab, 'build_time'):
            say(f'linearized box rate built in {slab.build_time:.0f} s about u ({slab.u0[0]:.3g}, {slab.u0[1]:.3g}), T {2*slab.T0:.3g}')
    n_steps = int(math.ceil(float(sp['t_end']) / dt))
    if max_steps:
        n_steps = min(n_steps, max_steps)

    say(f'{Nx}x{Ny} cells, dx {dx:.4g} dy {dy:.4g}; {G} groups; collisions {collisions}, '
        f"n_coll {sp['n_coll']}; ic {sp['ic']}")
    say(f'dt {dt:.4g} (convective {dt_conv:.4g}, 1/nu {1/nu_max:.4g}), {n_steps} steps to t {n_steps*dt:.4g}')

    U = initial_state(cfg, bounds, xc, yc)
    if sp.get('restart'):                       # start from a saved state (e.g. another run's U<step>.npy)
        U = np.load(sp['restart'])
        if U.shape != (Nx, Ny, G, 5):
            raise ValueError(f'restart state has shape {U.shape}, expected {(Nx, Ny, G, 5)}')
    U0 = U.copy()
    cell_area = dx * dy
    tot0 = U.sum(axis=(0, 1, 2)) * cell_area
    outflow = np.zeros(5)          # time-integrated net outflow through the domain edges
    lam_cache = np.zeros((Nx * Ny, G, 5))
    every = int(sp['output_every'])
    if outdir:
        os.makedirs(outdir, exist_ok=True)
        np.save(os.path.join(outdir, 'bounds.npy'), bounds)
        np.save(os.path.join(outdir, 'U0.npy'), U)
        with open(os.path.join(outdir, 'config.json'), 'w') as f:
            json.dump(dict(cfg, dt=dt, dx=dx, dy=dy), f, indent=2, default=float)

    hist = {k: [] for k in ('t', 'mass', 'px', 'py', 'e', 'dev_max', 'n_fail', 'cons')}
    wall_t0 = time.perf_counter()
    integrator = sp.get('integrator', 'euler')
    if integrator not in ('euler', 'ssprk2'):
        raise ValueError(f"integrator must be 'euler' or 'ssprk2', not {integrator!r}")
    coll_every = int(sp.get('coll_every') or 1)
    if coll_every > 1 and integrator != 'euler':
        raise ValueError('coll_every > 1 is for steady runs with the euler integrator')
    if coll_every * dt > 0.5 / nu_max and collisions != 'off':
        raise ValueError(f'coll_every dt = {coll_every*dt:.3g} exceeds half a collision time (1/nu = {1/nu_max:.3g})')

    def rhs(U, step, lam_prev):
        """dU/dt (Nx, Ny, G, 5), plus this stage's fit (warm start, diagnostics)."""
        Uf = U.reshape(Nx * Ny, G, 5)
        lam, ok = fit_cells_analytic(Uf, lam_prev, bounds, sp['rho_floor'], sp['n_sigma'])
        if collisions != 'off' and coll_every > 1 and (step - 1) % coll_every and 'coll' in last_rhs:
            k = last_rhs['coll'].reshape(Uf.shape)
        elif collisions == 'mc':
            k = collision_rates(Uf, lam, ok, bounds, cfg, step)
        elif collisions in ('slab', 'box'):
            k = slab(Uf, lam, ok)
        else:
            k = np.zeros_like(Uf)
        if sp.get('zero_py_rates'):
            k[:, :, 2] = 0.0
        Fx, Fy = group_fluxes(Uf, lam, ok, bounds, True)
        Fx = fill_ghosts(Fx.reshape(Nx, Ny, G, 5), 0, bc['x'], pos_x)
        Fy = fill_ghosts(Fy.reshape(Nx, Ny, G, 5), 1, bc['y'], pos_y) if y_transport else None
        k_f, out = divergence(Fx, Fy, dx, dy, pos_x, pos_y, sp['theta'], boundary=True, walls=walls,
                              wall_flux=wall_flux)
        last_rhs.update(coll=k.reshape(Nx, Ny, G, 5), transport=k_f)
        return k_f + k.reshape(Nx, Ny, G, 5), lam, ok, out.sum(axis=0)

    last_rhs = {}
    wall_flux = {}                              # wall-face y-fluxes of the last stage
    t_avg = sp.get('t_avg')
    avg = dict(n=0, U=np.zeros_like(U))
    is_plate = 'PLATE' in cfg
    if is_plate:
        hist['Cd'] = []

    def check_finite(U_new, U_prev, lam_prev, step):
        """Stop at the first non-finite state, saving the pre-step state, its warm-start
        lam and the last stage's collision / transport terms (to outdir if any)."""
        if np.isfinite(U_new).all():
            return
        parts = {k_: int((~np.isfinite(v)).sum()) for k_, v in last_rhs.items()}
        where = np.argwhere(~np.isfinite(U_new))[:10].tolist()
        msg = f'non-finite state after step {step} (t {step*dt:.4f}): non-finite entries per term {parts}, first (ix, iy, g, m) {where}'
        if outdir:
            path = os.path.join(outdir, f'nan_dump_step{step}.npz')
            np.savez(path, U_prev=U_prev, lam_prev=lam_prev, step=step, **last_rhs)
            msg += f'; pre-step state saved to {path}'
        raise FloatingPointError(msg)

    for step in range(1, n_steps + 1):
        Uf = U.reshape(Nx * Ny, G, 5)            # pre-step state, for the fit-failure count
        U_prev, lam_prev = U, lam_cache
        k1, lam, ok, out1 = rhs(U, step, lam_cache)
        if integrator == 'euler':
            U = U + dt * k1
            lam_cache = lam
            outflow += dt * out1
        else:
            # SSP-RK2 (Heun): second order in time, TVD under the same CFL.
            # With collisions='mc' each stage draws its own collisions.
            U1 = U + dt * k1
            k2, lam_cache, _, out2 = rhs(U1, step + 10**9, lam)
            U = 0.5 * U + 0.5 * (U1 + dt * k2)
            outflow += 0.5 * dt * (out1 + out2)
        check_finite(U, U_prev, lam_prev, step)
        if t_avg is not None and step * dt >= t_avg:
            avg['n'] += 1
            avg['U'] += U
            for key, H in wall_flux.items():
                avg[key] = avg.get(key, 0.0) + H

        if step % every == 0 or step == n_steps:
            tot = U.sum(axis=(0, 1, 2)) * cell_area
            dev = float(np.max(np.abs(U[..., 0] - U0[..., 0]) / U0[..., 0]))
            n_fail = int((~ok & (Uf[:, :, 0] > sp['rho_floor'])).sum())
            rel = (tot - tot0) / np.where(np.abs(tot0) > 1e-14, np.abs(tot0), 1.0)
            # conservation with open edges: change of the totals + what left
            cons = float(np.max(np.abs(tot - tot0 + outflow)[[0, 1, 2, 4]] / np.abs(tot0[[0, 4]]).max()))
            for key, v in zip(hist, (step * dt, rel[0], tot[1] - tot0[1], tot[2] - tot0[2], rel[4], dev, n_fail, cons)):
                hist[key].append(v)
            plate_msg = ''
            if is_plate:
                hist['Cd'].append(plate_surface(cfg, wall_flux['y-'], xc)['Cd'])
                plate_msg = f"Cd {hist['Cd'][-1]:.4f}  "
            if 'full_cells_last' in getattr(slab, 'stats', {}):
                plate_msg += f"full-rate cells {slab.stats['full_cells_last']}  "
            say(f't {step*dt:7.3f}  {plate_msg}mass {rel[0]:+.2e}  dpx {tot[1]-tot0[1]:+.2e}  dpy {tot[2]-tot0[2]:+.2e}  '
                f'e {rel[4]:+.2e}  cons {cons:.1e}  max|dn_g|/n_g {dev:.2e}  fit fails {n_fail}  '
                f'({time.perf_counter()-wall_t0:.0f} s)', flush=True)
            if outdir:
                np.save(os.path.join(outdir, f'U{step}.npy'), U)
                np.savez(os.path.join(outdir, 'history.npz'), **{k_: np.array(v) for k_, v in hist.items()})
                if avg['n']:
                    np.savez(os.path.join(outdir, 'average.npz'), xc=xc, yc=yc, n=avg['n'],
                             **{k_: v / avg['n'] for k_, v in avg.items() if k_ != 'n'})

    return dict(U=U, U0=U0, bounds=bounds, dt=dt, dx=dx, dy=dy, xc=xc, yc=yc, n_steps=n_steps,
                outflow=outflow, wall_flux=wall_flux,
                average={k_: v / avg['n'] for k_, v in avg.items() if k_ != 'n'} if avg['n'] else None, hist={k_: np.array(v) for k_, v in hist.items()})


def slab_collisions(cfg, bounds):
    """The slab gain network (collision_table/slab_fast.FastRates), the
    deterministic collision operator of slab_shock. Only for groups that span
    all of vy and vz (vx slabs) with no transverse drift: the shock setup."""
    if np.unique(bounds[:, 2:6], axis=0).shape[0] != 1:
        raise ValueError("collisions='slab' needs groups spanning all of vy (no vy cuts)")
    from ..collision_table import slab_gain_nn as SG
    from ..collision_table.slab_fast import FastRates
    from ..collision_table.slab_shock import PAIR_THR
    gas, sp, o = cfg['GAS'], cfg['SIMULATION_PARAMS'], cfg['SIMULATION_PARAMS']['slab']
    omega = float(gas['omega'])
    sigma_hat = 0.5 ** (0.5 - omega) / special.gamma(2.5 - omega)
    net = None if o['model'] == 'exact' else SG.GainNet(os.path.join(SG.RES, f"gain_nn_{o['model']}.npz"))
    fr = FastRates(net, omega, sigma_hat, bounds, sp['rho_floor'], PAIR_THR, dtype=np.dtype(o['dtype']).type,
                   series=o['series'], tail_cut=o['tail_cut'], loss_n=o['loss_n'])
    return lambda U, lam, ok: fr(U, lam, ok)


def box_collisions(cfg, bounds):
    """The box-pair gain network (collision_table/box_fast.BoxRates): groups
    tile a vx-vy grid, vz unbounded. Loss by deterministic quadrature, gain
    from the network, (n, px, py, e) conserved per pair."""
    from ..collision_table.box_fast import BoxRates
    from ..collision_table.slab_shock import PAIR_THR
    gas, sp, o = cfg['GAS'], cfg['SIMULATION_PARAMS'], cfg['SIMULATION_PARAMS']['box']
    omega = float(gas['omega'])
    sigma_hat = 0.5 ** (0.5 - omega) / special.gamma(2.5 - omega)
    path = os.path.join(os.path.dirname(__file__), '..', 'collision_table', 'results', f"{o['model']}.pt")
    if o['model'].startswith('box_delta'):              # equilibrium-exact Delta form
        from ..collision_table.box_delta import BoxDeltaRates
        full = BoxDeltaRates(path[:-3] + '.npz', omega, sigma_hat, bounds, sp['rho_floor'], PAIR_THR, threads=o.get('threads'))
        states = [(u[0], u[1], T) for _, u, T in cfg['RESERVOIRS'].values()]
        states += [(w.get('u_w', 0.0), 0.0, w.get('T_w', 1.0)) for w in cfg['WALLS'].values()]
        if o.get('poly') is not None:
            if o.get('linear') is not None:
                raise ValueError('box.linear and box.poly exclude each other')
            from ..collision_table.box_poly import BoxPolyRates
            from ..collision_table.box_poly_lowrank import BoxPolyLowRankRates
            opt = dict(o['poly'])
            Rates = BoxPolyLowRankRates if opt.get('rank') else BoxPolyRates
            if not opt.get('rank'):
                opt.pop('rank', None)
            states = opt.pop('states', None) or states
            if not states:
                raise ValueError("box.poly needs 'states': [(ux, uy, T), ...] without reservoirs or walls")
            return Rates(full, states, n_sigma=sp['n_sigma'], threads=o.get('threads'), **opt)
        if o.get('linear') is None:
            return full
        from ..collision_table.box_linear import BoxLinearRates
        opt = dict(o['linear'])
        ref = opt.pop('ref', None)
        if ref is None:                                 # midrange of the reservoir and wall states
            if not states:
                raise ValueError("box.linear needs 'ref': (ux, uy, T) without reservoirs or walls")
            ref = 0.5 * (np.min(states, axis=0) + np.max(states, axis=0))
        return BoxLinearRates(full, ref[:2], 0.5 * ref[2], n_sigma=sp['n_sigma'], **opt)
    if o.get('linear') is not None or o.get('poly') is not None:
        raise ValueError('box.linear and box.poly need a box_delta_* model')
    return BoxRates(path, omega, sigma_hat, bounds, sp['rho_floor'], PAIR_THR, threads=o.get('threads'))


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--outdir', default=None)
    ap.add_argument('--t-end', type=float)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--collisions', choices=['mc', 'slab', 'box', 'off'])
    ap.add_argument('--shock', type=float, help='extruded 1-D shock at this Mach (shock_config from config_1d)')
    ap.add_argument('--angle', type=float, default=0.0, help='--shock: tilt the shock normal by this many degrees')
    ap.add_argument('--ic', choices=['equilibrium', 'drift', 'wave'])
    ap.add_argument('--n-coll', type=int)
    ap.add_argument('--cells', help='NX,NY')
    ap.add_argument('--vx-cuts', help='comma-separated, must include 0')
    ap.add_argument('--vy-cuts', help='comma-separated, must include 0')
    ap.add_argument('--seed', type=int)
    ap.add_argument('--integrator', choices=['euler', 'ssprk2'])
    ap.add_argument('--plate', type=float, metavar='MACH', help='flat plate at this freestream Mach number (plate_config)')
    ap.add_argument('--kn', type=float, default=0.1, help='--plate: Knudsen number lambda / L')
    ap.add_argument('--cells-per-L', type=int, default=20, help='--plate: cells along the plate')
    ap.add_argument('--margins', default='1.5,1.5,2', help='--plate: UPSTREAM,DOWNSTREAM,HEIGHT in plate lengths')
    ap.add_argument('--coll-every', type=int, help='hold the collision rates for this many steps (steady runs)')
    ap.add_argument('--box-model', help="collisions='box': network name in collision_table/results")
    ap.add_argument('--box-linear', action='store_true',
                    help='box_delta_* models: linearized rate in near-equilibrium cells, the full operator elsewhere')
    ap.add_argument('--box-poly', type=int, metavar='DEGREE',
                    help='box_delta_* models: per-pair polynomial rates of this degree, fitted at startup')
    ap.add_argument('--box-poly-rank', type=int, metavar='R', help='--box-poly: low-rank gain of this rank (~G^2 cost)')
    a = ap.parse_args(argv)
    if a.box_poly_rank and not a.box_poly:
        ap.error('--box-poly-rank needs --box-poly')
    vx = [float(v) for v in a.vx_cuts.split(',')] if a.vx_cuts else None
    vy = [float(v) for v in a.vy_cuts.split(',')] if a.vy_cuts else []
    if a.shock:
        ny = int(a.cells.split(',')[1]) if a.cells else 1
        cfg = shock_config(a.shock, vx, vy, Ny=ny, angle=a.angle)
        a.cells = a.vx_cuts = a.vy_cuts = None
    elif a.plate:
        up, down, height = (float(v) for v in a.margins.split(','))
        cfg = plate_config(a.plate, a.kn, cells_per_L=a.cells_per_L, upstream=up, downstream=down, height=height)
        if a.t_end:
            cfg['SIMULATION_PARAMS']['t_avg'] = 0.6 * a.t_end
        if a.cells:
            ap.error('--plate sets its own grid: use --cells-per-L')
    else:
        cfg = default_config()
    sp = cfg['SIMULATION_PARAMS']
    for key, val in (('t_end', a.t_end), ('collisions', a.collisions), ('ic', a.ic),
                     ('n_coll', a.n_coll), ('seed', a.seed),
                     ('integrator', a.integrator), ('coll_every', a.coll_every)):
        if val is not None:
            sp[key] = val
    if a.box_model:
        sp['box']['model'] = a.box_model
    if a.box_linear:
        sp['box']['linear'] = {}
    if a.box_poly:
        sp['box']['poly'] = {'degree': a.box_poly, 'rank': a.box_poly_rank}
    if a.cells:
        cfg['PHYS_SPACE']['Nx'], cfg['PHYS_SPACE']['Ny'] = (int(v) for v in a.cells.split(','))
    if a.vx_cuts:
        cfg['PARTITION']['vx_cuts'] = [float(v) for v in a.vx_cuts.split(',')]
    if a.vy_cuts:
        cfg['PARTITION']['vy_cuts'] = [float(v) for v in a.vy_cuts.split(',')]
    run(cfg, outdir=a.outdir, max_steps=a.max_steps)


if __name__ == '__main__':
    main()
