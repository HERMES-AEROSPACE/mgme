"""2-D MGME driver: periodic box, or open (kinetic) boundaries in x.

    python -m src.drivers.boltzmann_2d                                # 4-group equilibrium, MC collide
    python -m src.drivers.boltzmann_2d --shock 3 --collisions slab --t-end 50
    python -m src.drivers.boltzmann_2d --shock 3 --angle 45 --vx-cuts=-2,0,1,2.5,4 --vy-cuts=-2,0,1,2.5,4 --collisions cubic --outdir simulation_data_2d/oblique
    python -m src.drivers.boltzmann_2d --plate 0.2 --kn 0.1 --outdir simulation_data_2d/plate
    python -m src.drivers.boltzmann_2d --plate 3 --kn 0.05 --collisions cubic --outdir simulation_data_2d/plate_Ma3
    python -m src.drivers.boltzmann_2d --plate 3 --kn 0.05 --collisions cubic --implicit --outdir simulation_data_2d/plate_Ma3_imp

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
the freestream reservoir, each edge taking from outside only the groups that enter
through it. Ma 3 (python -m src.drivers.boltzmann_2d --plate 3 --kn 0.05
--collisions cubic) gives a leading-edge shock.

The extruded 1-D shock (--shock MACH, shock_config): the production 1-D
setup of config_1d (states, units, cosine-ramp IC, partition, dt) on Nx =
num_xj - 2 cells, which are the 1-D driver's interior cells (its two end
cells are BC cells, here replaced by ghosts), kinetic BC in x, periodic in y.
With Ny = 1, no vy cuts and collisions='slab' (the operator of
collision_table/slab_shock) it must
reproduce slab_shock.run(flux='upwind', quiet=False) step for step. With angle != 0 the
same shock is tilted, normal (cos phi, sin phi), on a shifted-periodic strip:
the first genuinely 2-D test (needs a vy = 0 cut, and 'mc' or 'cubic' collisions).

Each step:
  1. maxent fit of every (cell, group) (fit_cells_threaded),
  2. collision rates: collide() per cell ('mc'), or a deterministic operator,
  3. analytic group fluxes in x and y (transport_2d.group_fluxes),
  4. periodic ghosts, per-group upwind divergence with minmod reconstruction,
  5. forward Euler, or for steady flows integrator='implicit' (--implicit): the linearized
     backward-Euler step of implicit_2d, whose dt grows far past the explicit limit. It ends when the
     state stops changing. The path to the steady state is not physical.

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
from concurrent.futures import ThreadPoolExecutor

import numpy as np
from joblib import Parallel, delayed, parallel_backend
from numba import types
from scipy import special

from ..implicit_2d import ImplicitStep, StripStep
from ..physics.collide import collide
from ..physics.maxent_batch import fit_cells_threaded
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
        'collisions': 'mc',      # 'mc'; 'cubic' (per-pair polynomial rates, vx-vy box groups);
                                 # 'slab' (slab network, groups must span all of vy); 'off'
        'n_coll': 10000,
        'n_fine': 30,
        'n_sigma': 4.0,
        'cfl': 0.5,              # dt = min(cfl / (vx_max/dx + vy_max/dy), 0.5/nu). The speeds are the box edges, which
                                 # hold almost no gas: 1.0 is clean for the Ma 3 plate, 1.5 drives its fast groups negative
        'dt': None,              # fixed dt instead of the cfl rule (shock_config sets the 1-D driver's)
        't_end': 1.0,
        'theta': 1.0,            # minmod limiter
        'integrator': 'euler',   # 'euler' (forward Euler, as the 1-D drivers), 'ssprk2' or 'implicit' (steady flows)
        'implicit': {'dt_max': 100.0,    # dt starts at twice the explicit limit and grows by this factor per step
                     'growth': 2.0,
                     'stop': 2e-4,       # done when a step at dt_max moves less than this fraction of the mass
                                         # (one-row shocks: apart from a shift of the whole profile)
                     'max_steps': 100},  # cfl, dt, t_end, t_avg, coll_every and fit_retry are not used
        'rho_floor': 1e-5,
        'ic': 'equilibrium',     # 'equilibrium', 'drift', 'wave', 'shock'
        'ic_shock': None,        # ic='shock': dict(n1, u1, T1, n2, u2, T2, ramp=(xa, xb)), set by shock_config
        'zero_py_rates': False,  # zero the py collision rates (planar in x: by symmetry they are pure noise)
        'cubic': {'rank': None,      # of the gain (box_poly_lowrank); 0: pair by pair, a cheaper setup and dearer calls;
                                     # None: 0 for implicit runs, 1024 for explicit ones (many more calls)
                  'threads': 32,
                  'n_train': 6000,   # training mixtures of the startup fit
                  'states': None},   # [(ux, uy, T), ...] the flow spans; None: the reservoirs and walls
        'ic_u': (0.3, -0.2),     # drift velocity for ic='drift'
        'ic_amp': 0.1,           # wave amplitude for ic='wave'
        'ic_k': (1, 1),          # wave numbers (in periods per box) for ic='wave'
        'output_every': 10,
        'coll_every': 1,         # recompute the collision rates every this many steps and hold them in between
                                 # (euler only). The steady state is unchanged; needs coll_every dt nu << 1,
                                 # and dt times it below the time a fast group takes to cross a few cells: at cfl 1
                                 # the Ma 3 plate is clean up to 4 steps and blows up at 9
        'fit_threads': 16,       # of the maxent fit
        'fit_retry': 3,          # a group whose fit failed is tried again every this many steps (1: every step)
        'fit_decrement': 1e-3,   # the fit takes its last Newton step unchecked once the Newton decrement is below this,
                                 # an error ~1e-6 (0: converge to 1e-10)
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
    # dt_max: 5 to 100 give the same profile, 10 took the fewest steps; stop: at 2e-4 the thickness is still 0.2% off
    cfg['SIMULATION_PARAMS']['implicit'].update(dt_max=10.0, stop=2e-5)
    return cfg


# plate_config's defaults. 'supersonic' was set up and checked against DSMC at Ma 3, Kn 0.05
PLATE_PRESETS = {
    'subsonic': dict(cells_per_L=20, upstream=1.5, downstream=1.5, height=2.0, vx_cuts=(-1.0, 0.0, 1.0),
                     vy_cuts=(-1.0, 0.0, 1.0), box=((-4.5, 4.5), (-4.5, 4.5), (-4.5, 4.5))),
    'supersonic': dict(cells_per_L=60, upstream=0.3, downstream=0.5, height=1.0, vx_cuts=(-1.5, 0.0, 1.2, 2.7, 4.2),
                       vy_cuts=(-2.2, -1.0, 0.0, 1.0, 2.2), box=((-6.5, 7.5), (-6.5, 6.5), (-6.5, 6.5))),
}


def plate_config(mach=0.2, kn=0.1, T_w=1.0, cells_per_L=None, upstream=None, downstream=None, height=None,
                 vx_cuts=None, vy_cuts=None, box=None, omega=0.7, alpha=1.0, t_end=None):
    """Flow over a flat plate at zero incidence, upper half domain.

    Freestream n = 1, T = 1, u = mach * a with a = sqrt(5/6) (this code's
    units); plate length L = lambda / kn with lambda = 1/sqrt(2) the
    freestream VHS mean free path in lambda_ref. The plate is 0 < x < L on
    y = 0; upstream, downstream and height are the margins in units of L.
    downstream=0 runs the plate into the outlet. Square cells, L /
    cells_per_L. Arguments left None come from PLATE_PRESETS (the supersonic
    velocity partition is for Mach numbers near 3: give cuts and box for
    others). t_end default: subsonic, 3 flow-through times of the plate plus the
    viscous time over its length, L^2 / nu_visc; supersonic, 6.2 flow-through times.
    """
    fast = mach > 1.0
    if fast and abs(mach - 3.0) > 0.5 and (vx_cuts is None or vy_cuts is None or box is None):
        raise ValueError('the supersonic partition is for Ma 2.5 to 3.5: give vx_cuts, vy_cuts and box')
    pre = PLATE_PRESETS['supersonic' if fast else 'subsonic']
    given = dict(cells_per_L=cells_per_L, upstream=upstream, downstream=downstream, height=height,
                 vx_cuts=vx_cuts, vy_cuts=vy_cuts, box=box)
    cells_per_L, upstream, downstream, height, vx_cuts, vy_cuts, box = (
        pre[k] if v is None else v for k, v in given.items())
    L = 1.0 / (math.sqrt(2.0) * kn)
    u = mach * math.sqrt(5.0 / 6.0)
    h = L / int(cells_per_L)
    n_up, n_dn, Ny = (int(round(m * cells_per_L)) for m in (upstream, downstream, height))
    Nx = n_up + int(cells_per_L) + n_dn
    cfg = default_config()
    cfg['GAS'].update(n0=1.0, T0=1.0, omega=float(omega), alpha=1.0)
    cfg['PHYS_SPACE'].update(Nx=Nx, Ny=Ny, Lx=Nx * h, Ly=Ny * h, x0=-n_up * h, y0=0.0)
    cfg['VELOCITY_SPACE'].update(zip(('cx_range', 'cy_range', 'cz_range'), box))
    cfg['PARTITION'].update(vx_cuts=list(vx_cuts), vy_cuts=list(vy_cuts))
    cfg['BC'].update(x='kinetic', y=['wall', 'kinetic'], y_shift=0)
    free = (1.0, (u, 0.0, 0.0), 1.0)
    cfg['RESERVOIRS'] = {'x-': free, 'x+': free, 'y+': free}
    cfg['WALLS'] = {'y-': dict(T_w=float(T_w), u_w=0.0, alpha=float(alpha), x_range=(0.0, L))}
    if t_end is None:
        visc = 0.5 * (2.0 / math.sqrt(math.pi)) / math.sqrt(2.0)          # ~ c_bar lambda / 2
        t_end = 6.2 * L / u if fast else 3.0 * L / u + L * L / visc
    cfg['SIMULATION_PARAMS'].update(ic='drift', ic_u=(u, 0.0), t_end=float(t_end), t_avg=(0.8 if fast else 0.6) * float(t_end),
                                    output_every=100)
    if fast:
        T_max = 0.56 * (1.0 + mach ** 2 / 3.0)       # hottest gas: 2.3 at Ma 3, against a stagnation temperature of 4
        cfg['SIMULATION_PARAMS'].update(cfl=1.0, coll_every=3)
        cfg['SIMULATION_PARAMS']['cubic'].update(threads=16, states=[(u, 0.0, 1.0), (0.0, 0.0, float(T_w)),
                                                                     (0.5 * u, 0.0, T_max), (0.0, 0.0, T_max)])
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
    if collisions not in ('mc', 'cubic', 'slab', 'off'):
        raise ValueError(f"collisions must be 'mc', 'cubic', 'slab' or 'off', not {collisions!r}")
    dt = sp['cfl'] * dt_conv
    if collisions != 'off':
        dt = min(dt, 0.5 / nu_max)
    if sp.get('dt'):
        dt = float(sp['dt'])
    rates = None
    if collisions == 'slab':
        rates = slab_collisions(cfg, bounds)
    elif collisions == 'cubic':
        rates = cubic_collisions(cfg, bounds)
        say(f'cubic pair rates built in {rates.build_time:.0f} s' + (f'; {rates.summary}' if hasattr(rates, 'summary') else ''))
    integrator = sp.get('integrator', 'euler')
    if integrator not in ('euler', 'ssprk2', 'implicit'):
        raise ValueError(f"integrator must be 'euler', 'ssprk2' or 'implicit', not {integrator!r}")
    implicit = integrator == 'implicit'
    if implicit:
        imp = sp['implicit']
        shift = int(cfg['BC'].get('y_shift', 0)) if shifted else 0
        strip = Ny == 1 and cfg['BC']['y'] in ('periodic', 'shifted') and abs(shift) <= 1
        if cfg['BC']['x'] != 'kinetic' or not (strip or Ny > 1 and cfg['BC']['y'] in ('kinetic', ['wall', 'kinetic'], ('wall', 'kinetic'))):
            raise ValueError("integrator 'implicit' needs kinetic edges (y- may be a wall) and Ny > 1, "
                             "or kinetic x edges and one row, shifted by at most one cell")
        if collisions not in ('off', 'cubic'):
            raise ValueError("integrator 'implicit' needs collisions 'off' or 'cubic'")
        dt = min(2.0 * dt_conv, float(imp['dt_max']))
        ft = int(sp.get('fit_threads') or 1)
        stepper = (StripStep(bounds, dx, dy, pos_x, pos_y, shift, threads=ft) if strip
                   else ImplicitStep(bounds, dx, dy, pos_x, pos_y, walls[0], threads=ft))
        nu = np.zeros((Nx * Ny, G)) if collisions != 'off' else None
    n_steps = int(imp['max_steps']) if implicit else int(math.ceil(float(sp['t_end']) / dt))
    if max_steps:
        n_steps = min(n_steps, max_steps)

    say(f'{Nx}x{Ny} cells, dx {dx:.4g} dy {dy:.4g}; {G} groups; collisions {collisions}, '
        f"n_coll {sp['n_coll']}; ic {sp['ic']}")
    say(f'dt {dt:.4g} (convective {dt_conv:.4g}, 1/nu {1/nu_max:.4g}), '
        + (f"implicit, dt up to {imp['dt_max']:g}, at most {n_steps} steps" if implicit else f'{n_steps} steps to t {n_steps*dt:.4g}'))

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
    coll_every = 1 if implicit else int(sp.get('coll_every') or 1)
    if coll_every > 1 and integrator != 'euler':
        raise ValueError('coll_every > 1 is for steady runs with the euler integrator')
    if coll_every * dt > 0.5 / nu_max and collisions != 'off' and not implicit:
        raise ValueError(f'coll_every dt = {coll_every*dt:.3g} exceeds half a collision time (1/nu = {1/nu_max:.3g})')

    fit_threads, retry = int(sp.get('fit_threads') or 1), 1 if implicit else int(sp.get('fit_retry') or 1)
    pool = ThreadPoolExecutor(fit_threads)
    failed = np.zeros((Nx * Ny, G), bool)       # groups above the density floor whose last fit failed
    turn = np.arange(Nx * Ny * G).reshape(Nx * Ny, G) % retry

    def rhs(U, step, lam_prev):
        """dU/dt (Nx, Ny, G, 5), plus this stage's fit (warm start, diagnostics)."""
        Uf = U.reshape(Nx * Ny, G, 5)
        wait = failed & (turn != step % retry)
        V = Uf
        if wait.any():                          # zero density: not fitted this time, ok False as before
            V = Uf.copy()
            V[wait, 0] = 0.0
        lam, ok = fit_cells_threaded(V, lam_prev, bounds, sp['rho_floor'], sp['n_sigma'], pool, 2 * fit_threads,
                                     float(sp.get('fit_decrement') or 0.0))
        failed[:] = ~ok & (Uf[:, :, 0] > sp['rho_floor'])
        if collisions != 'off' and coll_every > 1 and (step - 1) % coll_every and 'coll' in last_rhs:
            k = last_rhs['coll'].reshape(Uf.shape)
        elif collisions == 'mc':
            k = collision_rates(Uf, lam, ok, bounds, cfg, step)
        elif collisions in ('slab', 'cubic'):
            k = rates(Uf, lam, ok, nu) if implicit else rates(Uf, lam, ok)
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
    t_avg = None if implicit else sp.get('t_avg')
    avg = dict(n=0, U=np.zeros_like(U))
    is_plate = 'PLATE' in cfg
    if is_plate:
        hist['Cd'] = []
    if implicit:
        hist.update(change=[], sweeps=[])
        if strip:
            hist['drift'] = []                  # speed of the profile along x
    t = 0.0

    def check_finite(U_new, U_prev, lam_prev, step):
        """Stop at the first non-finite state, saving the pre-step state, its warm-start
        lam and the last stage's collision / transport terms (to outdir if any)."""
        if np.isfinite(U_new).all():
            return
        parts = {k_: int((~np.isfinite(v)).sum()) for k_, v in last_rhs.items()}
        where = np.argwhere(~np.isfinite(U_new))[:10].tolist()
        msg = f'non-finite state after step {step} (t {t:.4f}): non-finite entries per term {parts}, first (ix, iy, g, m) {where}'
        if outdir:
            path = os.path.join(outdir, f'nan_dump_step{step}.npz')
            np.savez(path, U_prev=U_prev, lam_prev=lam_prev, step=step, **last_rhs)
            msg += f'; pre-step state saved to {path}'
        raise FloatingPointError(msg)

    for step in range(1, n_steps + 1):
        Uf = U.reshape(Nx * Ny, G, 5)            # pre-step state, for the fit-failure count
        U_prev, lam_prev = U, lam_cache
        k1, lam, ok, out1 = rhs(U, step, lam_cache)
        t = t + dt if implicit else step * dt
        done = step == n_steps
        if implicit:
            if strip:                           # in the frame of the shock
                frame = stepper.frame(U)
                k1, out1 = k1 + frame, out1 - frame.sum((0, 1, 2)) * cell_area
            dU, out2, sweeps = stepper(U, lam, ok, k1, dt, last_rhs['coll'], None if nu is None else nu.reshape(Nx, Ny, G))
            U_old, U = U, U + dU
            lam_cache = lam
            outflow += dt * (out1 + out2)
            moved, dn = stepper.drift(U_old, dU) if strip else (0.0, dU[..., 0])
            change = float(np.abs(dn).sum() / U[..., 0].sum())
            if strip:
                drift = stepper.speed + moved / dt
                if dt >= imp['dt_max']:         # not during the first transient
                    stepper.speed = drift
            done = done or (dt >= imp['dt_max'] and change < imp['stop'])
            dt = min(dt * float(imp['growth']), float(imp['dt_max']))
        elif integrator == 'euler':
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
        if t_avg is not None and t >= t_avg:
            avg['n'] += 1
            avg['U'] += U
            for key, H in wall_flux.items():
                avg[key] = avg.get(key, 0.0) + H

        if step % every == 0 or done or implicit:
            tot = U.sum(axis=(0, 1, 2)) * cell_area
            dev = float(np.max(np.abs(U[..., 0] - U0[..., 0]) / U0[..., 0]))
            n_fail = int((~ok & (Uf[:, :, 0] > sp['rho_floor'])).sum())
            rel = (tot - tot0) / np.where(np.abs(tot0) > 1e-14, np.abs(tot0), 1.0)
            # conservation with open edges: change of the totals + what left
            cons = float(np.max(np.abs(tot - tot0 + outflow)[[0, 1, 2, 4]] / np.abs(tot0[[0, 4]]).max()))
            for key, v in zip(hist, (t, rel[0], tot[1] - tot0[1], tot[2] - tot0[2], rel[4], dev, n_fail, cons)):
                hist[key].append(v)
            plate_msg = ''
            if is_plate:
                hist['Cd'].append(plate_surface(cfg, wall_flux['y-'], xc)['Cd'])
                plate_msg = f"Cd {hist['Cd'][-1]:.4f}  "
            if implicit:
                hist['change'].append(change)
                hist['sweeps'].append(sweeps)
                plate_msg = f'step {step}  change {change:.1e}  {plate_msg}'
                if strip:
                    hist['drift'].append(drift)
                    plate_msg += f'drift {drift:+.1e}  '
            say(f't {t:7.3f}  {plate_msg}mass {rel[0]:+.2e}  dpx {tot[1]-tot0[1]:+.2e}  dpy {tot[2]-tot0[2]:+.2e}  '
                f'e {rel[4]:+.2e}  cons {cons:.1e}  max|dn_g|/n_g {dev:.2e}  fit fails {n_fail}  '
                f'({time.perf_counter()-wall_t0:.0f} s)', flush=True)
            if outdir:
                if step % every == 0 or done:
                    np.save(os.path.join(outdir, f'U{step}.npy'), U)
                np.savez(os.path.join(outdir, 'history.npz'), **{k_: np.array(v) for k_, v in hist.items()})
                if avg['n']:
                    np.savez(os.path.join(outdir, 'average.npz'), xc=xc, yc=yc, n=avg['n'],
                             **{k_: v / avg['n'] for k_, v in avg.items() if k_ != 'n'})
        if done:
            break

    if implicit and not (n_steps == 0 or change < imp['stop']):
        say(f"NOT steady after {step} steps: the last one moved {change:.1e} of the mass (stop: {imp['stop']:g})")
    return dict(U=U, U0=U0, bounds=bounds, dt=dt, dx=dx, dy=dy, xc=xc, yc=yc, n_steps=step if n_steps else 0,
                outflow=outflow, wall_flux=wall_flux,
                average={k_: v / avg['n'] for k_, v in avg.items() if k_ != 'n'} if avg['n'] else None, hist={k_: np.array(v) for k_, v in hist.items()})


def _vhs(cfg):
    omega = float(cfg['GAS']['omega'])
    return omega, 0.5 ** (0.5 - omega) / special.gamma(2.5 - omega)


def slab_collisions(cfg, bounds):
    """The slab network (collision_table/slab_fast), only for groups that span
    all of vy and vz with no transverse drift: the extruded shock."""
    if np.unique(bounds[:, 2:6], axis=0).shape[0] != 1:
        raise ValueError("collisions='slab' needs groups spanning all of vy (no vy cuts)")
    from ..collision_table.slab_fast import FastRates
    return FastRates(*_vhs(cfg), bounds, cfg['SIMULATION_PARAMS']['rho_floor'])


def cubic_collisions(cfg, bounds):
    """Per-pair cubic rates for this partition, fitted at startup to the box
    network (collision_table/box_delta) over the states the flow can reach."""
    from ..collision_table.box_delta import BoxDeltaRates
    from ..collision_table.box_poly_lowrank import BoxPolyLowRankRates
    sp = cfg['SIMULATION_PARAMS']
    o = dict(sp['cubic'])
    states = o['states'] or ([(u[0], u[1], T) for _, u, T in cfg['RESERVOIRS'].values()]
                             + [(w.get('u_w', 0.0), 0.0, w.get('T_w', 1.0)) for w in cfg['WALLS'].values()])
    if not states:
        raise ValueError("cubic needs 'states': [(ux, uy, T), ...] without reservoirs or walls")
    teacher = BoxDeltaRates(*_vhs(cfg), bounds, sp['rho_floor'], threads=o['threads'])
    rank = o['rank'] if o['rank'] is not None else 0 if sp.get('integrator') == 'implicit' else 1024
    return BoxPolyLowRankRates(teacher, states, rank=rank, n_train=o['n_train'], n_sigma=sp['n_sigma'], threads=o['threads'])


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0], epilog='Everything else is set in CONFIG, or from Python: '
                                 'shock_config(...) / plate_config(...), then run(cfg).')
    case = ap.add_mutually_exclusive_group()
    case.add_argument('--shock', type=float, metavar='MACH', help='1-D shock setup of config_1d (shock_config)')
    case.add_argument('--plate', type=float, metavar='MACH', help='flat plate (plate_config)')
    ap.add_argument('--angle', type=float, default=0.0, help='--shock: tilt of the shock normal, degrees')
    ap.add_argument('--kn', type=float, default=0.1, help='--plate: Knudsen number lambda / L')
    ap.add_argument('--collisions', choices=['mc', 'cubic', 'slab', 'off'])
    ap.add_argument('--vx-cuts', help='comma-separated, must include 0')
    ap.add_argument('--vy-cuts', help='comma-separated, must include 0')
    ap.add_argument('--implicit', action='store_true', help="integrator='implicit', for steady flows (the plate)")
    ap.add_argument('--t-end', type=float)
    ap.add_argument('--max-steps', type=int, default=0)
    ap.add_argument('--outdir')
    a = ap.parse_args(argv)
    cuts = {k: [float(v) for v in c.split(',')] for k, c in (('vx_cuts', a.vx_cuts), ('vy_cuts', a.vy_cuts)) if c}
    if a.shock:
        cfg = shock_config(a.shock, angle=a.angle, **cuts)
    elif a.plate:
        cfg = plate_config(a.plate, a.kn, t_end=a.t_end, **cuts)
    else:
        cfg = default_config()
        cfg['PARTITION'].update(cuts)
    sp = cfg['SIMULATION_PARAMS']
    if a.t_end is not None:
        sp['t_end'] = a.t_end
    if a.collisions:
        sp['collisions'] = a.collisions
    if a.implicit:
        sp['integrator'] = 'implicit'
    run(cfg, outdir=a.outdir, max_steps=a.max_steps)


if __name__ == '__main__':
    main()
