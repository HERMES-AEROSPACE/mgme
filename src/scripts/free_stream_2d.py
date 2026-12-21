"""Free-streaming (collisionless) density wave in 2-D: MGME against the exact
solution.

    python -m src.scripts.free_stream_2d                        # x-wave, h = 1, 0.5, 0.25, SSP-RK2
    python -m src.scripts.free_stream_2d --k 1,1 --cells 16,32,64 --h 1 --integrator euler,ssprk2

Without collisions f(x, v, t) = f0(x - v t, v). For the driver's 'wave' IC,
f0 = n0 (1 + a cos(k.x)) M(v), M the rest Maxwellian at T0, so the exact
cell-averaged group moments are

    U_g(cell, t) = n0 [ Q_g(0) + a sinc_x sinc_y Re( e^{i k.x_c} Q_g(t) ) ]
    Q_g(t)       = int_box phi(v) M(v) exp(-i t k.v) dv,

sinc_x = sin(kx dx/2)/(kx dx/2) being the cell average of e^{i kx x}. Q_g
separates per axis into integrals of v^m exp(-beta v^2 - i s v), s = k t,
which are the truncated-Gaussian moments with a complex centre
w = -i s / (2 beta) (erf of complex argument), times exp(-s^2 / (4 beta)).
The box truncation is exact here too: free streaming conserves v.

Two errors add up in MGME: the spatial/temporal discretization (-> 0 under
refinement) and the closure (each group is forced back to a truncated
Maxwellian, while the exact f inside a box phase-mixes,
M(v)(1 + a cos(k.x - t k.v))). The closure error is the plateau a cell sweep
converges to; refining the core boxes lowers it.

Measured 2026-12-18 (x-wave, amp 0.1, t = 2, L = 10, CFL 0.5, theta 1):
  - closure floor: core spacing h = 1 stalls at err px ~3e-3; h = 0.5 and
    0.25 give the same errors down to ~3e-4 (grid-limited until then);
  - forward Euler is FIRST order (1.0 at any limiter): its O(dt) error at
    fixed CFL dominates. SSP-RK2 gives order ~1.8 (n: 3.1e-3 -> 9.9e-5 from
    N = 64 to 512 at h = 0.5) until the closure floor;
  - theta = 2 is 2-4x more accurate than theta = 1 at coarse N.
Steady states (shock, Couette) are unaffected: Euler's fixed point is the
semi-discrete one.
"""
import argparse
import math

import numpy as np
from scipy import special

from ..drivers.boltzmann_2d import default_config, partition_bounds, run


def _axis_complex(lo, hi, beta, s):
    """[int_lo^hi v^m exp(-beta v^2 - i s v) dv for m = 0..3]."""
    w = -0.5j * s / beta
    sb = math.sqrt(beta)
    a, b = lo - w, hi - w
    ea, eb = np.exp(-beta * a * a), np.exp(-beta * b * b)
    inv2b = 0.5 / beta
    J0 = 0.5 * math.sqrt(math.pi / beta) * (special.erf(sb * b) - special.erf(sb * a))
    J1 = (ea - eb) * inv2b
    J2 = (a * ea - b * eb) * inv2b + J0 * inv2b
    J3 = (a * a * ea - b * b * eb) * inv2b + J1 / beta
    raw = np.array([J0, J1 + w * J0, J2 + 2 * w * J1 + w * w * J0,
                    J3 + 3 * w * J2 + 3 * w * w * J1 + w ** 3 * J0])
    return raw * math.exp(-s * s / (4.0 * beta))


def box_Q(box, beta, sx, sy):
    """Q = int_box phi M exp(-i (sx vx + sy vy)) dv, phi = [1, vx, vy, vz, |v|^2]."""
    X = _axis_complex(box[0], box[1], beta, sx)
    Y = _axis_complex(box[2], box[3], beta, sy)
    Z = _axis_complex(box[4], box[5], beta, 0.0)
    A = (beta / math.pi) ** 1.5
    return A * np.array([X[0] * Y[0] * Z[0], X[1] * Y[0] * Z[0], X[0] * Y[1] * Z[0], X[0] * Y[0] * Z[1],
                         X[2] * Y[0] * Z[0] + X[0] * Y[2] * Z[0] + X[0] * Y[0] * Z[2]])


def exact_wave(cfg, bounds, xc, yc, t):
    """(Nx, Ny, G, 5) exact cell-averaged group moments at time t."""
    sp, gas, phys = cfg['SIMULATION_PARAMS'], cfg['GAS'], cfg['PHYS_SPACE']
    n0, beta, a = gas['n0'], 1.0 / gas['T0'], sp['ic_amp']
    kx = 2 * np.pi * sp['ic_k'][0] / phys['Lx']
    ky = 2 * np.pi * sp['ic_k'][1] / phys['Ly']
    dx, dy = phys['Lx'] / phys['Nx'], phys['Ly'] / phys['Ny']
    avg = np.sinc(kx * dx / (2 * np.pi)) * np.sinc(ky * dy / (2 * np.pi))
    Q0 = np.array([box_Q(b, beta, 0.0, 0.0).real for b in bounds])          # (G, 5)
    Qt = np.array([box_Q(b, beta, kx * t, ky * t) for b in bounds])         # (G, 5) complex
    X, Y = np.meshgrid(xc, yc, indexing='ij')
    phase = np.exp(1j * (kx * X + ky * Y))[:, :, None, None]
    return n0 * (Q0[None, None] + a * avg * (phase * Qt[None, None]).real)


def cuts_for(h, vmax=2.0):
    """vx (= vy) cuts every h on [-vmax, vmax] (h must divide vmax), plus the
    two tail boxes out to the domain edge. Halving h refines the CORE, where
    the mass is: adding cuts only in the tails leaves the closure error of
    the core boxes unchanged and cannot separate closure from grid error."""
    m = int(round(vmax / h))
    if abs(m * h - vmax) > 1e-12:
        raise ValueError('h must divide vmax')
    return [float(c) for c in np.linspace(-vmax, vmax, 2 * m + 1)]


def wave_error(N, h, t_end, integrator='ssprk2', k=(1, 1), amp=0.1, L=10.0, cfl=0.5, theta=1.0, Ny=None):
    """Run the collisionless wave; return relative L1 errors of the
    perturbation, per moment [n, px, py, e] (summed over groups and cells),
    normalised by the exact perturbation's L1 norm, and the group count.
    Ny defaults to N; with k = (kx, 0), Ny = 1 gives a cheap x-only wave."""
    cfg = default_config()
    cfg['PHYS_SPACE'].update(Lx=L, Ly=L, Nx=N, Ny=N if Ny is None else Ny)
    cuts = cuts_for(h)
    cfg['PARTITION'].update(vx_cuts=cuts, vy_cuts=cuts if k[1] else [0.0])
    cfg['SIMULATION_PARAMS'].update(collisions='off', ic='wave', ic_k=k, ic_amp=amp, t_end=t_end,
                                    cfl=cfl, theta=theta, integrator=integrator, output_every=10**9)
    r = run(cfg, verbose=False)
    t = r['n_steps'] * r['dt']
    ex = exact_wave(cfg, r['bounds'], r['xc'], r['yc'], t)
    pert = ex - ex.mean(axis=(0, 1), keepdims=True)
    err = []
    for m in (0, 1, 2, 4):
        p = np.abs(pert[..., m]).sum()
        err.append(np.abs(r['U'][..., m] - ex[..., m]).sum() / p if p > 0 else np.nan)
    return np.array(err), r['bounds'].shape[0]


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.split('\n\n')[0])
    ap.add_argument('--cells', default='64,128,256,512')
    ap.add_argument('--h', default='1,0.5,0.25', help='core cut spacings on [-2, 2]')
    ap.add_argument('--k', default='1,0', help='wave numbers (periods per box); ky = 0 runs with Ny = 1')
    ap.add_argument('--t-end', type=float, default=2.0)
    ap.add_argument('--integrator', default='ssprk2', help='comma-separated: euler, ssprk2')
    ap.add_argument('--theta', type=float, default=1.0)
    ap.add_argument('--amp', type=float, default=0.1)
    a = ap.parse_args(argv)
    cells = [int(v) for v in a.cells.split(',')]
    k = tuple(int(v) for v in a.k.split(','))
    for integ in a.integrator.split(','):
        for h in (float(v) for v in a.h.split(',')):
            print(f'--- {integ}, theta {a.theta}, core spacing h {h}, k {k}, t_end {a.t_end}')
            print(f"{'N':>4} {'G':>4} {'err n':>9} {'err px':>9} {'err py':>9} {'err e':>9} {'order n':>8}")
            prev = None
            for N in cells:
                e, G = wave_error(N, h, a.t_end, integ, k=k, amp=a.amp, theta=a.theta,
                                  Ny=1 if k[1] == 0 else None)
                order = '' if prev is None else f'{math.log2(prev / e[0]):8.2f}'
                print(f'{N:4d} {G:4d} {e[0]:9.2e} {e[1]:9.2e} {e[2]:9.2e} {e[3]:9.2e} {order:>8}', flush=True)
                prev = e[0]


if __name__ == '__main__':
    main()
