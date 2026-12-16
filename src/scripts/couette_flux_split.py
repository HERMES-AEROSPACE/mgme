"""Split a wall run's steady y-momentum flux (Couette) or energy flux (Fourier,
--component e) into its physical part and the numerical-dissipation part,
interface by interface.

    python -m src.scripts.couette_flux_split simulation_data_couette/Kn0.1_4g [--from 0.6]

At steady state the total interface flux is uniform and equals the wall shear
(y-momentum conservation). The KT flux is H = central(F) + dissipation(U):
the minmod reconstructions of U and F are separate, so calling KT_central2
with F = 0 gives the dissipation part alone and with U = 0 the central part.
Each is turned back into interface fluxes by a running sum of the update.
A converged scheme carries the shear in the physical part; the dissipation
share is numerical viscosity. For flux='upwind' runs the dissipation part is
the upwind flux minus the central average (1/2)(fL + fR). Snapshots from the last (1 - FROM) of the run
are averaged.
"""
import argparse
import glob
import json
import os
import re

import numpy as np

from ..drivers.boltzmann_couette import make_wall
from ..physics.maxent_batch import fit_cells_analytic
from ..shock_helper import KT_central2, calc_flux_analytical
from ..wall_bc import MIRROR_STATE


def split(d, frac=0.6, ghost='kinetic', comp=2):
    cfg = json.load(open(os.path.join(d, 'config.json')))
    b = np.load(os.path.join(d, 'bounds.npy'))
    dx, G = cfg['dx'], len(b)
    sp = cfg['SIMULATION_PARAMS']
    L = make_wall(b, 'left', cfg['WALLS']['left'])
    R = make_wall(b, 'right', cfg['WALLS']['right'])
    steps = sorted(int(re.findall(r'U(\d+)\.npy', f)[0]) for f in glob.glob(os.path.join(d, 'U*.npy')))
    steps = [s for s in steps if s >= frac * steps[-1]]
    Hc_all, Hd_all, Pw_all = [], [], []
    for s in steps:
        U = np.load(os.path.join(d, f'U{s}.npy'))
        N = len(U)
        lam, ok = fit_cells_analytic(U, np.zeros_like(U), b, sp['rho_floor'], sp['n_sigma'])
        fb = sp.get('flux', 'kt') == 'upwind'       # the driver's fallback rule
        F1L = calc_flux_analytical(lam[1], b, G, U[1], True, fb)
        F1R = calc_flux_analytical(lam[-2], b, G, U[-2], True, fb)
        # The saved ghosts are from the step's start; rebuild them with the
        # rule the run used: 'kinetic' (the driver's) or 'mirror' (runs made
        # before the 2026-12-15 ghost fix).
        if ghost == 'mirror':
            U[0] = MIRROR_STATE * U[1][L.mirror]
            U[-1] = MIRROR_STATE * U[-2][R.mirror]
        else:
            U[0] = L.ghost_state(U[1], U[2], F1L)
            U[-1] = R.ghost_state(U[-2], U[-3], F1R)
        lam, ok = fit_cells_analytic(U, np.zeros_like(U), b, sp['rho_floor'], sp['n_sigma'])
        F = np.array([calc_flux_analytical(lam[i], b, G, U[i], True, fb) for i in range(N)])
        HL, HR = L.flux(F[1]), R.flux(F[-2])
        Z = np.zeros((G, 5))
        kc = KT_central2(np.zeros_like(U), F, N, G, 0.0, dx, b, sp['theta'], H_left=HL, H_right=HR)
        if sp.get('flux', 'kt') == 'upwind':
            # Upwind's dissipation is its flux minus the central average:
            # (1/2)(fL - fR) for vx > 0 groups. Both see the same wall fluxes.
            kt = KT_central2(U, F, N, G, 0.0, dx, b, sp['theta'], H_left=HL, H_right=HR,
                             flux='upwind')
            kd = kt - kc
        else:
            kd = KT_central2(U, np.zeros_like(F), N, G, 0.0, dx, b, sp['theta'], H_left=Z, H_right=Z)
        # interface to the right of interior cell i
        Hd_all.append(-np.cumsum(kd[1:-1].sum(1)[:, comp]) * dx)
        Hc_all.append(HL[:, comp].sum() - np.cumsum(kc[1:-1].sum(1)[:, comp]) * dx)
        Pw_all.append(HL[:, comp].sum())
    return np.mean(Hc_all, 0), np.mean(Hd_all, 0), float(np.mean(Pw_all)), len(steps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('dirs', nargs='+')
    ap.add_argument('--from', dest='frac', type=float, default=0.6)
    ap.add_argument('--ghost', choices=['kinetic', 'mirror'], default='kinetic',
                    help='ghost rule the run used (mirror = runs before the ghost fix)')
    ap.add_argument('--component', choices=['py', 'e'], default='py',
                    help='flux to split: y-momentum (Couette shear) or energy (Fourier heat '
                         'flux; printed as the |v|^2 moment flux, i.e. twice the energy flux)')
    a = ap.parse_args()
    for d in a.dirs:
        Hc, Hd, Pw, n = split(d, a.frac, a.ghost, {'py': 2, 'e': 4}[a.component])
        N = len(Hc)
        print(f'{d}: {a.component} flux at the left wall {Pw:+.5f} ({n} snapshots)')
        print('  interface  physical   dissipation  total    dissip/total')
        for i in sorted({0, 1, 2, 3, 5, N // 4, N // 2 - 1, N - 6, N - 4, N - 3, N - 2}):
            if 0 <= i < N - 1:
                tot = Hc[i] + Hd[i]
                print(f'  {i:5d}     {Hc[i]:+.5f}   {Hd[i]:+.5f}   {tot:+.5f}  {Hd[i]/tot:7.1%}')


if __name__ == '__main__':
    main()
