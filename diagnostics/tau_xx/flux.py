import os
import glob, os, re, numpy as np
exec(open(os.path.join(os.path.dirname(__file__), 'kin.py')).read().split('runs = [')[0])
from src.shock_helper import generate_regular_samples, calc_flux_analytical
from src.config_1d import SIMULATION_PARAMS

def code_flux(U_i, bounds, ng):
    lam0 = np.zeros((ng,5))
    out = generate_regular_samples(0, U_i, ng, bounds, lam0,
                                   n_fine=SIMULATION_PARAMS['n_fine'],
                                   analytic_fit=True)
    lam = out[2]
    F = calc_flux_analytical(lam, bounds, ng, U_i)
    return F.sum(axis=0)

def ideal_flux(U_i):
    c = U_i.sum(axis=0); n=c[0]; u=c[1]/n; T=2/3*(c[4]/n-u**2)
    return np.array([n*u, n*(u**2+T/2), 0, 0, n*u*(u**2+2.5*T)]), n, u, T

for Ma, dd in [(2,'simulation_data/Ma2'),(3,'simulation_data/Ma3'),(4,'simulation_data/Ma4'),
               (6,'simulation_data/Ma6'),(9,'simulation_data/Ma9_12g')]:
    steps=sorted(int(re.search(r'U(\d+).npy',os.path.basename(p)).group(1))
                 for p in glob.glob(os.path.join(dd,'U*.npy')))
    s=steps[-1]
    U=np.load(os.path.join(dd,f'U{s}.npy')); B=np.load(os.path.join(dd,f'bounds{s}.npy'))
    ng=U.shape[1]; B=B.reshape(ng,-1)
    slope,_=drift_and_bulk(dd); w=slope/dt_of(Ma,vmax(dd))
    n2n1,T2nd,u1,u2=rh(Ma)
    print(f'\n=== {dd}  (step {s}, {ng} groups, w={w:+.4f})   box vx=[{B[:,0].min():.2f},{B[:,1].max():.2f}]')
    print(f'{"":10s} {"n":>7s} {"u":>7s} {"T":>7s} | {"F_code":>28s} | {"F_ideal":>28s} | {"code/ideal-1 %":>24s}')
    res={}
    for tag, i in [('upstream', 3), ('downstr', len(U)-8)]:
        Fc = code_flux(U[i], B, ng)
        Fi, n, u, T = ideal_flux(U[i])
        rel = 100*(Fc[[0,1,4]]/Fi[[0,1,4]] - 1)
        res[tag] = (Fc, Fi, U[i].sum(axis=0))
        print(f'{tag:10s} {n:7.4f} {u:7.4f} {T:7.4f} | '
              f'{Fc[0]:8.4f} {Fc[1]:9.4f} {Fc[4]:9.4f} | '
              f'{Fi[0]:8.4f} {Fi[1]:9.4f} {Fi[4]:9.4f} | '
              f'{rel[0]:+7.2f} {rel[1]:+8.2f} {rel[2]:+8.2f}')
    # shock-frame conservation of the CODE's own flux:  G = F_code - w*U
    Gu = res['upstream'][0] - w*res['upstream'][2]
    Gd = res['downstr'][0] - w*res['downstr'][2]
    gi_u = res['upstream'][1] - w*res['upstream'][2]
    gi_d = res['downstr'][1] - w*res['downstr'][2]
    print(f'{"":10s} shock-frame  F_code-wU  down/up-1 : '
          f'mass {100*(Gd[0]/Gu[0]-1):+6.2f}%  mom {100*(Gd[1]/Gu[1]-1):+6.2f}%  '
          f'ener {100*(Gd[4]/Gu[4]-1):+6.2f}%')
    print(f'{"":10s} shock-frame  F_ideal-wU down/up-1 : '
          f'mass {100*(gi_d[0]/gi_u[0]-1):+6.2f}%  mom {100*(gi_d[1]/gi_u[1]-1):+6.2f}%  '
          f'ener {100*(gi_d[4]/gi_u[4]-1):+6.2f}%')
